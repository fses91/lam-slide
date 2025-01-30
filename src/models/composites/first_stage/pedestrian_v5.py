from functools import partial
from typing import Dict, Tuple

import torch
import torch.nn as nn
from einops import rearrange
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import Tensor
from torchmetrics import MeanMetric

from src.models.components.decoders.perceiver_decoder import PerceiverDecoderUniversal
from src.models.components.encoders.perceiver_encoder import PerceiverEncoderV2
from src.models.composites.lightning_base import FirstStageLightningBase
from src.modules.losses import InterDistanceLoss, MaskedMSELoss, MaskedNormLoss


class Backbone(nn.Module):

    def __init__(
        self,
        dim_input: int,
        dim_latent: int,
        encoder: nn.Module,
        decoder: nn.Module,
        embed_entity: nn.Module,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        super().__init__()
        self.encoder: PerceiverEncoderV2 = encoder
        self.decoder: PerceiverDecoderUniversal = decoder
        self.embed_entity: nn.Module = embed_entity

        dim_embed_entity = embed_entity.embedding_dim

        self.net_merge = nn.Sequential(
            nn.Linear(dim_embed_entity + 2, dim_input),
            act(),
            nn.Linear(dim_input, dim_input),
        )

        self.quant = nn.Sequential(
            nn.Linear(dim_latent, dim_latent),
            nn.LayerNorm(dim_latent, elementwise_affine=False),
        )
        self.post_quant = nn.Sequential(
            nn.LayerNorm(dim_latent, elementwise_affine=False),
            nn.Linear(dim_latent, dim_latent),
        )

    def forward(self, batch: Dict[str, Tensor]) -> Tensor:
        pos, mask = batch["pos"], batch["attention_mask"]
        B, S, _ = pos.size()
        device = pos.device

        entity_embeddings = self.embed_entity(batch_size=B, seq_len=S, device=device)
        z = self.encode(pos=pos, entity_embeddings=entity_embeddings, mask=mask)
        return self.decode(z=z, entity_embeddings=entity_embeddings)

    def encode(
        self,
        pos: Tensor,
        entity_embeddings: Tensor,
        mask: Tensor = None,
    ) -> Tensor:
        x = self.prepare_inputs(pos=pos, entity_embeddings=entity_embeddings)
        latents = self.encoder(x, mask)
        z = self.quant(latents)
        return z

    def decode(self, z: Tensor, entity_embeddings: Tensor) -> Tensor:
        latents = self.post_quant(z)
        return self.decoder(latents, entity_embeddings)

    def prepare_inputs(self, pos: Tensor, entity_embeddings: Tensor) -> Tensor:
        x = torch.cat([pos, entity_embeddings], dim=-1)
        x = self.net_merge(x)
        return x


class PedestrianLitModule(FirstStageLightningBase):

    def __init__(
        self,
        backbone: DictConfig,
        optimizer: DictConfig,
        loss: DictConfig,
        scheduler: DictConfig = None,
        monitor: str = "val/loss",
        interval: str = "epoch",
        compile: bool = False,
        shift: float = 0.0,
        scale: float = 1.0,
        ema: DictConfig = None,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.backbone: Backbone = instantiate(self.hparams.backbone)
        self.loss: Loss = instantiate(self.hparams.loss)

        if self.hparams.compile:
            self.backbone = torch.compile(self.backbone)

        if self.hparams.ema is not None:
            self.ema = instantiate(self.hparams.ema)(model=self)

        self.mean_metrics = nn.ModuleDict(
            {
                "loss": MeanMetric(),
                "pos_loss": MeanMetric(),
                "inter_distance_loss": MeanMetric(),
                "norm_loss": MeanMetric(),
                "dist": MeanMetric(),
            }
        )

    def forward(self, batch: Dict[str, Tensor]) -> Tensor:
        return self.backbone(batch)

    def model_step(self, batch: Dict[str, Tensor]) -> Tuple[Tensor, Tensor]:
        preds = self(batch)
        loss = self.loss(preds=preds, target=batch)
        return loss, preds

    def training_step(self, batch: Tuple[Tensor, Tensor]) -> Tensor:
        batch_size = batch["pos"].size(0)
        loss, _ = self.model_step(batch)

        loss.update({"dist": loss["norm_loss"] * self.hparams.scale})
        self.log_dict(
            {f"train/{k}": v for k, v in loss.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        return loss

    def validation_step(
        self, batch: Tuple[Tensor, Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        loss, _ = self.model_step(batch)

        dataloader_name = self.trainer.datamodule.dataloader_names(dataloader_idx)
        loss.update({"dist": loss["norm_loss"] * self.scale})

        self.log_dict(
            {f"val/{dataloader_name}/{k}": v for k, v in loss.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch["pos"].size(0),
            add_dataloader_idx=False,
        )

        for name, value in loss.items():
            self.mean_metrics[name].update(value)

    def on_validation_epoch_end(self) -> None:
        self.log_dict(
            {f"val/{k}": v.compute() for k, v in self.mean_metrics.items()},
            on_step=False,
            on_epoch=True,
        )
        for metric in self.mean_metrics.values():
            metric.reset()

    @property
    def scale(self):
        return self.hparams.scale

    @torch.no_grad()
    def encode(self, pos: Tensor, entity_embeddings: Tensor, mask: Tensor) -> Tensor:
        return self.backbone.encode(
            pos=pos,
            entity_embeddings=entity_embeddings,
            mask=mask,
        )

    def decode(self, latents: Tensor, entity_embeddings: Tensor) -> Tensor:
        out = self.backbone.decode(
            z=latents,
            entity_embeddings=entity_embeddings,
        )
        return out


class Loss(nn.Module):

    def __init__(
        self,
        loss_pos_weight: float = 1.0,
        loss_inter_distance_weight: float = 1.0,
        loss_norm_weight: float = 0.0,
        loss_pos: nn.Module = MaskedMSELoss(),
        loss_inter_distance: nn.Module = InterDistanceLoss(),
        loss_norm: nn.Module = MaskedNormLoss(),
    ):
        super().__init__()
        self.loss_pos_weight = loss_pos_weight
        self.loss_inter_distance_weight = loss_inter_distance_weight
        self.loss_norm_weight = loss_norm_weight

        self.loss_pos = loss_pos
        self.loss_inter_distance = loss_inter_distance
        self.loss_norm = loss_norm

    def forward(self, preds: Dict[str, Tensor], target: Dict[str, Tensor]) -> Dict[str, Tensor]:
        mask = target["attention_mask"]
        pos_preds = preds["pos"]
        pos_targets = target["pos"]

        mask_flat = rearrange(mask, "B S -> (B S)")
        pos_preds_flat = rearrange(pos_preds, "B S D -> (B S) D")
        pos_targets_flat = rearrange(pos_targets, "B S D -> (B S) D")

        loss_pos = self.loss_pos(pos_preds_flat, pos_targets_flat, mask_flat)
        loss_inter_distance = self.loss_inter_distance(pos_preds, pos_targets, mask)
        loss_norm = self.loss_norm(pos_preds, pos_targets, mask)
        loss_total = (
            self.loss_pos_weight * loss_pos
            + self.loss_inter_distance_weight * loss_inter_distance
            + self.loss_norm_weight * loss_norm
        )

        return {
            "loss": loss_total,
            "pos_loss": loss_pos,
            "inter_distance_loss": loss_inter_distance,
            "norm_loss": loss_norm,
        }
