from functools import partial
from typing import Dict, Tuple

import torch
import torch.nn as nn
from einops import rearrange
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import Tensor
from torchmetrics import AUROC, Accuracy, MetricCollection, Precision, Recall

from src.models.components.decoders.perceiver_decoder import PerceiverDecoderUniversal
from src.models.components.encoders.perceiver_encoder import PerceiverEncoderV2
from src.models.composites.lightning_base import LightningBase
from src.modules.losses import InterDistanceLoss, MaskedMSELoss, MaskedNormLoss


class Backbone(nn.Module):

    def __init__(
        self,
        dim_input: int,
        dim_latent: int,
        encoder: nn.Module,
        decoder: nn.Module,
        embed_entity: nn.Module,
        embed_team: nn.Embedding,
        embed_group: nn.Embedding,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        super().__init__()
        self.encoder: PerceiverEncoderV2 = encoder
        self.decoder: PerceiverDecoderUniversal = decoder
        self.embed_entity: nn.Module = embed_entity
        self.embed_team: nn.Embedding = embed_team
        self.embed_group: nn.Embedding = embed_group

        dim_embed_entity = embed_entity.embedding_dim
        dim_embed_team = embed_team.embedding_dim
        dim_embed_group = embed_group.embedding_dim

        self.net_merge = nn.Sequential(
            nn.Linear(dim_embed_entity + dim_embed_team + dim_embed_group + 2, dim_input),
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
        pos, mask, team, group = (
            batch["pos"],
            batch["attention_mask"],
            batch["team"],
            batch["group"],
        )
        B, S, _ = pos.size()
        device = pos.device

        entity_embeddings = self.embed_entity(batch_size=B, seq_len=S, device=device)
        z = self.encode(
            pos=pos, team=team, group=group, entity_embeddings=entity_embeddings, mask=mask
        )
        return self.decode(z=z, entity_embeddings=entity_embeddings)

    def encode(
        self,
        pos: Tensor,
        team: Tensor,
        group: Tensor,
        entity_embeddings: Tensor,
        mask: Tensor = None,
    ) -> Tensor:
        x = self.prepare_inputs(
            pos=pos, team=team, group=group, entity_embeddings=entity_embeddings
        )
        latents = self.encoder(x, mask)
        z = self.quant(latents)
        return z

    def decode(self, z: Tensor, entity_embeddings: Tensor) -> Tensor:
        latents = self.post_quant(z)
        return self.decoder(latents, entity_embeddings)

    def prepare_inputs(
        self, pos: Tensor, team: Tensor, group: Tensor, entity_embeddings: Tensor
    ) -> Tensor:
        team_embeddings = self.embed_team(team)
        group_embeddings = self.embed_group(group)
        x = torch.cat([pos, entity_embeddings, team_embeddings, group_embeddings], dim=-1)
        x = self.net_merge(x)
        return x


class LitModule(LightningBase):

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

        self._init_metrics()

    def _init_metrics(self) -> None:
        self.train_team_metrics = MetricCollection(
            {
                "auroc": AUROC(num_classes=3, task="multiclass"),
                "accuracy": Accuracy(num_classes=3, task="multiclass"),
                "precision": Precision(num_classes=3, task="multiclass"),
                "recall": Recall(num_classes=3, task="multiclass"),
            },
            prefix="train/team/",
        )
        self.val_team_metrics = self.train_team_metrics.clone(prefix="val/team/")

        self.train_group_metrics = MetricCollection(
            {
                "auroc": AUROC(num_classes=2, task="multiclass"),
                "accuracy": Accuracy(num_classes=2, task="multiclass"),
                "precision": Precision(num_classes=2, task="multiclass"),
                "recall": Recall(num_classes=2, task="multiclass"),
            },
            prefix="train/group/",
        )
        self.val_group_metrics = self.train_group_metrics.clone(prefix="val/group/")

    def forward(self, batch: Dict[str, Tensor]) -> Tensor:
        return self.backbone(batch)

    def model_step(self, batch: Dict[str, Tensor]) -> Tuple[Tensor, Tensor]:
        preds = self(batch)
        loss = self.loss(preds=preds, target=batch)
        return loss, preds

    def training_step(self, batch: Tuple[Tensor, Tensor]) -> Tensor:
        batch_size = batch["pos"].size(0)
        loss, preds = self.model_step(batch)

        loss.update({"dist": loss["norm_loss"] * self.hparams.scale})
        self.log_dict(
            {f"train/{k}": v for k, v in loss.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        team_preds_flat, group_preds_flat = map(
            lambda x: rearrange(x, "B M D -> (B M) D"),
            (preds["team"], preds["group"]),
        )
        team_targets_flat, group_targets_flat = map(
            lambda x: rearrange(x, "B M -> (B M)"),
            (batch["team"], batch["group"]),
        )
        self.train_team_metrics(team_preds_flat, team_targets_flat)
        self.train_group_metrics(group_preds_flat, group_targets_flat)
        self.log_dict(
            self.train_team_metrics, prog_bar=True, sync_dist=True, on_step=False, on_epoch=True
        )
        self.log_dict(
            self.train_group_metrics, prog_bar=True, sync_dist=True, on_step=False, on_epoch=True
        )
        return loss

    def validation_step(self, batch: Tuple[Tensor, Tensor]) -> Tensor:
        batch_size = batch["pos"].size(0)
        loss, preds = self.model_step(batch)

        loss.update({"dist": loss["norm_loss"] * self.hparams.scale})
        self.log_dict(
            {f"val/{k}": v for k, v in loss.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch_size,
        )
        team_preds_flat, group_preds_flat = map(
            lambda x: rearrange(x, "B M D -> (B M) D"),
            (preds["team"], preds["group"]),
        )
        team_targets_flat, group_targets_flat = map(
            lambda x: rearrange(x, "B M -> (B M)"),
            (batch["team"], batch["group"]),
        )
        self.val_team_metrics(team_preds_flat, team_targets_flat)
        self.val_group_metrics(group_preds_flat, group_targets_flat)
        self.log_dict(
            self.val_team_metrics, prog_bar=True, sync_dist=True, on_step=False, on_epoch=True
        )
        self.log_dict(
            self.val_group_metrics, prog_bar=True, sync_dist=True, on_step=False, on_epoch=True
        )
        return loss

    def scale(self, tensor, reverse=False):
        if reverse:
            return tensor * self.hparams.scale + self.hparams.shift
        return (tensor - self.hparams.shift) / self.hparams.scale

    @torch.no_grad()
    def embed_entity(
        self, batch_size: int, seq_len: int, device: torch.device, deterministic: bool = False
    ) -> Tensor:
        return self.backbone.embed_entity(
            batch_size=batch_size,
            seq_len=seq_len,
            device=device,
            deterministic=deterministic,
        )

    @torch.no_grad()
    def encode(
        self, pos: Tensor, team: Tensor, group: Tensor, entity_embeddings: Tensor, mask: Tensor
    ) -> Tensor:
        return self.backbone.encode(
            pos=pos,
            team=team,
            group=group,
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
        loss_team_weight: float = 0.01,
        loss_group_weight: float = 0.01,
        loss_pos: nn.Module = MaskedMSELoss(),
        loss_inter_distance: nn.Module = InterDistanceLoss(),
        loss_norm: nn.Module = MaskedNormLoss(),
        loss_team: nn.Module = nn.CrossEntropyLoss(),
        loss_group: nn.Module = nn.CrossEntropyLoss(),
    ):
        super().__init__()
        self.loss_pos_weight = loss_pos_weight
        self.loss_inter_distance_weight = loss_inter_distance_weight
        self.loss_norm_weight = loss_norm_weight
        self.loss_team_weight = loss_team_weight
        self.loss_group_weight = loss_group_weight

        self.loss_pos = loss_pos
        self.loss_inter_distance = loss_inter_distance
        self.loss_norm = loss_norm
        self.loss_team = loss_team
        self.loss_group = loss_group

    def forward(self, preds: Dict[str, Tensor], target: Dict[str, Tensor]) -> Dict[str, Tensor]:
        mask = target["attention_mask"]
        pos_preds = preds["pos"]
        pos_targets = target["pos"]

        mask_flat = rearrange(mask, "B S -> (B S)")
        pos_preds_flat = rearrange(pos_preds, "B S D -> (B S) D")
        pos_targets_flat = rearrange(pos_targets, "B S D -> (B S) D")

        team_preds_flat, group_preds_flat = map(
            lambda x: rearrange(x, "B M D -> (B M) D"),
            (preds["team"], preds["group"]),
        )
        team_targets_flat, group_targets_flat = map(
            lambda x: rearrange(x, "B M -> (B M)"),
            (target["team"], target["group"]),
        )

        loss_team = self.loss_team(team_preds_flat, team_targets_flat)
        loss_group = self.loss_group(group_preds_flat, group_targets_flat)
        loss_pos = self.loss_pos(pos_preds_flat, pos_targets_flat, mask_flat)
        loss_inter_distance = self.loss_inter_distance(pos_preds, pos_targets, mask)
        loss_norm = self.loss_norm(pos_preds, pos_targets, mask)
        loss_team = self.loss_team(team_preds_flat, team_targets_flat)
        loss_group = self.loss_group(group_preds_flat, group_targets_flat)

        loss_total = (
            self.loss_pos_weight * loss_pos
            + self.loss_inter_distance_weight * loss_inter_distance
            + self.loss_norm_weight * loss_norm
            + self.loss_team_weight * loss_team
            + self.loss_group_weight * loss_group
        )

        return {
            "loss": loss_total,
            "pos_loss": loss_pos,
            "inter_distance_loss": loss_inter_distance,
            "norm_loss": loss_norm,
            "team_loss": loss_team,
            "group_loss": loss_group,
        }
