from functools import partial
from typing import Dict, Tuple

import torch
import torch.nn as nn
from einops import rearrange
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import Tensor

from src.models.composites.lightning_base import BackboneBase, FirstStageLightningBase
from src.modules.losses import (
    InterDistanceLoss,
    MaskedCrossEntropyLoss,
    MaskedMSELoss,
    MaskedNormLoss,
)


class Backbone(BackboneBase):

    def __init__(
        self,
        dim_input: int,
        dim_latent: int,
        encoder: nn.Module,
        decoder: nn.Module,
        embed_entity: nn.Module,
        embed_charge: nn.Module,
        embed_pos: nn.Module,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        super().__init__(
            dim_latent=dim_latent,
            encoder=encoder(entity_embedding=embed_entity),
            decoder=decoder(entity_embedding=embed_entity),
        )
        self.embed_entity: nn.Module = embed_entity
        self.embed_charge: nn.Module = embed_charge
        self.embed_pos: nn.Module = embed_pos

        dim_embed_charge = embed_charge.embedding_dim
        dim_embed_pos = embed_pos.embedding_dim

        self.net_merge = nn.Sequential(
            nn.Linear(dim_embed_charge + dim_embed_pos + 3, dim_input),
            act(),
            nn.Linear(dim_input, dim_input),
        )

    def prepare_inputs(self, batch: Dict[str, Tensor]) -> Tensor:
        pos, charge, vel = batch["pos"], batch["charge"], batch["vel"]
        embed_charge = self.embed_charge(charge)
        embed_point = self.embed_pos(pos)
        x = torch.cat([embed_charge, embed_point, vel], dim=-1)
        x = self.net_merge(x)
        return x


class Wrapper(FirstStageLightningBase):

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
        self.backbone: nn.Module = instantiate(self.hparams.backbone)
        self.loss: nn.Module = instantiate(self.hparams.loss)

        if self.hparams.compile:
            self.backbone = torch.compile(self.backbone)

        if self.hparams.ema is not None:
            self.ema = instantiate(self.hparams.ema)(model=self)

    def training_step(self, batch: Tuple[Tensor, Tensor]) -> Tensor:
        loss, _ = self.model_step(batch)

        self.log_dict(
            {f"train/{k}": v for k, v in loss.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch["pos"].size(0),
        )
        return loss

    def validation_step(self, batch: Tuple[Tensor, Tensor]) -> Tensor:
        loss, _ = self.model_step(batch)

        self.log_dict(
            {f"val/{k}": v for k, v in loss.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch["pos"].size(0),
        )


class Loss(nn.Module):

    def __init__(
        self,
        loss_pos_weight: float = 1.0,
        loss_inter_distance_weight: float = 1.0,
        loss_norm_weight: float = 0.0,
        loss_vel_weight: float = 0.0,
        loss_charge_weight: float = 0.0,
        loss_pos: nn.Module = MaskedMSELoss(),
        loss_inter_distance: nn.Module = InterDistanceLoss(),
        loss_vel: nn.Module = MaskedMSELoss(),
        loss_norm: nn.Module = MaskedNormLoss(),
        loss_charge: nn.Module = MaskedCrossEntropyLoss(),
    ):
        super().__init__()
        self.loss_pos_weight = loss_pos_weight
        self.loss_inter_distance_weight = loss_inter_distance_weight
        self.loss_norm_weight = loss_norm_weight
        self.loss_vel_weight = loss_vel_weight
        self.loss_charge_weight = loss_charge_weight
        self.loss_pos = loss_pos
        self.loss_inter_distance = loss_inter_distance
        self.loss_vel = loss_vel
        self.loss_norm = loss_norm
        self.loss_charge = loss_charge

    def forward(self, model, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        preds = model(batch)
        mask = batch["attention_mask"]
        pos_preds, pos_targets = preds["pos"], batch["pos"]
        vel_preds, vel_targets = preds["vel"], batch["vel"]
        charge_preds, charge_targets = preds["charge"], batch["charge"]

        mask_flat = rearrange(mask, "B S -> (B S)")
        pos_preds_flat = rearrange(pos_preds, "B S D -> (B S) D")
        pos_targets_flat = rearrange(pos_targets, "B S D -> (B S) D")
        vel_preds_flat = rearrange(vel_preds, "B S D -> (B S) D")
        vel_targets_flat = rearrange(vel_targets, "B S D -> (B S) D")
        charge_preds_flat = rearrange(charge_preds, "B S D -> (B S) D")
        charge_targets_flat = rearrange(charge_targets, "B S -> (B S)")

        loss_pos = self.loss_pos(pos_preds_flat, pos_targets_flat, mask_flat)
        loss_vel = self.loss_vel(vel_preds_flat, vel_targets_flat, mask_flat)
        loss_inter_distance = self.loss_inter_distance(pos_preds, pos_targets, mask)
        loss_norm = self.loss_norm(pos_preds, pos_targets, mask)

        loss_charge = self.loss_charge(
            logits=charge_preds_flat, target=charge_targets_flat, mask=mask_flat
        )

        loss_total = (
            self.loss_pos_weight * loss_pos
            + self.loss_inter_distance_weight * loss_inter_distance
            + self.loss_norm_weight * loss_norm
            + self.loss_vel_weight * loss_vel
            + self.loss_charge_weight * loss_charge
        )

        return {
            "loss": loss_total,
            "pos_loss": loss_pos,
            "inter_distance_loss": loss_inter_distance,
            "vel_loss": loss_vel,
            "charge_loss": loss_charge,
            "norm_loss": loss_norm,
            "dist": loss_norm * model.scale,
        }, preds
