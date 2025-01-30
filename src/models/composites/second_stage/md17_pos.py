from typing import Any, Dict, List

import torch
from einops import rearrange
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import Tensor, nn
from torchmetrics import MeanMetric

from src.models.components.latent.latent_si_v3 import LatentSIV3
from src.models.composites.lightning_base import SecondStageCondLightningBase
from src.modules.losses import InterDistanceLoss, MaskedMSELoss, MaskedNormLoss
from src.modules.transport.transport import ModelType, Transport
from src.utils.utils import load_class


class MD17PosLitModule(SecondStageCondLightningBase):

    def __init__(
        self,
        n_atom_types: int,
        first_stage_model: DictConfig,
        backbone: DictConfig,
        transport: DictConfig,
        optimizer: DictConfig,
        scheduler: DictConfig = None,
        monitor: str = "val/loss",
        interval: str = "epoch",
        compile: bool = False,
        cond_idx: List[int] = [0, 10],
        K: int = 5,
        sampling_method: str = "ODE",
        sampling_kwargs: Dict[str, Any] = {"sampling_method": "euler", "num_steps": 10},
        weight_pos_loss: float = 0.0,
        weight_inter_dist_loss: float = 0.0,
        weight_si_loss: float = 1.0,
        ema: DictConfig = None,
        mask_cond_mean: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.backbone: LatentSIV3 = instantiate(self.hparams.backbone)
        self.si: Transport = instantiate(self.hparams.transport)()

        self.first_stage_model = load_class(
            self.hparams.first_stage_model.class_name
        ).load_from_checkpoint(self.hparams.first_stage_model.path, map_location=self.device)
        self.first_stage_model.eval()
        self.first_stage_model.freeze()

        if self.hparams.compile:
            self.first_stage_model = torch.compile(self.first_stage_model, fullgraph=True)
            self.backbone = torch.compile(self.backbone, fullgraph=True)

        self.pos_loss = MaskedMSELoss()
        self.inter_dist_loss = InterDistanceLoss()
        self.norm_loss = MaskedNormLoss()

        self.mean_loss = MeanMetric()
        self.mean_si_loss = MeanMetric()
        self.mean_dist = MeanMetric()
        self.mean_pos_loss = MeanMetric()
        self.mean_inter_dist_loss = MeanMetric()

    def training_step(self, batch: Dict[str, Tensor]) -> Tensor:
        batch = self.prepare_batch(batch)
        loss, pred_latent = self.model_step(batch)
        loss = {"loss": loss}

        if self.si.model_type == ModelType.DATA:
            losses_decode = self._calc_decode_losses(batch, pred_latent)
            loss.update(losses_decode)
            loss["si_loss"] = loss["loss"]
            loss["loss"] = (
                self.hparams.weight_si_loss * loss["loss"]
                + self.hparams.weight_pos_loss * losses_decode["pos_loss"]
                + self.hparams.weight_inter_dist_loss * losses_decode["inter_dist_loss"]
            )

        self.log_dict(
            {f"train/{k}": v for k, v in loss.items()},
            prog_bar=True,
            sync_dist=True,
            batch_size=batch["x1"].size(0),
        )
        return loss

    @torch.no_grad()
    def validation_step(
        self, batch: Dict[str, Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        batch = self.prepare_batch(batch)
        loss, pred_latent = self.model_step(batch)
        loss = {"loss": loss}

        if self.si.model_type == ModelType.DATA:
            losses_decode = self._calc_decode_losses(batch, pred_latent)
            loss.update(losses_decode)
            loss["si_loss"] = loss["loss"]
            loss["loss"] = (
                self.hparams.weight_si_loss * loss["loss"]
                + self.hparams.weight_pos_loss * losses_decode["pos_loss"]
                + self.hparams.weight_inter_dist_loss * losses_decode["inter_dist_loss"]
            )

        dataloader_name = self.trainer.datamodule.dataloader_names(dataloader_idx)
        self.log_dict(
            {f"val/{dataloader_name}/{k}": v for k, v in loss.items()},
            prog_bar=True,
            sync_dist=True,
            on_epoch=True,
            batch_size=batch["x1"].size(0),
            add_dataloader_idx=False,
        )
        self.mean_loss.update(loss["loss"])
        self.mean_si_loss.update(loss["si_loss"])
        self.mean_dist.update(loss["dist"])
        self.mean_pos_loss.update(loss["pos_loss"])
        self.mean_inter_dist_loss.update(loss["inter_dist_loss"])

    def on_validation_epoch_end(self) -> None:
        self.log_dict(
            {
                "val/dist": self.mean_dist.compute(),
                "val/pos_loss": self.mean_pos_loss.compute(),
                "val/inter_dist_loss": self.mean_inter_dist_loss.compute(),
                "val/loss": self.mean_loss.compute(),
                "val/si_loss": self.mean_si_loss.compute(),
            },
            on_step=False,
            on_epoch=True,
        )
        self.mean_loss.reset()
        self.mean_si_loss.reset()
        self.mean_dist.reset()
        self.mean_pos_loss.reset()
        self.mean_inter_dist_loss.reset()

    @torch.no_grad()
    def prepare_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        B, T, L, _ = batch["pos"].size()
        pos, atom, mask = map(
            lambda x: rearrange(x, "B T ... -> (B T) ..."),
            (batch["pos"], batch["atom"], batch["attention_mask"]),
        )
        entity_embeddings = self.embed_entity(B, T, L)
        latents = self.encode(
            pos=pos,
            atom=atom,
            entity_embeddings=entity_embeddings,
            mask=mask,
        )
        latents = rearrange(latents, "(B T) ... -> B T ...", B=B)
        x_cond, x_cond_mask = self.setup_conditioning(latents)
        model_kwargs = {
            "x_cond": x_cond,
            "x_cond_mask": x_cond_mask,
        }
        batch["entity_embeddings"] = rearrange(entity_embeddings, "(B T) ... -> B T ...", B=B)
        batch["x1"] = latents
        batch["model_kwargs"] = model_kwargs
        return batch

    @torch.no_grad()
    def encode(self, pos: Tensor, atom: Tensor, entity_embeddings: Tensor, mask=None) -> Tensor:
        return self.first_stage_model.encode(
            pos=pos, atom=atom, entity_embeddings=entity_embeddings, mask=mask
        )

    def _calc_decode_losses(
        self, batch: Dict[str, Tensor], pred_latent: Dict[str, Tensor]
    ) -> Dict[str, Tensor]:
        pred_latent = rearrange(pred_latent, "B T L D -> (B T) L D")
        entity_embeddings = rearrange(batch["entity_embeddings"], "B T L D -> (B T) L D")
        pred = self.decode(pred_latent, entity_embeddings)

        mask_flat = rearrange(batch["attention_mask"], "B T L -> (B T L)")
        targets_pos_flat = rearrange(batch["pos"], "B T L D -> (B T L) D")
        preds_pos_flat = rearrange(pred["pos"], "BT L D -> (BT L) D")
        pos_loss = self.pos_loss(preds_pos_flat, targets_pos_flat, mask_flat)
        dist = self.norm_loss(preds_pos_flat, targets_pos_flat, mask_flat)

        mask_flat = rearrange(batch["attention_mask"], "B T L -> (B T) L")
        targets_pos_flat = rearrange(batch["pos"], "B T L D -> (B T) L D")
        inter_dist_loss = self.inter_dist_loss(pred["pos"], targets_pos_flat, mask_flat)

        losses = {
            "pos_loss": pos_loss,
            "inter_dist_loss": inter_dist_loss,
            "dist": dist * self.scale,
        }
        return losses

    @property
    def scale(self) -> float:
        return self.first_stage_model.hparams.scale

    def on_test_epoch_start(self) -> None:
        self.test_step_outputs = {}

    def test_step(
        self, batch: Dict[str, Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        """We run K times to get the mean ADE and FDE over multiple runs, to be consistent with
        GeoTDM paper, we set K=5."""
        dataloader_name = self.trainer.datamodule.dataloader_names(dataloader_idx)
        if dataloader_name not in self.test_step_outputs:
            self.test_step_outputs[dataloader_name] = {"ades": [], "fdes": []}

        true_pos = batch["pos"][:, self.hparams.cond_idx[1] :].clone()
        batch["pos"][:, self.hparams.cond_idx[1] :] = 0
        batch["vel"] = 0  # vel is not used anyway in our models
        batch["atom"][:, self.hparams.cond_idx[1] :] = 0

        # Sanity check to make sure target is not used in the conditioning.
        assert batch["pos"][:, self.hparams.cond_idx[1] :].sum() == 0
        assert batch["atom"][:, self.hparams.cond_idx[1] :].sum() == 0

        ades, fdes = [], []
        for _ in range(self.hparams.K):
            B = batch["pos"].shape[0]
            preds_pos = rearrange(self.sample(batch)["pos"], "(B T) L D -> B T L D", B=B)
            preds_pos = preds_pos[:, self.hparams.cond_idx[1] :]

            ade = torch.norm(true_pos - preds_pos, dim=-1).mean(dim=(1, 2))
            fde = torch.norm(true_pos[:, -1] - preds_pos[:, -1], dim=-1).mean(dim=1)
            ades.append(ade)
            fdes.append(fde)

        ades = torch.stack(ades).mean(dim=0)
        fdes = torch.stack(fdes).mean(dim=0)
        self.test_step_outputs[dataloader_name]["ades"].append(ades)
        self.test_step_outputs[dataloader_name]["fdes"].append(fdes)

    def on_test_epoch_end(self) -> Tensor:
        for dataloader_name, outputs in self.test_step_outputs.items():
            ades = torch.cat(outputs["ades"])
            fdes = torch.cat(outputs["fdes"])

            self.log(f"test/{dataloader_name}/ade", self.scale * ades.mean())
            self.log(f"test/{dataloader_name}/fde", self.scale * fdes.mean())


class MD17PosClassCondLitModule(MD17PosLitModule):
    def __init__(self, n_classes: int = 1, vec_in_dim: int = 256, **kwargs):
        super().__init__(**kwargs)
        self.vec_in_embedding = nn.Embedding(n_classes, vec_in_dim)
        self.save_hyperparameters(logger=False)

    def prepare_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        batch = super().prepare_batch(batch)
        batch["model_kwargs"]["y"] = self.vec_in_embedding(batch["cond_molecule"])
        return batch
