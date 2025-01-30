from typing import Any, Dict, List

import torch
from einops import rearrange
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import Tensor, nn
from torch_kmeans import KMeans
from torchmetrics import MeanMetric

from src.models.components.latent.latent_si_v3 import LatentSIV3
from src.models.composites.lightning_base import SecondStageCondLightningBase
from src.modules.losses import InterDistanceLoss, MaskedMSELoss, MaskedNormLoss
from src.modules.transport.transport import ModelType, Transport
from src.utils.utils import load_class


class PedestrianLitModule(SecondStageCondLightningBase):

    def __init__(
        self,
        first_stage_model: DictConfig,
        backbone: DictConfig,
        transport: DictConfig,
        optimizer: DictConfig,
        cond_idx: List[int],
        num_runs: int = 20,
        post_process: bool = False,
        K: int = 20,
        scheduler: DictConfig = None,
        monitor: str = "val/loss",
        interval: str = "epoch",
        compile: bool = False,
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
        if self.hparams.K < self.hparams.num_runs:
            raise ValueError(
                "Number of runs for post-processing must be greater than the number of runs for sampling. See comment"
            )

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

        self.mean_metrics = nn.ModuleDict(
            {
                "loss": MeanMetric(),
                "si_loss": MeanMetric(),
                "pos_loss": MeanMetric(),
                "inter_dist_loss": MeanMetric(),
                "norm_loss": MeanMetric(),
                "dist": MeanMetric(),
            }
        )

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

    @torch.no_grad()
    def prepare_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        B, T, L, _ = batch["pos"].size()
        pos = rearrange(batch["pos"], "B T ... -> (B T) ...")
        attention_mask = rearrange(batch["attention_mask"], "B T ... -> (B T) ...")
        entity_embeddings = self.embed_entity(B, T, L)
        latents = self.encode(
            pos=pos,
            entity_embeddings=entity_embeddings,
            mask=attention_mask,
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
    def encode(self, pos: Tensor, entity_embeddings: Tensor, mask=None) -> Tensor:
        return self.first_stage_model.encode(
            pos=pos, entity_embeddings=entity_embeddings, mask=mask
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
        norm_loss = self.norm_loss(preds_pos_flat, targets_pos_flat, mask_flat)

        mask_flat = rearrange(batch["attention_mask"], "B T L -> (B T) L")
        targets_pos_flat = rearrange(batch["pos"], "B T L D -> (B T) L D")
        inter_dist_loss = self.inter_dist_loss(pred["pos"], targets_pos_flat, mask_flat)

        losses = {
            "pos_loss": pos_loss,
            "inter_dist_loss": inter_dist_loss,
            "norm_loss": norm_loss,
            "dist": norm_loss * self.first_stage_model.hparams.scale,
        }
        return losses

    def scale(self, x: Tensor) -> Tensor:
        return x * self.first_stage_model.hparams.scale

    def on_test_epoch_start(self) -> None:
        self.test_step_outputs = {}

    def test_step(
        self, batch: Dict[str, Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        """We need to run the model multiple times to get the min ADE and min FDE, to be consistent
        with previous work. Clustering is described in SocialVAE paper for the FPC (Final Position
        Clustering). For the unclustered metric we just take the first num_runs samples from the K
        samples, which reflects the min over unclustered runs.

        Inspired by
        https://github.com/hanjq17/GeoTDM/blob/main/experiments/eth_train_new.py
        """
        dataloader_name = self.trainer.datamodule.dataloader_names(dataloader_idx)
        if dataloader_name not in self.test_step_outputs:
            self.test_step_outputs[dataloader_name] = {
                "ades": [],
                "fdes": [],
                "ades_post": [],
                "fdes_post": [],
            }

        # We remove the conditiong frames from targets.
        mask = rearrange(batch["attention_mask"][:, -1], "B L -> (B L)")
        true_pos = batch["pos"][:, self.hparams.cond_idx[1] :].clone()
        true_pos = rearrange(true_pos, "B T L D -> (B L) T D")[mask]

        # Sanity check to make sure target is not used in the conditioning.
        batch["pos"][:, self.hparams.cond_idx[1] :] = 0
        assert batch["pos"][:, self.hparams.cond_idx[1] :].sum() == 0

        def _compute_errors(selected_traj, all_target):
            error = torch.norm(selected_traj - all_target[:, None], dim=-1)  # [B, K, T]
            error_ave = error.mean(dim=-1)  # [B, K]
            error_final = error[..., -1]  # [B, K]
            ades = error_ave.min(dim=1).values
            fdes = error_final.min(dim=1).values
            return ades, fdes

        all_final_frames = []
        all_traj = []
        all_target = []

        if self.hparams.post_process:
            kmeans_fn = KMeans(n_clusters=self.hparams.num_runs)

        B = batch["pos"].shape[0]
        for k in range(self.hparams.K):
            batch_seeds = torch.tensor(B * [k + 1])

            preds_pos = rearrange(
                self.sample(batch, batch_seeds=batch_seeds)["pos"], "(B T) L D -> B T L D", B=B
            )
            preds_pos = preds_pos[:, self.hparams.cond_idx[1] :]

            # For the mask we can select any frame,
            # (same for all frames in a trajectory).
            final_frame = rearrange(preds_pos[:, -1], "B L D -> (B L) D")[mask]
            preds_pos = rearrange(preds_pos, "B T L D -> (B L) T D")[mask]

            all_final_frames.append(final_frame)
            all_traj.append(preds_pos)
            all_target.append(true_pos)

        all_final_frames = torch.stack(all_final_frames, dim=1)  # [B, K, D]
        all_traj = torch.stack(all_traj, dim=1)  # [B, K, T, D]
        all_target = all_target[0]  # [B, T, D], select only first (same for all K)

        selected_traj = all_traj[:, : self.hparams.num_runs]
        ades, fdes = _compute_errors(selected_traj, all_target)
        self.test_step_outputs[dataloader_name]["ades"].append(ades)
        self.test_step_outputs[dataloader_name]["fdes"].append(fdes)

        if self.hparams.post_process:
            res_centers = kmeans_fn(all_final_frames).centers
            dis = torch.norm(
                all_final_frames[:, :, None, :] - res_centers[:, None, :, :], dim=-1
            )  # [B, K, C]
            index = dis.argmin(dim=1)

            selected_traj = all_traj[torch.arange(all_traj.size(0))[:, None], index]
            ades, fdes = _compute_errors(selected_traj, all_target)
            self.test_step_outputs[dataloader_name]["ades_post"].append(ades)
            self.test_step_outputs[dataloader_name]["fdes_post"].append(fdes)

    def on_test_epoch_end(self) -> None:
        for dataloader_name, outputs in self.test_step_outputs.items():
            ades = torch.cat(outputs["ades"])
            fdes = torch.cat(outputs["fdes"])
            self.log(f"test/{dataloader_name}/ade", self.scale(ades).mean())
            self.log(f"test/{dataloader_name}/fde", self.scale(fdes).mean())

            if self.hparams.post_process:
                ades_post = torch.cat(outputs["ades_post"])
                fdes_post = torch.cat(outputs["fdes_post"])
                self.log(f"test/{dataloader_name}/ade_post", self.scale(ades_post).mean())
                self.log(f"test/{dataloader_name}/fde_post", self.scale(fdes_post).mean())


class PedestrianClassCondLitModule(PedestrianLitModule):
    def __init__(self, n_classes: int = 1, vec_in_dim: int = 256, **kwargs):
        super().__init__(**kwargs)
        self.vec_in_embedding = nn.Embedding(n_classes, vec_in_dim)
        self.save_hyperparameters(logger=False)

    def prepare_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        batch = super().prepare_batch(batch)
        batch["model_kwargs"]["y"] = self.vec_in_embedding(batch["cond_scene"])
        return batch
