from typing import Any, Dict, List

import torch
from einops import rearrange
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import Tensor
from torch_kmeans import KMeans

from src.models.components.latent.latent_si_v3 import LatentSIV3
from src.models.composites.lightning_base import SecondStageCondLightningBase
from src.modules.losses import InterDistanceLoss, MaskedMSELoss, MaskedNormLoss
from src.modules.transport.transport import ModelType, Transport
from src.utils.utils import load_class


class LitModule(SecondStageCondLightningBase):

    def __init__(
        self,
        first_stage_model: DictConfig,
        backbone: DictConfig,
        transport: DictConfig,
        optimizer: DictConfig,
        scheduler: DictConfig = None,
        monitor: str = "val/loss",
        interval: str = "epoch",
        compile: bool = False,
        cond_idx: List[int] = [0, 8],
        num_runs: int = 20,
        post_process: bool = True,
        K: int = 60,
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

        self.deterministic = False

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

        self.log_dict(
            {f"val/{k}": v for k, v in loss.items()},
            prog_bar=True,
            sync_dist=True,
            on_epoch=True,
            batch_size=batch["x1"].size(0),
        )

    @torch.no_grad()
    def prepare_batch(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        B, T, L, _ = batch["pos"].size()
        pos, team, group, mask = map(
            lambda x: rearrange(x, "B T ... -> (B T) ..."),
            (batch["pos"], batch["team"], batch["group"], batch["attention_mask"]),
        )
        entity_embeddings = self.embed_entity(B, T, L, deterministic=self.deterministic)
        latents = self.encode(
            pos=pos,
            team=team,
            group=group,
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
    def encode(
        self, pos: Tensor, team: Tensor, group: Tensor, entity_embeddings: Tensor, mask=None
    ) -> Tensor:
        return self.first_stage_model.encode(
            pos=pos, team=team, group=group, entity_embeddings=entity_embeddings, mask=mask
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

    @property
    def shift(self) -> float:
        return self.first_stage_model.hparams.shift

    def on_test_epoch_start(self) -> None:
        self.deterministic = True
        self.test_step_outputs = {
            "ades": [],
            "fdes": [],
            "ades_post": [],
            "fdes_post": [],
        }

    def test_step(
        self, batch: Dict[str, Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> Tensor:
        # We remove the conditiong frames and the ball position from targets.
        mask = rearrange(batch["attention_mask"][:, -1, 1:], "B L -> (B L)")
        true_pos = batch["pos"][:, self.hparams.cond_idx[1] :, 1:].clone()
        true_pos = rearrange(true_pos, "B T L D -> (B L) T D")[mask]

        # Sanity check to make sure target is not used in the conditioning.
        batch["pos"][:, self.hparams.cond_idx[1] :] = 0
        batch["group"][:, self.hparams.cond_idx[1] :] = 0
        batch["team"][:, self.hparams.cond_idx[1] :] = 0
        assert batch["pos"][:, self.hparams.cond_idx[1] :].sum() == 0
        assert batch["group"][:, self.hparams.cond_idx[1] :].sum() == 0
        assert batch["team"][:, self.hparams.cond_idx[1] :].sum() == 0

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
            # Reproducibilit
            batch_seeds = torch.tensor(B * [k])

            preds_pos = self.sample(batch, batch_seeds=batch_seeds)["pos"]
            preds_pos = rearrange(preds_pos, "(B T) L D -> B T L D", B=B)
            preds_pos = preds_pos[:, self.hparams.cond_idx[1] :, 1:]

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
        self.test_step_outputs["ades"].append(ades)
        self.test_step_outputs["fdes"].append(fdes)

        if self.hparams.post_process:
            res_centers = kmeans_fn(all_final_frames).centers
            dis = torch.norm(
                all_final_frames[:, :, None, :] - res_centers[:, None, :, :], dim=-1
            )  # [B, K, C]
            index = dis.argmin(dim=1)

            selected_traj = all_traj[torch.arange(all_traj.size(0))[:, None], index]
            ades, fdes = _compute_errors(selected_traj, all_target)
            self.test_step_outputs["ades_post"].append(ades)
            self.test_step_outputs["fdes_post"].append(fdes)

    def on_test_epoch_end(self) -> Tensor:
        ades = torch.cat(self.test_step_outputs["ades"])
        fdes = torch.cat(self.test_step_outputs["fdes"])

        self.log("test/ade", self.scale * ades.mean())
        self.log("test/fde", self.scale * fdes.mean())

        if self.hparams.post_process:
            ades_post = torch.cat(self.test_step_outputs["ades_post"])
            fdes_post = torch.cat(self.test_step_outputs["fdes_post"])
            self.log("test/ade_post", self.scale * ades_post.mean())
            self.log("test/fde_post", self.scale * fdes_post.mean())

        self.deterministic = False
