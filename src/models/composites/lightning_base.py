from typing import Any, Dict, Optional, Tuple

import lightning as L
import torch
from einops import rearrange, repeat
from hydra.utils import instantiate
from torch import Tensor

from src.modules.torch_modules import StackedRandomGenerator
from src.modules.transport.transport import Sampler
from src.utils.pylogger import RankedLogger
from src.utils.tensor_utils import tensor_tree_map

log = RankedLogger(__name__, rank_zero_only=True)


class LightningBase(L.LightningModule):
    def __init__(
        self,
    ):
        super().__init__()
        self.ema = None
        self.cached_weights = None

    def setup(self, stage: Optional[str] = None):
        if self.hparams.ema is not None:
            self.ema = instantiate(self.hparams.ema)(model=self)

    def load_ema_weights(self):
        # model.state_dict() contains references to model weights rather
        # than copies. Therefore, we need to clone them before calling
        # load_state_dict().
        print("Loading EMA weights")
        clone_param = lambda t: t.detach().clone()
        self.cached_weights = tensor_tree_map(clone_param, self.state_dict())
        self.load_state_dict(self.ema.state_dict()["params"])

    def restore_cached_weights(self):
        print("Restoring cached weights")
        if self.cached_weights is not None:
            self.load_state_dict(self.cached_weights)
            self.cached_weights = None

    def on_before_zero_grad(self, *args, **kwargs):
        if self.ema:
            self.ema.update(self)

    def on_train_start(self):
        if self.ema:
            if self.ema.device != self.device:
                self.ema.to(self.device)

    def on_validation_start(self):
        if self.ema:
            if self.ema.device != self.device:
                self.ema.to(self.device)
            if self.cached_weights is None:
                self.load_ema_weights()

    def on_validation_end(self):
        if self.ema:
            self.restore_cached_weights()

    def on_test_start(self):
        if self.ema:
            if self.ema.device != self.device:
                self.ema.to(self.device)
            if self.cached_weights is None:
                self.load_ema_weights()

    def on_test_end(self):
        if self.ema:
            self.restore_cached_weights()

    def on_load_checkpoint(self, checkpoint):
        print(f"Loading EMA state dict from checkpoint {checkpoint['epoch']}")
        if self.hparams.ema is not None:
            self.ema = instantiate(self.hparams.ema)(model=self)
            self.ema.load_state_dict(checkpoint["ema"])

    def on_save_checkpoint(self, checkpoint):
        if self.ema:
            if self.cached_weights is not None:
                self.restore_cached_weights()
            checkpoint["ema"] = self.ema.state_dict()

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = instantiate(self.hparams.optimizer)(
            params=filter(lambda p: p.requires_grad, self.trainer.model.parameters())
        )
        if self.hparams.scheduler is not None:
            scheduler = instantiate(self.hparams.scheduler)(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": self.hparams.monitor,
                    "interval": self.hparams.interval,
                    "frequency": 1,
                },
            }
        return {"optimizer": optimizer}


class FirstStageLightningBase(LightningBase):

    def forward(self, batch: Dict[str, Tensor]) -> Tensor:
        return self.backbone(batch)

    def model_step(self, batch: Dict[str, Tensor]) -> Tuple[Tensor, Tensor]:
        preds = self(batch)
        loss = self.loss(preds=preds, target=batch)
        return loss, preds

    def decode(self, latents: Tensor, entity_embeddings: Tensor) -> torch.Tensor:
        return self.backbone.decode(
            z=latents,
            entity_embeddings=entity_embeddings,
        )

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


class SecondStageCondLightningBase(LightningBase):
    """Base class for second stage models that use conditioning.

    This class depends on hparams set in subclass, not clean but convenient for development.
    """

    def forward(self, xt: Tensor, t: Tensor, **model_kwargs) -> Tensor:
        return self.backbone(x=xt, t=t, **model_kwargs)

    def model_step(self, batch: Dict[str, Tensor]) -> Dict[str, Tensor]:
        output = self.si.training_losses(
            model=self, x1=batch["x1"], model_kwargs=batch["model_kwargs"]
        )
        loss = output["loss"].mean()
        pred = output["pred"]
        return loss, pred

    def decode(self, latents: Tensor, entity_embeddings: Tensor) -> Tensor:
        return self.first_stage_model.decode(latents=latents, entity_embeddings=entity_embeddings)

    @torch.no_grad()
    def embed_entity(self, B: int, T: int, L: int, deterministic: bool = False) -> Tensor:
        """Embed entity embeddings for each timestep. The entity embeddings are the same for each
        sample in the batch.

        Args:
            B: Batch size.
            T: Number of timesteps.
            L: Sequence length.
            device: Device to embed the entity embeddings on.
        Returns:
            Tensor: Embedded entity embeddings.
        """
        return repeat(
            self.first_stage_model.embed_entity(
                batch_size=B,
                seq_len=L,
                device=self.device,
                deterministic=deterministic,
            ),
            "B L D -> (B T) L D",
            T=T,
        )

    @torch.no_grad()
    def sample(self, batch: Dict[str, Tensor], batch_seeds=None) -> Dict[str, Tensor]:
        sample_fn = Sampler(self.si).get_sample_fn(
            self.hparams.sampling_method, self.hparams.sampling_kwargs
        )
        B = batch["pos"].size()[0]

        for key in batch.keys():
            if isinstance(batch[key], torch.Tensor) and batch[key].device != self.device:
                batch[key] = batch[key].to(self.device)

        batch = self.prepare_batch(batch)
        model_kwargs = batch["model_kwargs"]

        if batch_seeds is not None:
            generator = StackedRandomGenerator(self.device, batch_seeds)
            noise = generator.randn_like(model_kwargs["x_cond"])
        else:
            noise = torch.randn_like(model_kwargs["x_cond"])

        latents = sample_fn(
            noise,
            self.forward,
            **model_kwargs,
        )[-1]

        latents, entity_embeddings = map(
            lambda x: rearrange(x, "B T L D -> (B T) L D", B=B),
            (latents, batch["entity_embeddings"]),
        )
        return self.decode(latents, entity_embeddings)

    @torch.no_grad()
    def setup_conditioning(self, latents: Tensor) -> Tuple[Tensor, Tensor]:
        """Setup conditioning for the second stage model.

        If mask_cond_mean is True, the conditioning is set to the mean of the visible/conditioning
        latents. Otherwise zero, we observe slightly better convergence with mean conditioning.
        """
        B, T, L, _ = latents.size()
        x_cond_mask = torch.zeros(B, T, L, dtype=int, device=self.device)
        x_cond_mask[:, self.hparams.cond_idx[0] : self.hparams.cond_idx[1]] = 1

        if self.hparams.mask_cond_mean:
            # Empirically, using the mean of the conditioning latents leads to slightly
            # better convergence.
            x_cond = torch.where(
                x_cond_mask.unsqueeze(-1).bool(),
                latents,
                latents[:, self.hparams.cond_idx[0] : self.hparams.cond_idx[1]]
                .mean(dim=1)
                .unsqueeze(1),
            )
        else:
            x_cond = torch.where(x_cond_mask.unsqueeze(-1).bool(), latents, 0.0)
        return x_cond, x_cond_mask
