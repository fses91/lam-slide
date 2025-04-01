from typing import Optional

import torch.nn as nn
from einops.layers.torch import Rearrange
from torch import Tensor
from torch.nn import Conv2d

from src.models.components.latent.mmdit import (
    MLPEmbedder,
    Modulation,
    modulate,
    timestep_embedding,
)
from src.modules.torch_modules import GELU


class LatentMixerLayer(nn.Module):

    def __init__(
        self,
        num_latents: int,
        num_timesteps: int,
        hidden_size: int,
        mult: int = 2,
    ):
        super().__init__()
        self.modulation = Modulation(hidden_size, double=True)
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.num_latents = num_latents
        self.hidden_size = hidden_size

        self.spatial_block = nn.Sequential(
            Rearrange("B T L D -> B L T D"),
            Conv2d(num_latents, num_latents * mult, 1),
            GELU(),
            Conv2d(num_latents * mult, num_latents, 1),
            Rearrange("B L T D -> B T L D"),
        )

        self.temporal_block = nn.Sequential(
            Conv2d(num_timesteps, num_timesteps * mult, 1),
            GELU(),
            Conv2d(num_timesteps * mult, num_timesteps, 1),
        )

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        _, T, L, _ = x.size()

        mod1, mod2 = self.modulation(y)
        residual = x
        x = modulate(self.pre_norm(x), mod1.shift, mod1.scale)
        x = self.spatial_block(x)
        x = residual + mod1.gate.unsqueeze(1) * x

        residual = x
        x = modulate(self.pre_norm(x), mod2.shift, mod2.scale)
        x = self.temporal_block(x)
        x = residual + mod2.gate.unsqueeze(1) * x
        return x


class LatentMixer(nn.Module):

    def __init__(
        self,
        depth: int,
        in_dim: int,
        hidden_size: int,
        num_latents: int,
        vec_in_dim: Optional[int] = None,
        mult: int = 2,
        num_timesteps: int = 10,
        normalize: bool = False,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = self.in_dim
        self.num_timesteps = num_timesteps
        self.normalize = normalize

        self.x_in = nn.Linear(in_dim, hidden_size)
        self.cond_to_emb = nn.Linear(in_dim, hidden_size)
        self.mask_to_emb = nn.Embedding(2, hidden_size)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=hidden_size)
        if vec_in_dim is not None:
            self.vec_in = MLPEmbedder(in_dim=vec_in_dim, hidden_dim=hidden_size)
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(
                LatentMixerLayer(
                    num_latents=num_latents,
                    num_timesteps=num_timesteps,
                    hidden_size=hidden_size,
                    mult=mult,
                )
            )

        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )
        self.linear = nn.Linear(hidden_size, self.out_dim)

    def forward(
        self, x: Tensor, t: Tensor, x_cond: Tensor, x_cond_mask: Tensor, y: Tensor = None
    ) -> Tensor:
        B, T, L, _ = x.size()
        x = self.x_in(x) + self.cond_to_emb(x_cond) + self.mask_to_emb(x_cond_mask)
        if self.normalize:
            x = nn.functional.layer_norm(x, (x.size(-1),))

        vec = self.time_in(timestep_embedding(t, 256))
        if y is not None:
            vec = vec + self.vec_in(y)

        for block in self.blocks:
            x = block(x=x, y=vec)

        shift, scale = self.adaLN_modulation(vec)[:, None, :].chunk(2, dim=-1)
        x = modulate(self.pre_norm(x), shift, scale)
        x = self.linear(x)
        return x
