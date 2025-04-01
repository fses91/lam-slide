import math
from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange
from torch import Tensor

from src.models.components.latent.mmdit import (
    EmbedND,
    MLPEmbedder,
    ModulationTriple,
    SelfAttention,
    gelu,
    modulate,
    timestep_embedding,
)


class DitTemporalLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attention_mode: str = "scaled_dot_product",
    ):
        super().__init__()
        self.modulation = ModulationTriple(hidden_size)
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.spatial_block = SelfAttention(
            dim=hidden_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attention_mode=attention_mode,
        )

        self.temporal_block = SelfAttention(
            dim=hidden_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attention_mode=attention_mode,
        )

        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: Tensor, t: Tensor, pe_spatial: EmbedND, pe_temporal: EmbedND) -> Tensor:
        _, T, L, _ = x.size()

        mod1, mod2, mod3 = self.modulation(t)
        residual = x
        x = modulate(self.pre_norm(x), mod1.shift, mod1.scale)
        x = rearrange(x, "B T L D -> (B T) L D", L=L)
        x = self.spatial_block(x=x, pe=pe_spatial)
        x = rearrange(x, "(B T) L D -> B T L D", T=T)
        x = residual + mod1.gate.unsqueeze(1) * x

        residual = x
        x = modulate(self.pre_norm(x), mod2.shift, mod2.scale)
        x = rearrange(x, "B T L D -> (B L) T D", L=L)
        x = self.temporal_block(x=x, pe=pe_temporal)
        x = rearrange(x, "(B L) T D -> B T L D", L=L)
        x = residual + mod2.gate.unsqueeze(1) * x

        residual = x
        x = modulate(self.pre_norm(x), mod3.shift, mod3.scale)
        x = self.fc2(gelu(self.fc1(x)))
        x = residual + mod3.gate.unsqueeze(1) * x

        return x


class LatentSIV4(nn.Module):

    def __init__(
        self,
        depth: int,
        in_dim: int,
        hidden_size: int,
        num_heads: int,
        vec_in_dim: Optional[int] = None,
        theta: int = 10_000,
        checkpointing: bool = False,
        normalize: bool = False,
        attention_mode: str = "scaled_dot_product",
        reset_parameters: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = self.in_dim
        self.hidden_size = hidden_size
        self.checkpointing = checkpointing
        self.normalize = normalize
        self.attention_mode = attention_mode

        if hidden_size % num_heads != 0:
            raise ValueError(
                f"Hidden size {hidden_size} must be divisible by num_heads {num_heads}"
            )
        pe_dim = hidden_size // num_heads

        self.x_in = nn.Linear(in_dim, hidden_size)
        self.cond_to_emb = nn.Linear(in_dim, hidden_size)
        self.mask_to_emb = nn.Embedding(2, hidden_size)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=hidden_size)
        if vec_in_dim is not None:
            self.vec_in = MLPEmbedder(in_dim=vec_in_dim, hidden_dim=hidden_size)
        self.pe_embedder = EmbedND(dim=pe_dim, theta=theta, axes_dim=[pe_dim])
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(
                DitTemporalLayer(
                    hidden_size=hidden_size, num_heads=num_heads, attention_mode=attention_mode
                )
            )

        self.linear = nn.Linear(hidden_size, self.out_dim)

        if reset_parameters:
            self.reset_parameters()

    def reset_parameters(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight, gain=1.0 / math.sqrt(2))
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        nn.init.normal_(self.time_in.in_layer.weight, std=0.02)
        nn.init.normal_(self.time_in.out_layer.weight, std=0.02)

        if hasattr(self, "vec_in"):
            nn.init.normal_(self.vec_in.in_layer.weight, std=0.02)
            nn.init.normal_(self.vec_in.out_layer.weight, std=0.02)

        for block in self.blocks:
            nn.init.normal_(block.modulation.lin.weight, std=0.00)
            nn.init.normal_(block.modulation.lin.bias, std=0.00)

        nn.init.normal_(self.linear.weight, std=0.00)
        nn.init.normal_(self.linear.bias, std=0.00)

    def temporal_rope_embedding(self, B: int, T: int, L: int, device: torch.device) -> Tensor:
        return self.pe_embedder(torch.arange(T, device=device)[None, :, None]).expand(
            B * L, -1, -1, -1, -1, -1
        )

    def spatial_rope_embedding(self, B: int, T: int, L: int, device: torch.device) -> Tensor:
        return self.pe_embedder(torch.arange(L, device=device)[None, :, None]).expand(
            B * T, -1, -1, -1, -1, -1
        )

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

        t = self.time_in(timestep_embedding(t, 256))
        pe_spatial = self.spatial_rope_embedding(B, T, L, x.device)
        pe_temporal = self.temporal_rope_embedding(B, T, L, x.device)

        for block in self.blocks:
            x = block(x=x, t=t, pe_spatial=pe_spatial, pe_temporal=pe_temporal)

        x = self.linear(x)
        return x
