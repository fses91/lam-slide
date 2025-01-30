from functools import partial

import torch
import torch.nn as nn
from einops import repeat

from src.modules.torch_modules import CrossAttentionBlock, SelfAttentionBlock


class PerceiverEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        num_latents: int,
        latent_dim: int,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
        cross_heads: int = 1,
        cross_dim_head: int = 64,
        latent_heads: int = 4,
        latent_dim_head: int = 64,
        abs_pos_emb: bool = True,
        abs_time_emb: bool = True,
        depth: int = 4,
        qk_norm: bool = False,
        input_self_attn: bool = False,
    ):
        super().__init__()
        self.input_self_attn = None
        if input_self_attn:
            self.input_self_attn = CrossAttentionBlock(
                dim=dim,
                heads=cross_heads,
                dim_head=cross_dim_head,
                act=act,
                qk_norm=qk_norm,
            )

        self.latents = nn.Parameter(torch.randn(num_latents, latent_dim))
        self.cross_attn_block = CrossAttentionBlock(
            dim=latent_dim,
            heads=cross_heads,
            dim_head=cross_dim_head,
            act=act,
            context_dim=dim,
            qk_norm=qk_norm,
        )

        self.attn_blocks = nn.ModuleList([])
        for _ in range(depth):
            self.attn_blocks.append(
                CrossAttentionBlock(
                    dim=latent_dim,
                    heads=latent_heads,
                    dim_head=latent_dim_head,
                    act=act,
                    qk_norm=qk_norm,
                )
            )

    def forward(self, x, mask=None):
        queries = repeat(self.latents, "n d -> b n d", b=x.shape[0])

        if self.input_self_attn is not None:
            x = self.input_self_attn(x, mask=mask)

        x = self.cross_attn_block(queries, context=x, mask=mask)
        for self_attn in self.attn_blocks:
            x = self_attn(x)

        return x


class PerceiverEncoderV2(nn.Module):

    def __init__(
        self,
        dim_input: int,
        dim_latent: int,
        dim_head_cross: int,
        dim_head_latent: int,
        num_latents: int,
        num_head_cross: int,
        num_head_latent: int,
        num_block_attn: int,
        qk_norm: bool,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, dim_latent))
        self.block_attn_cross = CrossAttentionBlock(
            dim=dim_latent,
            heads=num_head_cross,
            dim_head=dim_head_cross,
            act=act,
            context_dim=dim_input,
            qk_norm=qk_norm,
        )

        self.blocks_attn = nn.ModuleList([])
        for _ in range(num_block_attn):
            self.blocks_attn.append(
                CrossAttentionBlock(
                    dim=dim_latent,
                    heads=num_head_latent,
                    dim_head=dim_head_latent,
                    act=act,
                    qk_norm=qk_norm,
                )
            )

    def forward(self, x, mask=None):
        B, _, _ = x.size()
        queries = repeat(self.latents, "N D -> B N D", B=B)
        x = self.block_attn_cross(queries, context=x, mask=mask)
        for self_attn in self.blocks_attn:
            x = self_attn(x)
        return x


class PerceiverEncoderV3(nn.Module):

    def __init__(
        self,
        dim_input: int,
        dim_latent: int,
        dim_head_cross: int,
        dim_head_latent: int,
        num_latents: int,
        num_head_cross: int,
        num_head_latent: int,
        num_block_cross: int,
        num_block_attn: int,
        qk_norm: bool,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, dim_latent))

        self.cross_attn_blocks = nn.ModuleList([])
        for _ in range(num_block_cross):
            self.cross_attn_blocks.append(
                CrossAttentionBlock(
                    dim=dim_latent,
                    heads=num_head_cross,
                    dim_head=dim_head_cross,
                    act=act,
                    context_dim=dim_input,
                    qk_norm=qk_norm,
                )
            )

        self.blocks_attn = nn.ModuleList([])
        for _ in range(num_block_attn):
            self.blocks_attn.append(
                SelfAttentionBlock(
                    dim=dim_latent,
                    heads=num_head_latent,
                    dim_head=dim_head_latent,
                    act=act,
                    qk_norm=qk_norm,
                )
            )

    def forward(self, x, mask=None):
        B, _, _ = x.size()
        latents = repeat(self.latents, "N D -> B N D", B=B)

        for cross_attn in self.cross_attn_blocks:
            latents = cross_attn(latents, context=x, mask=mask)
        for self_attn in self.blocks_attn:
            latents = self_attn(latents)
        return latents


class PerceiverEncoderV3Mixer(nn.Module):

    def __init__(
        self,
        dim_input: int,
        dim_latent: int,
        dim_head_cross: int,
        dim_head_latent: int,
        num_latents: int,
        num_head_cross: int,
        num_head_latent: int,
        num_block_cross: int,
        num_block_attn: int,
        qk_norm: bool,
        mul_mixer: int,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, dim_latent))

        self.cross_attn_blocks = nn.ModuleList([])
        for _ in range(num_block_cross):
            self.cross_attn_blocks.append(
                nn.ModuleList(
                    [
                        CrossAttentionBlock(
                            dim=dim_latent,
                            heads=num_head_cross,
                            dim_head=dim_head_cross,
                            act=act,
                            context_dim=dim_input,
                            qk_norm=qk_norm,
                        ),
                        nn.Sequential(
                            nn.Conv1d(num_latents, num_latents * mul_mixer, 1),
                            nn.GELU(),
                            nn.Conv1d(num_latents * mul_mixer, num_latents, 1),
                        ),
                    ]
                )
            )

        self.blocks_attn = nn.ModuleList([])
        for _ in range(num_block_attn):
            self.blocks_attn.append(
                SelfAttentionBlock(
                    dim=dim_latent,
                    heads=num_head_latent,
                    dim_head=dim_head_latent,
                    act=act,
                    qk_norm=qk_norm,
                )
            )

    def forward(self, x, mask=None):
        B, _, _ = x.size()
        latents = repeat(self.latents, "N D -> B N D", B=B)
        for cross_attn, mixer in self.cross_attn_blocks:
            latents = cross_attn(latents, context=x, mask=mask)
            latents = mixer(latents) + latents
        for self_attn in self.blocks_attn:
            latents = self_attn(latents)
        return latents
