# Based on https://github.com/black-forest-labs/flux

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from einops import rearrange, repeat
from torch import Tensor, einsum, nn

from src.modules.embeddings import get_1d_sincos_pos_embed_from_grid


def gelu(x):
    """Implementation of the gelu activation function.

    For information: OpenAI GPT's gelu is slightly different
    (and gives slightly different results):
    0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))
    """
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class EmbedND(nn.Module):
    def __init__(self, dim: int, theta: int, axes_dim: list[int]):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: Tensor) -> Tensor:
        n_axes = ids.shape[-1]
        emb = torch.cat(
            [rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(n_axes)],
            dim=-3,
        )

        return emb.unsqueeze(1)


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pe: Tensor | None = None,
    mode: str = "scaled_dot_product",
) -> Tensor:
    q, k = apply_rope(q, k, pe) if pe is not None else (q, k)
    if mode == "scaled_dot_product":
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    else:
        x = attention_linear(q, k, v)
    x = rearrange(x, "B H L D -> B L (H D)")
    return x


def attention_linear(
    q: Tensor,
    k: Tensor,
    v: Tensor,
) -> Tensor:
    """
    https://github.com/lucidrains/linear-attention-transformer
    """
    dim = q.size(-1)
    q = q.softmax(dim=-1)
    k = k.softmax(dim=-2)
    q = q * dim**-0.5
    context = einsum("bhnd,bhne->bhde", k, v)
    x = einsum("bhnd,bhde->bhne", q, context)
    return x


def rope(pos: Tensor, dim: int, theta: int) -> Tensor:
    assert dim % 2 == 0
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / (theta**scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def apply_rope(xq: Tensor, xk: Tensor, freqs_cis: Tensor) -> tuple[Tensor, Tensor]:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    xq_out = freqs_cis[..., 0] * xq_[..., 0] + freqs_cis[..., 1] * xq_[..., 1]
    xk_out = freqs_cis[..., 0] * xk_[..., 0] + freqs_cis[..., 1] * xk_[..., 1]
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)


def timestep_embedding(t: Tensor, dim, max_period=10000, time_factor: float = 1000.0):
    """Create sinusoidal timestep embeddings.

    :param t: a 1-D Tensor of N indices, one per batch element. These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an (N, D) Tensor of positional embeddings.
    """
    t = time_factor * t
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(t.device)

    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        embedding = embedding.to(t)
    return embedding


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim, bias=True)
        self.silu = nn.SiLU()
        self.out_layer = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor):
        x_dtype = x.dtype
        x = x.float()
        rrms = torch.rsqrt(torch.mean(x**2, dim=-1, keepdim=True) + 1e-6)
        return (x * rrms).to(dtype=x_dtype) * self.scale


class QKNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        q = self.query_norm(q)
        k = self.key_norm(k)
        return q.to(v), k.to(v)


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attention_mode: str = "scaled_dot_product",
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.attention_mode = attention_mode

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.norm = QKNorm(head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, pe: Tensor | None = None) -> Tensor:
        qkv = self.qkv(x)
        q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        q, k = self.norm(q, k, v)
        x = attention(q, k, v, pe=pe, mode=self.attention_mode)
        x = self.proj(x)
        return x


@dataclass
class ModulationOut:
    shift: Tensor
    scale: Tensor
    gate: Tensor


class Modulation(nn.Module):
    def __init__(self, dim: int, double: bool):
        super().__init__()
        self.is_double = double
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=True)

    def forward(self, vec: Tensor) -> tuple[ModulationOut, ModulationOut | None]:
        out = self.lin(nn.functional.silu(vec))[:, None, :].chunk(self.multiplier, dim=-1)

        return (
            ModulationOut(*out[:3]),
            ModulationOut(*out[3:]) if self.is_double else None,
        )


class ModulationTriple(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.multiplier = 9
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=True)

    def forward(self, vec: Tensor) -> tuple[ModulationOut, ModulationOut, ModulationOut]:
        out = self.lin(nn.functional.silu(vec))[:, None, :].chunk(self.multiplier, dim=-1)
        return (
            ModulationOut(*out[:3]),
            ModulationOut(*out[3:6]),
            ModulationOut(*out[6:]),
        )


class DoubleStreamBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float,
        qkv_bias: bool = False,
        attention_mode: str = "scaled_dot_product",
    ):
        super().__init__()

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.attention_mode = attention_mode

        self.xt_mod = Modulation(hidden_size, double=True)
        self.xt_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.xt_atnn = SelfAttention(
            dim=hidden_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attention_mode=self.attention_mode,
        )

        self.xt_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.xt_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=True),
        )

        self.x0_mod = Modulation(hidden_size, double=True)
        self.x0_norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.x0_attn = SelfAttention(
            dim=hidden_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attention_mode=self.attention_mode,
        )

        self.x0_norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.txt_mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden_dim, hidden_size, bias=True),
        )

    def forward(
        self, xt: Tensor, x0: Tensor, vec: Tensor, pe: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        xt_mod1, xt_mod2 = self.xt_mod(vec)
        x0_mod1, x0_mod2 = self.x0_mod(vec)

        # prepare image for attention
        xt_modulated = self.xt_norm1(xt)
        xt_modulated = (1 + xt_mod1.scale) * xt_modulated + xt_mod1.shift
        xt_qkv = self.xt_atnn.qkv(xt_modulated)
        xt_q, xt_k, xt_v = rearrange(xt_qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        xt_q, xt_k = self.xt_atnn.norm(xt_q, xt_k, xt_v)

        # prepare txt for attention
        x0_modulated = self.x0_norm1(x0)
        x0_modulated = (1 + x0_mod1.scale) * x0_modulated + x0_mod1.shift
        x0_qkv = self.x0_attn.qkv(x0_modulated)
        x0_q, x0_k, x0_v = rearrange(x0_qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        x0_q, x0_k = self.x0_attn.norm(x0_q, x0_k, x0_v)

        # run actual attention
        q = torch.cat((x0_q, xt_q), dim=2)
        k = torch.cat((x0_k, xt_k), dim=2)
        v = torch.cat((x0_v, xt_v), dim=2)

        attn = attention(q, k, v, pe=pe)
        x0_attn, xt_attn = attn[:, : x0.shape[1]], attn[:, x0.shape[1] :]

        # calculate the xt blocks
        xt = xt + xt_mod1.gate * self.xt_atnn.proj(xt_attn)
        xt = xt + xt_mod2.gate * self.xt_mlp(
            (1 + xt_mod2.scale) * self.xt_norm2(xt) + xt_mod2.shift
        )

        # calculate the x0 blocks
        x0 = x0 + x0_mod1.gate * self.x0_attn.proj(x0_attn)
        x0 = x0 + x0_mod2.gate * self.txt_mlp(
            (1 + x0_mod2.scale) * self.x0_norm2(x0) + x0_mod2.shift
        )
        return xt, x0


class SingleStreamBlock(nn.Module):
    """
    A DiT block with parallel linear layers as described in
    https://arxiv.org/abs/2302.05442 and adapted modulation interface.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_scale: float | None = None,
        attention_mode: str = "scaled_dot_product",
    ):
        super().__init__()
        self.hidden_dim = hidden_size
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.attention_mode = attention_mode

        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        # qkv and mlp_in
        self.linear1 = nn.Linear(hidden_size, hidden_size * 3 + self.mlp_hidden_dim)
        # proj and mlp_out
        self.linear2 = nn.Linear(hidden_size + self.mlp_hidden_dim, hidden_size)

        self.norm = QKNorm(head_dim)

        self.hidden_size = hidden_size
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.mlp_act = nn.GELU(approximate="tanh")
        self.modulation = Modulation(hidden_size, double=False)

    def forward(self, x: Tensor, vec: Tensor, pe: Tensor | None = None) -> Tensor:
        mod, _ = self.modulation(vec)
        x_mod = (1 + mod.scale) * self.pre_norm(x) + mod.shift
        qkv, mlp = torch.split(
            self.linear1(x_mod), [3 * self.hidden_size, self.mlp_hidden_dim], dim=-1
        )

        q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        q, k = self.norm(q, k, v)

        # compute attention
        attn = attention(q, k, v, pe=pe, mode=self.attention_mode)
        # compute activation in mlp stream, cat again and run second linear layer
        output = self.linear2(torch.cat((attn, self.mlp_act(mlp)), 2))
        return x + mod.gate * output


class ParallelMLPAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_scale: float | None = None,
        attention_mode: str = "scaled_dot_product",
    ):
        super().__init__()
        self.hidden_dim = hidden_size
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.attention_mode = attention_mode

        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.linear1 = nn.Linear(hidden_size, hidden_size * 3 + self.mlp_hidden_dim)
        self.linear2 = nn.Linear(hidden_size + self.mlp_hidden_dim, hidden_size)

        self.norm = QKNorm(head_dim)

        self.hidden_size = hidden_size
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.mlp_act = nn.GELU(approximate="tanh")

    def forward(self, x: Tensor, pe: Tensor | None = None) -> Tensor:
        qkv, mlp = torch.split(
            self.linear1(x), [3 * self.hidden_size, self.mlp_hidden_dim], dim=-1
        )
        q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        q, k = self.norm(q, k, v)

        attn = attention(q, k, v, pe=pe, mode=self.attention_mode)
        output = self.linear2(torch.cat((attn, self.mlp_act(mlp)), 2))
        return output


class ParallelMLPAttentionV2(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_scale: float | None = None,
        attention_mode: str = "scaled_dot_product",
    ):
        super().__init__()
        self.hidden_dim = hidden_size
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.attention_mode = attention_mode

        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.linear1 = nn.Linear(hidden_size, hidden_size * 3 + self.mlp_hidden_dim)
        self.linear2 = nn.Linear(hidden_size + self.mlp_hidden_dim, hidden_size)

        self.norm = QKNorm(head_dim)

        self.hidden_size = hidden_size
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

    def forward(self, x: Tensor, pe: Tensor | None = None) -> Tensor:
        qkv, mlp = torch.split(
            self.linear1(x), [3 * self.hidden_size, self.mlp_hidden_dim], dim=-1
        )
        q, k, v = rearrange(qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads)
        q, k = self.norm(q, k, v)

        attn = attention(q, k, v, pe=pe, mode=self.attention_mode)
        output = self.linear2(torch.cat((attn, gelu(mlp)), 2))
        return output


class Mixer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_scale: float | None = None,
    ):
        super().__init__()


class SingleStreamBlockV2(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_scale: float | None = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_size
        self.num_heads = num_heads
        head_dim = hidden_size // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        # qkv spatial
        self.linear1 = nn.Linear(hidden_size, hidden_size * 3 + self.mlp_hidden_dim)
        # qkv temporal
        self.linear2 = nn.Linear(hidden_size, hidden_size * 3)
        # proj and mlp_out
        self.linear3 = nn.Linear(hidden_size + self.mlp_hidden_dim, hidden_size)

        self.norm = QKNorm(head_dim)

        self.hidden_size = hidden_size
        self.pre_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.mlp_act = nn.GELU(approximate="tanh")
        self.modulation = ModulationTriple(hidden_size)

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        pe_spatial: Tensor | None = None,
        pe_temporal: Tensor | None = None,
    ) -> Tensor:
        B, T, S, _ = x.size()
        mod1, mod2, mod3 = self.modulation(t)

        residual = x
        x = modulate(self.pre_norm(x), mod1.shift, mod1.scale)
        qkv, mlp = torch.split(
            self.linear1(x), [3 * self.hidden_size, self.mlp_hidden_dim], dim=-1
        )
        q, k, v = rearrange(qkv, "B T L (K H D) -> K (B T) H L D", K=3, H=self.num_heads)
        q, k = self.norm(q, k, v)
        x = attention(q, k, v, pe=pe_spatial)
        x = rearrange(x, "(B T) S D -> B T S D", B=B)
        x = residual + mod1.gate.unsqueeze(1) * x

        # temporal attention
        residual = x
        x = modulate(self.pre_norm(x), mod2.shift, mod2.scale)
        qkv = self.linear2(x)
        q, k, v = rearrange(qkv, "B T L (K H D) -> K (B L) H T D", K=3, H=self.num_heads)
        q, k = self.norm(q, k, v)
        x = attention(q, k, v, pe=pe_temporal)
        x = rearrange(x, "(B S) T D -> B T S D", B=B)
        x = residual + mod2.gate.unsqueeze(1) * x

        # mlp
        residual = x
        x = self.linear3(torch.cat((x, self.mlp_act(mlp)), 3))
        return residual + mod3.gate.unsqueeze(1) * x


class LastLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x: Tensor, vec: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=1)
        x = (1 + scale[:, None, :]) * self.norm_final(x) + shift[:, None, :]
        x = self.linear(x)
        return x


class MMDit(nn.Module):
    def __init__(
        self,
        depth: int,
        depth_single_blocks: int,
        in_dim: int,
        hidden_size: int,
        num_heads: int,
        vec_in_dim: int,
        mlp_ratio: float = 2,
        qkv_bias: bool = False,
    ):
        super().__init__()

        self.in_dim = in_dim
        self.out_dim = self.in_dim
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"Hidden size {hidden_size} must be divisible by num_heads {num_heads}"
            )

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.xt_in = nn.Linear(self.in_dim, self.hidden_size, bias=True)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=self.hidden_size)
        self.vector_in = MLPEmbedder(vec_in_dim, self.hidden_size)
        self.x0_in = nn.Linear(in_dim, self.hidden_size)

        self.double_blocks = nn.ModuleList(
            [
                DoubleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                )
                for _ in range(depth)
            ]
        )

        self.single_blocks = nn.ModuleList(
            [
                SingleStreamBlock(self.hidden_size, self.num_heads, mlp_ratio=mlp_ratio)
                for _ in range(depth_single_blocks)
            ]
        )

        self.final_layer = LastLayer(self.hidden_size, 1, self.out_dim)

    def forward(
        self,
        xt: Tensor,
        x0: Tensor,
        t: Tensor,
        y: Tensor = None,
    ) -> Tensor:
        if xt.ndim != 3 or x0.ndim != 3:
            raise ValueError("Input xt and x0 tensors must have 3 dimensions.")

        # running on sequences xt
        xt = self.xt_in(xt)
        vec = self.time_in(timestep_embedding(t, 256))
        if y is not None:
            vec = vec + self.vector_in(y)

        x0 = self.x0_in(x0)

        for block in self.double_blocks:
            xt, x0 = block(xt=xt, x0=x0, vec=vec)

        xt = torch.cat((x0, xt), 1)
        for block in self.single_blocks:
            xt = block(xt, vec=vec)
        xt = xt[:, x0.shape[1] :, ...]

        xt = self.final_layer(xt, vec)  # (N, T, patch_size ** 2 * out_channels)
        return xt


class SpatTempLayer(nn.Module):

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.spatial_block = SingleStreamBlock(hidden_size, num_heads, mlp_ratio)
        self.temporal_block = SingleStreamBlock(hidden_size, num_heads, mlp_ratio)

    def forward(
        self,
        x: Tensor,
        T: int,
        S: int,
        mod_spatial: Tensor,
        mod_temporal: Tensor,
        pe_spatial: Tensor | None = None,
        pe_temporal: Tensor | None = None,
    ) -> Tensor:
        x = self.spatial_block(x=x, vec=mod_spatial, pe=pe_spatial)
        x = rearrange(x, "(B T) S D -> (B S) T D", T=T)
        x = self.temporal_block(x=x, vec=mod_temporal, pe=pe_temporal)
        x = rearrange(x, "(B S) T D -> (B T) S D", S=S)
        return x


class DitTemp(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        depth: int = 5,
        n_timesteps: int = 10,
        n_latents: int = 32,
        theta: int = 10_000,
        qkv_bias: bool = False,
        abs_pos_emb: bool = True,
        abs_time_emb: bool = True,
        checkpointing: bool = False,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = self.in_dim
        self.n_timesteps = n_timesteps
        self.n_latents = n_latents
        self.checkpointing = checkpointing
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"Hidden size {hidden_size} must be divisible by num_heads {num_heads}"
            )
        pe_dim = hidden_size // num_heads
        self.pe_embedder = EmbedND(dim=pe_dim, theta=theta, axes_dim=[pe_dim])
        self.xt_in = nn.Linear(in_dim, hidden_size, bias=True)
        self.x0_in = nn.Linear(in_dim, hidden_size, bias=True)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=hidden_size)

        self.abs_pos_emb = abs_pos_emb
        self.abs_time_emb = abs_time_emb
        # self.vector_in = MLPEmbedder(vec_in_dim, hidden_size)

        # Create pairs of spatial and temporal blocks
        self.blocks = nn.ModuleList(
            [SingleStreamBlockV2(hidden_size, num_heads, mlp_ratio) for _ in range(depth)]
        )

        self.final_layer = LastLayer(hidden_size, 1, self.out_dim)

        if abs_pos_emb:
            self.register_buffer(
                "pos_embed",
                nn.Parameter(torch.zeros(1, 1, n_latents, hidden_size), requires_grad=False),
            )

        if abs_time_emb:
            self.register_buffer(
                "time_embed",
                nn.Parameter(torch.zeros(1, n_timesteps, 1, hidden_size), requires_grad=False),
            )

        self.reset_parameters()

    def reset_parameters(self):
        if self.abs_pos_emb:
            pos_embed = get_1d_sincos_pos_embed_from_grid(
                self.pos_embed.shape[-1], np.arange(self.n_latents)
            )
            self.pos_embed.data.copy_(
                torch.from_numpy(pos_embed).float().unsqueeze(0).unsqueeze(0)
            )

        if self.abs_time_emb:
            time_embed = get_1d_sincos_pos_embed_from_grid(
                self.time_embed.shape[-1], np.arange(self.n_timesteps)
            )
            self.time_embed.data.copy_(
                torch.from_numpy(time_embed).float().unsqueeze(-2).unsqueeze(0)
            )

    def abs_time_embed(self, x: Tensor) -> Tensor:
        if self.abs_time_emb:
            return x + self.time_embed
        return x

    @lru_cache
    def temporal_rope_embedding(self, B: int, T: int, S: int, device: torch.device) -> EmbedND:
        ids = torch.arange(T, device=device)[None, :, None].expand(B * S, T, 1)
        return self.pe_embedder(ids)

    @lru_cache
    def spatial_rope_embedding(self, B: int, T: int, S: int, device: torch.device) -> EmbedND:
        ids = torch.arange(S, device=device)[None, :, None].expand(B * T, S, 1)
        return self.pe_embedder(ids)

    def forward(self, x: Tensor, t: Tensor, x0: Tensor) -> Tensor:
        B, T, S, _ = x.size()
        residual = x

        x = self.xt_in(x)
        x = self.abs_time_embed(x)
        x = x + self.x0_in(x0)

        t = self.time_in(timestep_embedding(t, 256))

        pe_spatial = self.spatial_rope_embedding(B, T, S, x.device)
        pe_temporal = self.temporal_rope_embedding(B, T, S, x.device)

        for block in self.blocks:
            x = block(
                x=x,
                t=t,
                pe_spatial=pe_spatial,
                pe_temporal=pe_temporal,
            )

        x = self.final_layer(
            rearrange(x, "B T S D -> (B T) S D"), repeat(t, "B D -> (B T) D", T=T)
        )
        x = rearrange(x, "(B T) S D -> B T S D", T=T)
        return residual + x
