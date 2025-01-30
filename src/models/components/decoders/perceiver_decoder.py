from functools import partial
from typing import Dict, Optional, Tuple

import torch.nn as nn

from src.modules.torch_modules import CrossAttentionBlock, SelfAttentionBlock
from src.utils.pylogger import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class PerceiverDecoder(nn.Module):
    def __init__(
        self,
        n_atom_types: int,
        queries_dim: int,
        queries_input_dim: int,
        latent_dim: int,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
        cross_heads: int = 1,
        cross_dim_head: int = 64,
        latent_heads: int = 4,
        latent_dim_head: int = 64,
        depth: int = 4,
        qk_norm: bool = False,
        pos_tanh_out: bool = True,
        scale: Optional[float] = None,
        # dropout_query: float = 0.0,
    ):
        super().__init__()
        self.pos_tanh_out = pos_tanh_out
        self.query_mlp = nn.Sequential(
            # nn.Dropout(dropout_query),
            nn.LayerNorm(queries_input_dim),
            nn.Linear(queries_input_dim, queries_dim * 4),
            act(),
            nn.Linear(queries_dim * 4, queries_dim * 4),
            nn.LayerNorm(queries_dim * 4),
            act(),
            nn.Linear(queries_dim * 4, queries_dim),
        )

        self.self_attn_blocks = nn.ModuleList([])
        for _ in range(depth):
            self.self_attn_blocks.append(
                CrossAttentionBlock(
                    latent_dim,
                    heads=latent_heads,
                    dim_head=latent_dim_head,
                    act=act,
                    qk_norm=qk_norm,
                )
            )

        self.pos_output_block = CrossAttentionBlock(
            dim=queries_dim,
            heads=cross_heads,
            dim_head=cross_dim_head,
            act=act,
            context_dim=latent_dim,
            qk_norm=qk_norm,
            scale=scale,
        )

        self.pos_output_layer = nn.Sequential(
            nn.LayerNorm(queries_dim),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, 3),
        )

        self.atom_type_output_block = CrossAttentionBlock(
            dim=queries_dim,
            heads=cross_heads,
            dim_head=cross_dim_head,
            act=act,
            context_dim=latent_dim,
            qk_norm=qk_norm,
            scale=scale,
        )

        self.atom_type_output_layer = nn.Sequential(
            nn.LayerNorm(queries_dim),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, n_atom_types),
        )

    def forward(self, latent, queries):
        queries = self.query_mlp(queries)

        for block in self.self_attn_blocks:
            latent = block(latent)

        out_block_pos = self.pos_output_block(queries, context=latent)

        out_pos = self.pos_output_layer(out_block_pos)
        if self.pos_tanh_out:
            out_pos = nn.functional.tanh(out_pos)

        out_block_atom_type = self.atom_type_output_block(queries, context=latent)
        out_atom_type = self.atom_type_output_layer(out_block_atom_type)

        return out_pos, out_atom_type


class PerceiverDecoderLN(nn.Module):
    def __init__(
        self,
        n_atom_types: int,
        queries_dim: int,
        queries_input_dim: int,
        latent_dim: int,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
        cross_heads: int = 1,
        cross_dim_head: int = 64,
        latent_heads: int = 4,
        latent_dim_head: int = 64,
        depth: int = 4,
        qk_norm: bool = False,
        scale: Optional[float] = None,
        dropout_query: float = 1.0,
    ):
        super().__init__()
        self.query_mlp = nn.Sequential(
            nn.Dropout(dropout_query),
            nn.LayerNorm(queries_input_dim),
            nn.Linear(queries_input_dim, queries_dim * 4),
            act(),
            nn.Linear(queries_dim * 4, queries_dim * 4),
            nn.LayerNorm(queries_dim * 4),
            act(),
            nn.Linear(queries_dim * 4, queries_dim),
        )

        self.self_attn_blocks = nn.ModuleList([])
        for _ in range(depth):
            self.self_attn_blocks.append(
                CrossAttentionBlock(
                    latent_dim,
                    heads=latent_heads,
                    dim_head=latent_dim_head,
                    act=act,
                    qk_norm=qk_norm,
                )
            )

        self.pos_output_block = CrossAttentionBlock(
            dim=queries_dim,
            heads=cross_heads,
            dim_head=cross_dim_head,
            act=act,
            context_dim=latent_dim,
            qk_norm=qk_norm,
            scale=scale,
        )

        self.pos_output_layer = nn.Sequential(
            nn.LayerNorm(queries_dim),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, 3),
        )

        self.atom_type_output_block = CrossAttentionBlock(
            dim=queries_dim,
            heads=cross_heads,
            dim_head=cross_dim_head,
            act=act,
            context_dim=latent_dim,
            qk_norm=qk_norm,
            scale=scale,
        )

        self.atom_type_output_layer = nn.Sequential(
            nn.LayerNorm(queries_dim),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, n_atom_types),
        )

    def forward(self, latent, queries):
        queries = self.query_mlp(queries)

        for block in self.self_attn_blocks:
            latent = block(latent)

        latent = nn.functional.layer_norm(latent, (latent.size(-1),))

        out_block_pos = self.pos_output_block(queries, context=latent)
        out_pos = self.pos_output_layer(out_block_pos)

        out_block_atom_type = self.atom_type_output_block(queries, context=latent)
        out_atom_type = self.atom_type_output_layer(out_block_atom_type)

        return out_pos, out_atom_type


class PerceiverDecoderV3(nn.Module):
    def __init__(
        self,
        n_atom_types: int,
        queries_dim: int,
        queries_input_dim: int,
        latent_dim: int,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
        cross_heads: int = 1,
        cross_dim_head: int = 64,
        latent_heads: int = 4,
        latent_dim_head: int = 64,
        depth: int = 4,
        qk_norm: bool = False,
        scale: Optional[float] = None,
        dropout_query: float = 0.1,
    ):
        super().__init__()
        self.query_mlp = nn.Sequential(
            nn.Dropout(dropout_query),
            nn.LayerNorm(queries_input_dim),
            nn.Linear(queries_input_dim, queries_dim * 2),
            act(),
            nn.Linear(queries_dim * 2, queries_dim),
        )

        self.self_attn_blocks = nn.ModuleList([])
        for _ in range(depth):
            self.self_attn_blocks.append(
                CrossAttentionBlock(
                    latent_dim,
                    heads=latent_heads,
                    dim_head=latent_dim_head,
                    act=act,
                    qk_norm=qk_norm,
                )
            )

        self.pos_output_block = CrossAttentionBlock(
            dim=queries_dim,
            heads=cross_heads,
            dim_head=cross_dim_head,
            act=act,
            context_dim=latent_dim,
            qk_norm=qk_norm,
            scale=scale,
        )

        self.pos_output_layer = nn.Sequential(
            nn.LayerNorm(queries_dim),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, 3),
        )

        self.atom_type_output_block = CrossAttentionBlock(
            dim=queries_dim,
            heads=cross_heads,
            dim_head=cross_dim_head,
            act=act,
            context_dim=latent_dim,
            qk_norm=qk_norm,
            scale=scale,
        )

        self.atom_type_output_layer = nn.Sequential(
            nn.LayerNorm(queries_dim),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, queries_dim),
            act(),
            nn.Linear(queries_dim, n_atom_types),
        )

    def forward(self, latent, queries):
        queries = self.query_mlp(queries)

        for block in self.self_attn_blocks:
            latent = block(latent)

        latent = nn.functional.layer_norm(latent, (latent.size(-1),))

        out_block_pos = self.pos_output_block(queries, context=latent)
        out_pos = self.pos_output_layer(out_block_pos)

        out_block_atom_type = self.atom_type_output_block(queries, context=latent)
        out_atom_type = self.atom_type_output_layer(out_block_atom_type)

        return out_pos, out_atom_type


class PerceiverDecoderV2(nn.Module):

    def __init__(
        self,
        dim_latent: int,
        dim_query: int,
        dim_head_cross: int = 64,
        dim_head_latent: int = 64,
        num_head_cross: int = 1,
        num_head_latent: int = 4,
        num_block_attn: int = 4,
        dropout_query: float = 0.1,
        qk_norm: bool = False,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        super().__init__()
        self.query_mlp = nn.Sequential(
            nn.Dropout(dropout_query),
            nn.LayerNorm(dim_query),
            nn.Linear(dim_query, dim_query * 4),
            act(),
            nn.Linear(dim_query * 4, dim_query * 4),
            nn.LayerNorm(dim_query * 4),
            act(),
            nn.Linear(dim_query * 4, dim_query),
        )

        self.self_attn_blocks = nn.ModuleList([])
        for _ in range(num_block_attn):
            self.self_attn_blocks.append(
                CrossAttentionBlock(
                    dim_latent,
                    heads=num_head_latent,
                    dim_head=dim_head_latent,
                    act=act,
                    qk_norm=qk_norm,
                )
            )

        self.block_output = CrossAttentionBlock(
            dim=dim_query,
            heads=num_head_cross,
            dim_head=dim_head_cross,
            act=act,
            context_dim=dim_latent,
            qk_norm=qk_norm,
        )

        self.layer_output = nn.Sequential(
            nn.LayerNorm(dim_query),
            nn.Linear(dim_query, dim_query),
            act(),
            nn.Linear(dim_query, dim_query),
            act(),
            nn.Linear(dim_query, 3),
        )

    def forward(self, latent, queries):
        queries = self.query_mlp(queries)

        for block in self.self_attn_blocks:
            latent = block(latent)

        out_block_pos = self.block_output(queries, context=latent)
        out_pos = self.layer_output(out_block_pos)
        return out_pos


class PerceiverDecoderO3(nn.Module):

    def __init__(
        self,
        dim_latent: int,
        dim_query: int,
        dim_head_cross: int = 64,
        dim_head_latent: int = 64,
        num_head_cross: int = 1,
        num_head_latent: int = 4,
        num_block_attn: int = 4,
        num_atom_types: int = 5,
        dropout_query: float = 0.1,
        qk_norm: bool = False,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        super().__init__()
        self.query_mlp = nn.Sequential(
            nn.Dropout(dropout_query),
            nn.LayerNorm(dim_query),
            nn.Linear(dim_query, dim_query * 4),
            act(),
            nn.Linear(dim_query * 4, dim_query * 4),
            nn.LayerNorm(dim_query * 4),
            act(),
            nn.Linear(dim_query * 4, dim_query),
        )

        self.self_attn_blocks = nn.ModuleList([])
        for _ in range(num_block_attn):
            self.self_attn_blocks.append(
                CrossAttentionBlock(
                    dim_latent,
                    heads=num_head_latent,
                    dim_head=dim_head_latent,
                    act=act,
                    qk_norm=qk_norm,
                )
            )

        self.block_output_pos = CrossAttentionBlock(
            dim=dim_query,
            heads=num_head_cross,
            dim_head=dim_head_cross,
            act=act,
            context_dim=dim_latent,
            qk_norm=qk_norm,
        )

        self.block_output_atom = CrossAttentionBlock(
            dim=dim_query,
            heads=num_head_cross,
            dim_head=dim_head_cross,
            act=act,
            context_dim=dim_latent,
            qk_norm=qk_norm,
        )

        self.block_output_velocity = CrossAttentionBlock(
            dim=dim_query,
            heads=num_head_cross,
            dim_head=dim_head_cross,
            act=act,
            context_dim=dim_latent,
            qk_norm=qk_norm,
        )

        self.layer_output_pos = nn.Sequential(
            nn.LayerNorm(dim_query),
            nn.Linear(dim_query, dim_query),
            act(),
            nn.Linear(dim_query, dim_query),
            act(),
            nn.Linear(dim_query, 3),
        )

        self.layer_output_atom = nn.Sequential(
            nn.LayerNorm(dim_query),
            nn.Linear(dim_query, dim_query),
            act(),
            nn.Linear(dim_query, dim_query),
            act(),
            nn.Linear(dim_query, num_atom_types),
        )

        self.layer_output_velocity = nn.Sequential(
            nn.LayerNorm(dim_query),
            nn.Linear(dim_query, dim_query),
            act(),
            nn.Linear(dim_query, dim_query),
            act(),
            nn.Linear(dim_query, 3),
        )

    def forward(self, latent, queries):
        queries = self.query_mlp(queries)

        for block in self.self_attn_blocks:
            latent = block(latent)

        out_block_pos = self.block_output_pos(queries, context=latent)
        out_pos = self.layer_output_pos(out_block_pos)

        out_block_atom = self.block_output_atom(queries, context=latent)
        out_atom = self.layer_output_atom(out_block_atom)

        out_block_velocity = self.block_output_velocity(queries, context=latent)
        out_velocity = self.layer_output_velocity(out_block_velocity)

        return out_pos, out_atom, out_velocity


class PerceiverDecoderUniversal(nn.Module):

    def __init__(
        self,
        outputs: Dict[str, int],
        dim_latent: int,
        dim_query: int,
        dim_head_cross: int = 64,
        dim_head_latent: int = 64,
        num_head_cross: int = 1,
        num_head_latent: int = 4,
        num_block_attn: int = 4,
        dropout_query: float = 0.1,
        qk_norm: bool = False,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        """A universal Perceiver decoder that can handle multiple output types simultaneously.

        This decoder processes latent representations and queries to generate multiple output types
        (e.g., positions, atom types, velocities) in parallel. Each output type has its own
        dedicated cross-attention block and output layer.

        Args:
            outputs (Dict[str, int]): Dictionary mapping output names to their dimensions.
                Example: {'pos': 3, 'atom': 5, 'velocity': 3}
            dim_latent (int): Dimension of the latent representations.
            dim_query (int): Dimension of the input queries.
            dim_head_cross (int, optional): Dimension of each cross-attention head. Defaults to 64.
            dim_head_latent (int, optional): Dimension of each latent self-attention head. Defaults to 64.
            num_head_cross (int, optional): Number of cross-attention heads. Defaults to 1.
            num_head_latent (int, optional): Number of latent self-attention heads. Defaults to 4.
            num_block_attn (int, optional): Number of self-attention blocks. Defaults to 4.
            dropout_query (float, optional): Dropout rate for query processing. Defaults to 0.1.
            qk_norm (bool, optional): Whether to normalize queries and keys in attention. Defaults to False.
            act (nn.Module, optional): Activation function. Defaults to GELU with tanh approximation.

        Forward Args:
            latent (Tensor): Latent representations from the encoder.
            queries (Tensor): Input queries for generating outputs.

        Returns:
            Dict[str, Tensor]: Dictionary containing output tensors for each specified output type.
                Keys match those provided in the outputs argument during initialization.
        """

        super().__init__()
        self.query_mlp = nn.Sequential(
            nn.Dropout(dropout_query),
            nn.LayerNorm(dim_query),
            nn.Linear(dim_query, dim_query * 4),
            act(),
            nn.Linear(dim_query * 4, dim_query * 4),
            nn.LayerNorm(dim_query * 4),
            act(),
            nn.Linear(dim_query * 4, dim_query),
        )

        self.self_attn_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    dim_latent,
                    heads=num_head_latent,
                    dim_head=dim_head_latent,
                    act=act,
                    qk_norm=qk_norm,
                )
                for _ in range(num_block_attn)
            ]
        )

        self.output_blocks = nn.ModuleDict()
        self.output_layers = nn.ModuleDict()
        for name, out_dim in outputs.items():
            self.output_blocks[name] = CrossAttentionBlock(
                dim=dim_query,
                heads=num_head_cross,
                dim_head=dim_head_cross,
                act=act,
                context_dim=dim_latent,
                qk_norm=qk_norm,
            )

            self.output_layers[name] = nn.Sequential(
                nn.LayerNorm(dim_query),
                nn.Linear(dim_query, dim_query),
                act(),
                nn.Linear(dim_query, dim_query),
                act(),
                nn.Linear(dim_query, out_dim),
            )

    def forward(self, latent, queries):
        queries = self.query_mlp(queries)
        for block in self.self_attn_blocks:
            latent = block(latent)

        outputs = {}
        for name in self.output_blocks.keys():
            out_block = self.output_blocks[name](queries, context=latent)
            outputs[name] = self.output_layers[name](out_block)
        return outputs


class PerceiverDecoderUniversalV2(nn.Module):

    def __init__(
        self,
        outputs: Dict[str, int],
        dim_latent: int,
        dim_query: int,
        dim_head_cross: int = 64,
        dim_head_latent: int = 64,
        num_head_cross: int = 1,
        num_head_latent: int = 4,
        num_block_cross: int = 2,
        num_block_attn: int = 4,
        dropout_query: float = 0.1,
        qk_norm: bool = False,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        """A universal Perceiver decoder that can handle multiple output types simultaneously.

        This decoder processes latent representations and queries to generate multiple output types
        (e.g., positions, atom types, velocities) in parallel. Each output type has its own
        dedicated cross-attention block and output layer.

        Args:
            outputs (Dict[str, int]): Dictionary mapping output names to their dimensions.
                Example: {'pos': 3, 'atom': 5, 'velocity': 3}
            dim_latent (int): Dimension of the latent representations.
            dim_query (int): Dimension of the input queries.
            dim_head_cross (int, optional): Dimension of each cross-attention head. Defaults to 64.
            dim_head_latent (int, optional): Dimension of each latent self-attention head. Defaults to 64.
            num_head_cross (int, optional): Number of cross-attention heads. Defaults to 1.
            num_head_latent (int, optional): Number of latent self-attention heads. Defaults to 4.
            num_block_attn (int, optional): Number of self-attention blocks. Defaults to 4.
            dropout_query (float, optional): Dropout rate for query processing. Defaults to 0.1.
            qk_norm (bool, optional): Whether to normalize queries and keys in attention. Defaults to False.
            act (nn.Module, optional): Activation function. Defaults to GELU with tanh approximation.

        Forward Args:
            latent (Tensor): Latent representations from the encoder.
            queries (Tensor): Input queries for generating outputs.

        Returns:
            Dict[str, Tensor]: Dictionary containing output tensors for each specified output type.
                Keys match those provided in the outputs argument during initialization.
        """

        super().__init__()
        self.query_mlp = nn.Sequential(
            nn.Dropout(dropout_query),
            nn.Linear(dim_query, dim_query),
        )
        self.self_attn_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim_latent,
                    heads=num_head_latent,
                    dim_head=dim_head_latent,
                    act=act,
                    qk_norm=qk_norm,
                )
                for _ in range(num_block_attn)
            ]
        )
        self.cross_attn_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    dim=dim_latent,
                    heads=num_head_cross,
                    dim_head=dim_head_cross,
                    act=act,
                    context_dim=dim_query,
                    qk_norm=qk_norm,
                )
                for _ in range(num_block_cross)
            ]
        )

        self.output_blocks = nn.ModuleDict()
        self.output_layers = nn.ModuleDict()
        for name, out_dim in outputs.items():
            self.output_blocks[name] = CrossAttentionBlock(
                dim=dim_query,
                heads=num_head_cross,
                dim_head=dim_head_cross,
                act=act,
                context_dim=dim_latent,
                qk_norm=qk_norm,
            )

            self.output_layers[name] = nn.Sequential(
                nn.LayerNorm(dim_query),
                nn.Linear(dim_query, dim_query),
                act(),
                nn.Linear(dim_query, dim_query),
                act(),
                nn.Linear(dim_query, out_dim),
            )

    def forward(self, latent, queries):
        queries = self.query_mlp(queries)
        for block in self.self_attn_blocks:
            latent = block(latent)

        for block in self.cross_attn_blocks:
            latent = block(latent, context=queries)

        outputs = {}
        for name in self.output_blocks.keys():
            out_block = self.output_blocks[name](queries, context=latent)
            outputs[name] = self.output_layers[name](out_block)
        return outputs


class PerceiverDecoderUniversalV3(nn.Module):

    def __init__(
        self,
        outputs: Dict[str, int],
        dim_latent: int,
        dim_query: int,
        dim_head_cross: int = 64,
        dim_head_latent: int = 64,
        num_head_cross: int = 1,
        num_head_latent: int = 4,
        num_block_cross: int = 2,
        num_block_attn: int = 4,
        dropout_query: float = 0.1,
        dropout_latent: float = 0.0,
        qk_norm: bool = False,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        super().__init__()
        self.query_mlp = nn.Sequential(
            nn.Dropout(dropout_query),
            nn.Linear(dim_query, dim_query),
        )
        self.dropout_latent = nn.Dropout(dropout_latent)
        self.self_attn_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim_latent,
                    heads=num_head_latent,
                    dim_head=dim_head_latent,
                    act=act,
                    qk_norm=qk_norm,
                )
                for _ in range(num_block_attn)
            ]
        )
        self.cross_attn_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    dim=dim_latent,
                    heads=num_head_cross,
                    dim_head=dim_head_cross,
                    act=act,
                    context_dim=dim_query,
                    qk_norm=qk_norm,
                )
                for _ in range(num_block_cross)
            ]
        )

        self.output_block = CrossAttentionBlock(
            dim=dim_query,
            heads=num_head_cross,
            dim_head=dim_head_cross,
            act=act,
            context_dim=dim_latent,
            qk_norm=qk_norm,
        )

        self.output_layers = nn.ModuleDict()
        for name, out_dim in outputs.items():
            self.output_layers[name] = nn.Sequential(
                nn.Linear(dim_query, dim_query),
                act(),
                nn.Linear(dim_query, out_dim),
            )

    def forward(self, latent, queries):
        queries = self.query_mlp(queries)
        latent = self.dropout_latent(latent)

        for block in self.self_attn_blocks:
            latent = block(latent)

        for block in self.cross_attn_blocks:
            latent = block(latent, context=queries)

        out_block = self.output_block(queries, context=latent)
        outputs = {}
        for name in self.output_layers.keys():
            outputs[name] = self.output_layers[name](out_block)
        return outputs


class PerceiverDecoderUniversalV4(nn.Module):

    def __init__(
        self,
        outputs: Dict[str, Tuple[int, Optional[float]]],
        dim_latent: int,
        dim_query: int,
        dim_head_cross: int = 64,
        dim_head_latent: int = 64,
        num_head_cross: int = 1,
        num_head_latent: int = 4,
        num_block_cross: int = 2,
        num_block_attn: int = 4,
        dropout_query: float = 0.1,
        qk_norm: bool = False,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        """A universal Perceiver decoder that can handle multiple output types simultaneously.

        This decoder processes latent representations and queries to generate multiple output types
        (e.g., positions, atom types, velocities) in parallel. Each output type has its own
        dedicated cross-attention block and output layer.

        Args:
            outputs (Dict[str, int]): Dictionary mapping output names to their dimensions.
                Example: {'pos': 3, 'atom': 5, 'velocity': 3}
            dim_latent (int): Dimension of the latent representations.
            dim_query (int): Dimension of the input queries.
            dim_head_cross (int, optional): Dimension of each cross-attention head. Defaults to 64.
            dim_head_latent (int, optional): Dimension of each latent self-attention head. Defaults to 64.
            num_head_cross (int, optional): Number of cross-attention heads. Defaults to 1.
            num_head_latent (int, optional): Number of latent self-attention heads. Defaults to 4.
            num_block_attn (int, optional): Number of self-attention blocks. Defaults to 4.
            dropout_query (float, optional): Dropout rate for query processing. Defaults to 0.1.
            qk_norm (bool, optional): Whether to normalize queries and keys in attention. Defaults to False.
            act (nn.Module, optional): Activation function. Defaults to GELU with tanh approximation.

        Forward Args:
            latent (Tensor): Latent representations from the encoder.
            queries (Tensor): Input queries for generating outputs.

        Returns:
            Dict[str, Tensor]: Dictionary containing output tensors for each specified output type.
                Keys match those provided in the outputs argument during initialization.
        """

        super().__init__()
        self.query_mlp = nn.Sequential(
            nn.Dropout(dropout_query),
            nn.Linear(dim_query, dim_query),
        )
        self.self_attn_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim_latent,
                    heads=num_head_latent,
                    dim_head=dim_head_latent,
                    act=act,
                    qk_norm=qk_norm,
                )
                for _ in range(num_block_attn)
            ]
        )
        self.cross_attn_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    dim=dim_latent,
                    heads=num_head_cross,
                    dim_head=dim_head_cross,
                    act=act,
                    context_dim=dim_query,
                    qk_norm=qk_norm,
                )
                for _ in range(num_block_cross)
            ]
        )

        self.output_block = CrossAttentionBlock(
            dim=dim_query,
            heads=num_head_cross,
            dim_head=dim_head_cross,
            act=act,
            context_dim=dim_latent,
            qk_norm=qk_norm,
        )

        self.output_layers = nn.ModuleDict()
        for name, (out_dim, bias) in outputs.items():
            self.output_layers[name] = nn.Sequential(
                nn.Linear(dim_query, dim_query),
                act(),
                nn.Linear(dim_query, out_dim),
            )
            if bias is not None:
                nn.init.zeros_(self.output_layers[name][-1].bias)

    def forward(self, latent, queries):
        queries = self.query_mlp(queries)
        for block in self.self_attn_blocks:
            latent = block(latent)

        for block in self.cross_attn_blocks:
            latent = block(latent, context=queries)

        out_block = self.output_block(queries, context=latent)

        outputs = {}
        for name in self.output_layers.keys():
            outputs[name] = self.output_layers[name](out_block)
        return outputs


class PerceiverDecoderUniversalV5(nn.Module):

    def __init__(
        self,
        outputs: Dict[str, int],
        dim_latent: int,
        dim_query: int,
        dim_head_cross: int = 64,
        dim_head_latent: int = 64,
        num_head_cross: int = 1,
        num_head_latent: int = 4,
        num_block_cross: int = 2,
        num_block_attn: int = 4,
        dropout_query: float = 0.1,
        dropout_latent: float = 0.0,
        qk_norm: bool = False,
        act: nn.Module = partial(nn.GELU, approximate="tanh"),
    ):
        super().__init__()
        self.query_mlp = nn.Sequential(
            nn.Dropout(dropout_query),
            nn.Linear(dim_query, dim_query),
        )
        self.dropout_latent = nn.Dropout(dropout_latent)
        self.self_attn_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(
                    dim_latent,
                    heads=num_head_latent,
                    dim_head=dim_head_latent,
                    act=act,
                    qk_norm=qk_norm,
                )
                for _ in range(num_block_attn)
            ]
        )
        self.cross_attn_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    dim=dim_latent,
                    heads=num_head_cross,
                    dim_head=dim_head_cross,
                    act=act,
                    context_dim=dim_query,
                    qk_norm=qk_norm,
                )
                for _ in range(num_block_cross)
            ]
        )

        self.output_block = CrossAttentionBlock(
            dim=dim_query,
            heads=num_head_cross,
            dim_head=dim_head_cross,
            act=act,
            context_dim=dim_latent,
            qk_norm=qk_norm,
        )

        self.output_layers = nn.ModuleDict()
        for name, out_dim in outputs.items():
            self.output_layers[name] = nn.Sequential(
                nn.LayerNorm(dim_query),
                nn.Linear(dim_query, dim_query),
                act(),
                nn.Linear(dim_query, dim_query),
                act(),
                nn.Linear(dim_query, out_dim),
            )

    def forward(self, latent, queries):
        queries = self.query_mlp(queries)
        latent = self.dropout_latent(latent)

        for block in self.self_attn_blocks:
            latent = block(latent)

        for block in self.cross_attn_blocks:
            latent = block(latent, context=queries)

        out_block = self.output_block(queries, context=latent)
        outputs = {}
        for name in self.output_layers.keys():
            outputs[name] = self.output_layers[name](out_block)
        return outputs
