"""Shared-prefix attention on contiguous unique Q/K/V with FlashAttention CuTe."""

from . import _validation  # CuTe looks this up on the package after attention.py preloads it.
from .branch_mask import build_metadata, shared_prefix_attn_fa4
from .sparse_attn import (
    bind_shared_prefix_attn,
    shared_prefix_attn_fa4_sparse,
    shared_prefix_attn_func,
    shared_prefix_attn_varlen_func,
)
from .sparse_tiles import get_sparse_metadata

shared_prefix_attention = shared_prefix_attn_fa4_sparse

__all__ = [
    "shared_prefix_attention",
    "shared_prefix_attn_func",
    "shared_prefix_attn_varlen_func",
    "bind_shared_prefix_attn",
    "shared_prefix_attn_fa4",
    "shared_prefix_attn_fa4_sparse",
    "build_metadata",
    "get_sparse_metadata",
]
