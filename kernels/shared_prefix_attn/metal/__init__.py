"""Native Metal backend for the shared-prefix attention op (contract C5, K4a).

Genuine Metal shader implementation in ``shared_prefix_attn.metal`` with a dev
host binding in ``metal_attn.py`` (``torch.mps.compile_shader`` /
``torch.mps.load_metallib``) and the kernel-builder AOT torch-extension host
source in ``metal_attn.mm`` (built by K5; not compiled in this source PR).
"""

from .metal_attn import (
    metal_available,
    shared_prefix_attn,
)

__all__ = [
    "shared_prefix_attn",
    "metal_available",
]
