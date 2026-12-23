"""``shared-prefix-attn`` — HF Kernels torch-ext package (compiled Metal backend).

This package is shipped inside the kernel-builder artifact; the compiled op is
reached through the generated ``_ops`` module (kernel-builder adds a unique
material to the extension namespace so several kernel versions can be loaded in
one process — see "Using kernel functions from Python" in
https://huggingface.co/docs/kernels/builder/writing-kernels).

Public entry point: :func:`shared_prefix_attn`, the C5 shared-prefix attention
op (same signature/semantics as the dev binding ``metal/metal_attn.py`` and the
L1 Torch oracle ``flash_core_eval.attention.shared_prefix_attn``).

The FA4 (CuTe DSL, torch-noarch) arm of the same logical op — entry points
``shared_prefix_attn_fa4`` / ``shared_prefix_attn_fa4_sparse`` /
``build_metadata`` / ``get_sparse_metadata`` from the ``fa4/`` glue — ships from
the SEPARATE ``[torch-noarch]`` project (edition 6 forbids mixing ``[torch]``
and ``[torch-noarch]`` in one build.toml; see ../README.md "Project
arrangement").  Do not duplicate it here.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from ._ops import ops

__all__ = ["shared_prefix_attn"]

_MAX_HEAD_DIM = 256  # matches MAX_HEAD_DIM in metal/shared_prefix_attn.metal


def shared_prefix_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    segments: torch.Tensor,
    positions: torch.Tensor,
    scale: Optional[float] = None,
    softcap: Optional[float] = None,
    window: Optional[int] = None,
) -> torch.Tensor:
    """Native Metal shared-prefix attention (contract C5).

    ``q`` is ``(T, Hq, D)``, ``k``/``v`` are ``(T, Hkv, D)`` on the single
    contiguous unique T axis (MPS device, fp32/fp16/bf16, GQA via
    ``Hq % Hkv == 0``); visibility = shared prefix ``[0, prefix_len)`` + own
    segment with logical causal/window on ``positions``.  Returns
    ``(T, Hq, D)`` in query order.  ``scale=None`` defaults to ``1/sqrt(D)``.
    """
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
        if t.dim() != 3:
            raise ValueError(
                f"{name} must be 3D (T, H, D) on the single contiguous T axis, "
                f"got shape {tuple(t.shape)}"
            )
    T, Hq, D = q.shape
    if k.shape[0] != T or v.shape[0] != T:
        raise ValueError("q/k/v must share the same T")
    if k.shape[2] != D or v.shape[2] != D:
        raise ValueError("head dim mismatch q/k/v")
    if v.shape[1] != k.shape[1]:
        raise ValueError("k and v must have the same head count")
    if Hq % k.shape[1] != 0:
        raise ValueError("GQA head mapping requires Hq % Hkv == 0")
    if D < 1 or D > _MAX_HEAD_DIM:
        raise ValueError(f"head dim D={D} outside Metal kernel support [1, {_MAX_HEAD_DIM}]")
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    return ops.shared_prefix_attn(q, k, v, segments, positions, scale, softcap, window)
