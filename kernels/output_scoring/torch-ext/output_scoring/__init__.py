"""``output-scoring`` — HF Kernels torch-ext package (compiled CUDA backend).

Shipped inside the kernel-builder artifact; the compiled ops are reached through
the generated ``_ops`` module (kernel-builder adds a unique material to the
extension namespace — see "Using kernel functions from Python" in
https://huggingface.co/docs/kernels/builder/writing-kernels).

Public entry points match the CUDA host binding ``cuda/output_scoring.py``:
:func:`candidate_scores` (S2a rank-only candidate projection), :func:`state_lse`
and :func:`state_argmax` (S2b exact streamed normalization / native LM argmax).
The Python contract layer in ``flash_core_eval._output_scoring`` dispatches CUDA tensors
to these ops.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ._ops import ops

__all__ = ["candidate_scores", "state_lse", "state_argmax"]


def candidate_scores(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    states: torch.Tensor,
    targets: torch.Tensor,
    valid_vocab: int,
    softcap: float,
    compute_dtype: str,
    output_dtype: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """S2a: one kernel launch over all (state, target) pairs.

    Returns ``(logits (E,) in output_dtype, err (1,) int32)``; ``err[0] != 0``
    signals an out-of-bounds pair. No full-vocab projection, no LSE.
    """
    return ops.candidate_scores(
        hidden, weight, bias, states, targets, valid_vocab, softcap, compute_dtype, output_dtype
    )


def state_lse(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    valid_vocab: int,
    softcap: float,
    compute_dtype: str,
    output_dtype: str,
) -> torch.Tensor:
    """S2b: ONE streamed full trimmed-vocab online LSE per row of ``hidden``.

    Returns ``lse (S,)`` in output dtype; no full logits matrix is materialized.
    """
    return ops.state_lse(hidden, weight, bias, valid_vocab, softcap, compute_dtype, output_dtype)


def state_argmax(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    valid_vocab: int,
    softcap: float,
    compute_dtype: str,
    output_dtype: str,
) -> torch.Tensor:
    """S2b: streamed native LM argmax per row of ``hidden`` (first index wins ties).

    Returns ``argmax (S,)`` int64; no repeated transformer pass.
    """
    return ops.state_argmax(hidden, weight, bias, valid_vocab, softcap, compute_dtype, output_dtype)
