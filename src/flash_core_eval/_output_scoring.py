"""Compiler-free host plans and dispatch for output-scoring artifact ops.

Candidate projection is CUDA-only. Exact LSE/NLL/argmax also have an explicit
CPU Torch mirror. Both preserve trimmed vocabulary, compute-dtype rounding,
bias then per-op tanh softcap, and output loss precision. Exact NLL reuses one
LSE per unique predictor state. Normalizers never cancel across states.
CUDA ops come from an explicit lazy provider. This module never compiles or
loads extension source.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "OutputScoringError",
    "UnsupportedBackendError",
    "CandidateBoundsError",
    "CandidateScores",
    "StateLse",
    "LmArgmax",
    "ExactScores",
    "build_candidate_pairs",
    "plan_candidate_scores",
    "candidate_scores",
    "plan_exact_token_nll",
    "exact_state_lse",
    "exact_lm_argmax",
    "exact_token_nll",
    "check_pair_bounds",
    "cuda_available",
]

#: Supported floating precisions for the head contract (mirrors C6).
_PRECISION = {torch.float64: 3, torch.float32: 2, torch.float16: 1, torch.bfloat16: 1}


class OutputScoringError(ValueError):
    """Inputs violate the S2a candidate-projection contract."""


class UnsupportedBackendError(OutputScoringError):
    """The candidate op was routed to a backend that is not available."""


class CandidateBoundsError(OutputScoringError):
    """A (state, target) pair is out of bounds (kernel-side error flag)."""


@dataclass(frozen=True)
class _HeadPlan:
    backend: str
    n_states: int  # U unique hidden rows
    hidden_dim: int  # d
    valid_vocab: int
    compute_dtype: torch.dtype
    output_dtype: torch.dtype
    softcap: Optional[float]
    has_bias: bool
    n_pairs: int = 0


@dataclass(frozen=True)
class CandidateScores:
    """Result of one batched rank-only candidate projection.

    ``logits`` is an ``(E,)`` tensor in ``output_dtype`` on the hidden device;
    ``logits[e]`` is the (optionally softcapped) candidate logit of pair
    ``(states[e], targets[e])``.
    """

    logits: torch.Tensor
    plan: _HeadPlan


def cuda_available() -> bool:
    """True when a real CUDA device is present on this host."""
    try:
        return bool(torch.cuda.is_available()) and torch.cuda.device_count() > 0
    except Exception:
        return False


def _is_floating(t: torch.Tensor) -> bool:
    return isinstance(t, torch.Tensor) and torch.is_floating_point(t) and not getattr(t, "is_quantized", False)


def _validate_softcap(softcap) -> Optional[float]:
    if softcap is None:
        return None
    if isinstance(softcap, bool) or not isinstance(softcap, (int, float)) or not math.isfinite(float(softcap)) or float(softcap) <= 0:
        raise OutputScoringError(f"softcap must be a positive finite number or None, got {softcap!r}")
    return float(softcap)


def _resolve_dtypes(hidden, weight, compute_dtype, output_dtype):
    if compute_dtype is None:
        compute_dtype = torch.promote_types(hidden.dtype, weight.dtype)
    if compute_dtype not in _PRECISION:
        raise OutputScoringError(f"compute_dtype={compute_dtype} is not a supported floating precision")
    if output_dtype is None:
        output_dtype = torch.float32
    if output_dtype not in _PRECISION:
        raise OutputScoringError(f"output_dtype={output_dtype} is not a supported floating precision")
    if _PRECISION[output_dtype] < _PRECISION[compute_dtype]:
        raise OutputScoringError(
            f"output_dtype {output_dtype} is lower precision than compute_dtype "
            f"{compute_dtype}; loss-downcast mixed precision is not supported"
        )
    return compute_dtype, output_dtype


def build_candidate_pairs(
    state_of_question: Sequence[int] | torch.Tensor,
    choice_counts: Sequence[int] | torch.Tensor,
    targets: Sequence[int] | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map per-question variable choice counts to flat (state, target) pairs.

    ``state_of_question`` is ``(Q,)`` — the unique hidden-row index of each
    question's shared predictor state; ``choice_counts`` is ``(Q,)`` — the
    (variable) number of candidate choices of each question; ``targets`` is
    the flat ``(sum(counts),)`` concatenation of the per-question candidate
    target ids in question order.  Returns ``(states, targets)`` of shape
    ``(E,)`` with ``states = repeat_interleave(state_of_question, counts)`` —
    the repeat counts are passed as a *tensor* to ``repeat_interleave``.
    """
    soq = torch.as_tensor(state_of_question, dtype=torch.long)
    counts = torch.as_tensor(choice_counts, dtype=torch.long)  # repeat counts as a tensor
    tgt = torch.as_tensor(targets, dtype=torch.long)
    if soq.dim() != 1 or counts.dim() != 1 or soq.shape[0] != counts.shape[0]:
        raise OutputScoringError(
            f"state_of_question and choice_counts must be 1D with equal length, got "
            f"{tuple(soq.shape)} and {tuple(counts.shape)}"
        )
    if tgt.dim() != 1:
        raise OutputScoringError(f"targets must be a 1D flat tensor, got {tuple(tgt.shape)}")
    if counts.numel() > 0 and bool((counts < 0).any()):
        raise OutputScoringError(f"choice_counts must be non-negative, got {counts.tolist()}")
    if int(counts.sum()) != tgt.numel():
        raise OutputScoringError(
            f"sum(choice_counts)={int(counts.sum())} must equal len(targets)={tgt.numel()}"
        )
    states = torch.repeat_interleave(soq, counts)  # repeats given as a tensor
    return states.reshape(-1), tgt.reshape(-1)


def check_pair_bounds(
    states: torch.Tensor,
    targets: torch.Tensor,
    n_states: int,
    valid_vocab: int,
) -> None:
    """Host-side bounds check of flat pairs (used on CPU tensors / in tests;
    the CUDA path enforces the same bounds in-kernel via one error flag).

    ``states`` must be in ``[0, n_states)`` and ``targets`` in
    ``[0, valid_vocab)`` — padded rows ``[valid_vocab, V_pad)`` are rejected.
    """
    s = torch.as_tensor(states, dtype=torch.long)
    t = torch.as_tensor(targets, dtype=torch.long)
    if s.dim() != 1 or t.dim() != 1 or s.numel() != t.numel():
        raise OutputScoringError(f"states/targets must be 1D with equal numel, got {tuple(s.shape)}/{tuple(t.shape)}")
    if s.numel() > 0:
        if int(s.min()) < 0 or int(s.max()) >= n_states:
            raise CandidateBoundsError(
                f"state indices must be in [0, {n_states}), got [{int(s.min())}, {int(s.max())}]"
            )
        if int(t.min()) < 0 or int(t.max()) >= valid_vocab:
            raise CandidateBoundsError(
                f"target ids must be in [0, {valid_vocab}) (trimmed valid vocab; padded rows "
                f"are never projected), got [{int(t.min())}, {int(t.max())}]"
            )


def _plan(hidden, weight, bias, valid_vocab, compute_dtype, output_dtype, softcap, pairs=None, *, candidate_only=False):
    """Validate shapes, devices and precision without reading tensor data."""
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or not _is_floating(hidden):
        raise OutputScoringError(f"hidden must be a 2D floating tensor (U, d), got {type(hidden).__name__}")
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2 or not _is_floating(weight):
        raise OutputScoringError(f"weight must be a 2D floating tensor (V_pad, d), got {type(weight).__name__}")
    if hidden.shape[1] != weight.shape[1]:
        raise OutputScoringError(f"hidden dim {hidden.shape[1]} != weight dim {weight.shape[1]}")
    u, d = int(hidden.shape[0]), int(hidden.shape[1])
    v_pad = int(weight.shape[0])
    if d < 1:
        raise OutputScoringError(f"head dim must be >= 1, got {d}")
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or bias.dim() != 1 or bias.shape[0] != v_pad or not _is_floating(bias):
            raise OutputScoringError(f"bias must be a 1D floating tensor of length {v_pad}")
    if valid_vocab is None:
        valid_vocab = v_pad
    if isinstance(valid_vocab, bool) or not isinstance(valid_vocab, int) or not 1 <= valid_vocab <= v_pad:
        raise OutputScoringError(f"valid_vocab must be an int in [1, {v_pad}] (padded weight rows), got {valid_vocab!r}")
    compute_dtype, output_dtype = _resolve_dtypes(hidden, weight, compute_dtype, output_dtype)
    sc = _validate_softcap(softcap)
    if weight.device != hidden.device or (bias is not None and bias.device != hidden.device):
        raise OutputScoringError("hidden, weight, bias, states and targets must be on the same device")
    n_pairs = 0
    if pairs is not None:
        states, _ = _validate_pair_tensors(*pairs, hidden.device)
        n_pairs = states.numel()
    if candidate_only:
        backend = "cuda" if hidden.device.type == "cuda" else "unsupported"
    else:
        backend = _resolve_exact_backend(hidden.device)
    return _HeadPlan(backend, u, d, valid_vocab, compute_dtype, output_dtype, sc, bias is not None, n_pairs)


def _validate_pair_tensors(states, targets, device):
    """Validate the flat (state, target) pair tensors (1D, equal numel,
    integer dtype, on ``device``).  Returns them as tensors."""
    s = torch.as_tensor(states)
    t = torch.as_tensor(targets)
    if s.dim() != 1 or t.dim() != 1 or s.numel() != t.numel():
        raise OutputScoringError(
            f"states/targets must be 1D with equal numel, got {tuple(s.shape)} and {tuple(t.shape)}"
        )
    if not (s.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
        raise OutputScoringError(f"states must be an integer tensor, got {s.dtype}")
    if not (t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
        raise OutputScoringError(f"targets must be an integer tensor, got {t.dtype}")
    if s.device != device or t.device != device:
        raise OutputScoringError("hidden, weight, bias, states and targets must be on the same device")
    return s, t


def plan_candidate_scores(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    states: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    valid_vocab: Optional[int] = None,
    compute_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = torch.float32,
    softcap: Optional[float] = None,
) -> _HeadPlan:
    """Validate the C4/C6 head contract and build the metadata-only plan.

    Performs shape/dtype/device validation without reading tensor *data*
    (bounds are enforced kernel-side on the CUDA path), so planning never
    causes a device sync.  ``backend`` is ``"cuda"`` iff ``hidden`` is a CUDA
    tensor; :func:`candidate_scores` rejects anything else.
    """
    return _plan(hidden, weight, bias, valid_vocab, compute_dtype, output_dtype, softcap,
                 (states, targets), candidate_only=True)


_DTYPE_NAMES = {
    torch.float32: "float32",
    torch.float64: "float64",
    torch.float16: "half",
    torch.bfloat16: "bfloat16",
}


def _dtype_name(dt: torch.dtype) -> str:
    """Portable dtype name for the C++ ABI ("float32", "float64", "half",
    "bfloat16") — avoids hardcoding at::ScalarType enum values."""
    return _DTYPE_NAMES[dt]


def candidate_scores(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    states: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    valid_vocab: Optional[int] = None,
    compute_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = torch.float32,
    softcap: Optional[float] = None,
    ops_provider=None,
    _prepared=False,
) -> CandidateScores:
    """Batched rank-only candidate projection — one CUDA launch (S2a).

    ``hidden`` is ``(U, d)`` unique predictor states on a CUDA device,
    ``weight`` is the possibly padded ``(V_pad, d)`` head matrix, and
    ``states``/``targets`` are the flat ``(E,)`` pairs (see
    :func:`build_candidate_pairs`).  Returns :class:`CandidateScores` with
    ``logits`` ``(E,)`` in ``output_dtype``.  Only candidate rows
    ``target < valid_vocab`` are read; no padded vocab row is projected and no
    full-vocab LSE is computed.  Bounds are enforced
    in-kernel; the single int32 error flag is checked once per call — there is
    no per-option host sync.
    """
    plan = plan_candidate_scores(
        hidden, weight, states, targets,
        bias=bias, valid_vocab=valid_vocab, compute_dtype=compute_dtype,
        output_dtype=output_dtype, softcap=softcap,
    )
    if plan.backend != "cuda":
        raise UnsupportedBackendError(
            f"the S2a candidate op requires CUDA tensors, got device {hidden.device}; "
            "move hidden/weight/bias/states/targets to a CUDA device first (the Torch "
            "reference for the same math is flash_core_eval.scoring.candidate_logits)"
        )
    out = _cuda_candidate_logits(hidden, weight, bias, states, targets, plan, ops_provider, _prepared)
    return CandidateScores(logits=out, plan=plan)


def _cuda_candidate_logits(hidden, weight, bias, states, targets, plan, ops_provider, prepared=False):
    ext = ops_provider() if ops_provider is not None else _missing_cuda_ops()
    out, err = ext.candidate_scores(
        hidden,
        weight,
        bias,
        torch.as_tensor(states, dtype=torch.long, device=hidden.device),
        torch.as_tensor(targets, dtype=torch.long, device=hidden.device),
        plan.valid_vocab,
        plan.softcap if plan.softcap is not None else 0.0,
        _dtype_name(plan.compute_dtype),
        _dtype_name(plan.output_dtype),
    )
    # Prepared inputs were checked on the host. Still surface any device
    # error at the evaluator's common finite-value check without a host sync.
    if prepared:
        out.masked_fill_(err.reshape(()) != 0, torch.nan)
    elif int(err.item()):
        raise CandidateBoundsError(
            f"out-of-bounds candidate pair: states must be in [0, {plan.n_states}) and targets "
            f"in [0, {plan.valid_vocab}) (trimmed valid vocab)"
        )
    return out


# ---------------------------------------------------------------------------
# S2b — exact conditional NLL / streamed normalization (TODO §10 S2b, C6)
# ---------------------------------------------------------------------------
#
# Backend routing: CUDA tensors dispatch the extension kernels (backend
# "cuda"); CPU tensors run the portable Torch mirror of the SAME streamed
# algorithm (backend "torch") so the exact math is CPU-verifiable — the
# backend is always recorded in the plan/result, never silently substituted.
# The dedicated CUDA path is what I2 will integrate; the mirror never loads
# the extension.

#: Vocabulary chunk size of the portable Torch mirror (the CUDA kernel streams
#: the whole trimmed vocab per warp; the chunk size must not change results).
_TORCH_VOCAB_CHUNK = 4096


@dataclass(frozen=True)
class StateLse:
    """Result of :func:`exact_state_lse`: ``lse`` is ``(S,)`` in
    ``output_dtype`` — one full trimmed-vocab LSE per unique state row."""

    lse: torch.Tensor
    plan: _HeadPlan


@dataclass(frozen=True)
class LmArgmax:
    """Result of :func:`exact_lm_argmax`: ``argmax`` is ``(S,)`` int64 token
    ids, first index wins exact ties."""

    argmax: torch.Tensor
    plan: _HeadPlan


@dataclass(frozen=True)
class ExactScores:
    """Result of one :func:`exact_token_nll` call.

    ``nll`` is ``(E,)`` in ``output_dtype``: exact conditional NLL
    ``lse[state] - logit[state, target]`` per actual target (arbitrary
    predictor positions; normalizers never canceled across differing
    states).  ``lse`` is ``(S,)`` — one entry per UNIQUE state, reused across
    all targets of that state.  ``logits`` is the reused candidate op's
    ``(E,)`` output-dtype logits.
    """

    nll: torch.Tensor
    lse: torch.Tensor
    logits: torch.Tensor
    plan: _HeadPlan


def _resolve_exact_backend(device: torch.device) -> str:
    """Backend for the exact ops: ``"cuda"`` for CUDA tensors (extension
    kernels), ``"torch"`` for CPU tensors (portable mirror of the same
    streamed algorithm).  Anything else is rejected."""
    if device.type == "cuda":
        return "cuda"
    if device.type == "cpu":
        return "torch"
    raise UnsupportedBackendError(
        f"the exact output-scoring ops support CUDA (kernel) or CPU (torch mirror) tensors, got {device}"
    )


def plan_exact_token_nll(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    states: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    valid_vocab: Optional[int] = None,
    compute_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = torch.float32,
    softcap: Optional[float] = None,
) -> _HeadPlan:
    """Validate exact scoring shapes, dtypes and devices without reading pair data."""
    return _plan(hidden, weight, bias, valid_vocab, compute_dtype, output_dtype, softcap, (states, targets))


# --- portable Torch mirror of the streamed CUDA kernels (CPU backend) ------
#
# Same algorithm and rounding as state_lse_kernel / state_argmax_kernel /
# candidate_dot_kernel: the trimmed vocabulary is streamed in chunks (no full
# (S, V) logits matrix); each logit is the accumulation-type dot (fp32 for
# fp32/fp16/bf16 compute, fp64 for fp64 — exact products), bias added in the
# accumulator, ONE rounding to the compute dtype, then the tanh softcap
# `(x/sc).tanh()*sc` with per-op rounding to the compute dtype, then cast to
# the output (loss) dtype; the online (max, sumexp) / (best, first-best-index)
# pairs accumulate in the output dtype.


def _acc_dtype(compute_dtype: torch.dtype) -> torch.dtype:
    """CUDA accumulation type for the compute dtype (at::acc_type<_, true>)."""
    return torch.float64 if compute_dtype == torch.float64 else torch.float32


def _softcap_per_op_torch(x, softcap, compute_dtype):
    """Native tanh softcap `(x/sc).tanh()*sc` with per-op rounding to the
    compute dtype (mirror of `softcap_step`)."""
    acc = _acc_dtype(compute_dtype)
    d = (x.to(acc) / softcap).to(compute_dtype)
    t = torch.tanh(d.to(acc)).to(compute_dtype)
    return (t.to(acc) * softcap).to(compute_dtype)


def _torch_project_chunk(hidden, w_chunk, b_chunk, softcap, compute_dtype, output_dtype):
    """One vocab chunk of logits for all hidden rows, mirroring the kernel's
    per-logit rounding: acc dot + bias in the accumulator, single rounding to
    the compute dtype, per-op softcap, cast to the output dtype."""
    acc = _acc_dtype(compute_dtype)
    logits = F.linear(
        hidden.to(compute_dtype).to(acc), w_chunk.to(compute_dtype).to(acc),
        b_chunk.to(compute_dtype).to(acc) if b_chunk is not None else None
    ).to(compute_dtype)
    if softcap is not None:
        logits = _softcap_per_op_torch(logits, softcap, compute_dtype)
    return logits.to(output_dtype)


def _torch_state_lse(hidden, weight, bias, valid_vocab, softcap, compute_dtype, output_dtype, chunk=_TORCH_VOCAB_CHUNK):
    """Chunked online LSE over the trimmed vocab, one per row of ``hidden`` —
    the CPU mirror of ``state_lse_kernel``.  Returns ``(S,)`` in
    ``output_dtype``."""
    s_n = int(hidden.shape[0])
    if s_n == 0:
        return torch.empty(0, dtype=output_dtype, device=hidden.device)
    w_all = weight[:valid_vocab]
    b_all = bias[:valid_vocab] if bias is not None else None
    with torch.no_grad():
        m = torch.full((s_n,), float("-inf"), dtype=output_dtype, device=hidden.device)
        l = torch.zeros((s_n,), dtype=output_dtype, device=hidden.device)
        for v0 in range(0, valid_vocab, chunk):
            v1 = min(v0 + chunk, valid_vocab)
            b_chunk = b_all[v0:v1] if b_all is not None else None
            x = _torch_project_chunk(hidden, w_all[v0:v1], b_chunk, softcap, compute_dtype, output_dtype)  # (S, c)
            m_new = torch.maximum(m, x.max(dim=1).values)
            l = l * torch.exp(m - m_new) + torch.exp(x - m_new.unsqueeze(1)).sum(dim=1)
            m = m_new
        lse = m + torch.log(l)
    return lse.to(output_dtype)


def _torch_state_argmax(hidden, weight, bias, valid_vocab, softcap, compute_dtype, output_dtype, chunk=_TORCH_VOCAB_CHUNK):
    """Chunked argmax over the trimmed vocab, one per row of ``hidden`` — the
    CPU mirror of ``state_argmax_kernel``; exact ties keep the first (lowest)
    index.  Returns ``(S,)`` int64."""
    s_n = int(hidden.shape[0])
    if s_n == 0:
        return torch.empty(0, dtype=torch.long, device=hidden.device)
    w_all = weight[:valid_vocab]
    b_all = bias[:valid_vocab] if bias is not None else None
    with torch.no_grad():
        best = torch.full((s_n,), float("-inf"), dtype=output_dtype, device=hidden.device)
        best_idx = torch.zeros((s_n,), dtype=torch.long, device=hidden.device)
        for v0 in range(0, valid_vocab, chunk):
            v1 = min(v0 + chunk, valid_vocab)
            b_chunk = b_all[v0:v1] if b_all is not None else None
            x = _torch_project_chunk(hidden, w_all[v0:v1], b_chunk, softcap, compute_dtype, output_dtype)  # (S, c)
            c_max, c_idx = x.max(dim=1)  # first index wins within each chunk
            take = (c_max > best) | ((c_max == best) & (v0 + c_idx < best_idx))
            best = torch.where(take, c_max, best)
            best_idx = torch.where(take, v0 + c_idx, best_idx)
    return best_idx


def _torch_candidate_logits(hidden, weight, bias, states, targets, softcap, compute_dtype, output_dtype):
    """CPU mirror of the S2a candidate kernel: per-pair accumulation-type dot
    (only candidate rows ``target < valid_vocab`` are gathered — padded rows
    are never read), bias in the accumulator, single rounding to the compute
    dtype, per-op softcap, cast to the output dtype.  Returns ``(E,)`` in
    ``output_dtype``."""
    e = int(states.numel())
    if e == 0:
        return torch.empty(0, dtype=output_dtype, device=hidden.device)
    acc = _acc_dtype(compute_dtype)
    with torch.no_grad():
        h = hidden[states].to(compute_dtype).to(acc)  # (E, d)
        w = weight[targets].to(compute_dtype).to(acc)  # (E, d) candidate rows only
        logits = (h * w).sum(dim=-1)  # acc-type dot: exact products, acc accumulation
        if bias is not None:
            logits = logits + bias[targets].to(compute_dtype).to(acc)  # bias in the accumulator
        logits = logits.to(compute_dtype)  # single rounding to the compute dtype
        if softcap is not None:
            logits = _softcap_per_op_torch(logits, softcap, compute_dtype)
        return logits.to(output_dtype)


def exact_state_lse(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    valid_vocab: Optional[int] = None,
    compute_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = torch.float32,
    softcap: Optional[float] = None,
    ops_provider=None,
) -> StateLse:
    """ONE full trimmed-vocab LSE per row of ``hidden`` (S2b, C6).

    ``hidden`` is ``(S, d)`` — the caller passes the *unique* predictor states
    (see :func:`plan_exact_token_nll` / ``torch.unique``).  On CUDA this is a
    single ``state_lse`` kernel launch (one block per state row, streamed
    online LSE over the trimmed vocab, no full logits materialized); on CPU
    the portable Torch mirror of the same algorithm runs (backend ``"torch"``).
    Returns :class:`StateLse` with ``lse`` ``(S,)`` in ``output_dtype``.
    """
    plan = _plan(
        hidden, weight,
        bias=bias, valid_vocab=valid_vocab, compute_dtype=compute_dtype,
        output_dtype=output_dtype, softcap=softcap,
    )
    if plan.backend == "cuda":
        ext = ops_provider() if ops_provider is not None else _missing_cuda_ops()
        lse = ext.state_lse(
            hidden, weight, bias, plan.valid_vocab,
            plan.softcap if plan.softcap is not None else 0.0,
            _dtype_name(plan.compute_dtype), _dtype_name(plan.output_dtype),
        )
    else:
        lse = _torch_state_lse(
            hidden, weight, bias, plan.valid_vocab, plan.softcap,
            plan.compute_dtype, plan.output_dtype,
        )
    return StateLse(lse=lse, plan=plan)


def exact_lm_argmax(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    valid_vocab: Optional[int] = None,
    compute_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = torch.float32,
    softcap: Optional[float] = None,
    ops_provider=None,
) -> LmArgmax:
    """LM vocabulary argmax per row of ``hidden`` (S2b, C6) — a validated
    equivalent of the native full-projection argmax: streamed over the trimmed
    vocab with native logit semantics (compute-dtype rounding, softcap,
    output-dtype cast), exact ties keep the first (lowest) index.  Consumes the
    selected hidden states only — no repeated transformer pass, no full logits
    matrix.  Returns :class:`LmArgmax` with ``argmax`` ``(S,)`` int64.
    """
    plan = _plan(
        hidden, weight,
        bias=bias, valid_vocab=valid_vocab, compute_dtype=compute_dtype,
        output_dtype=output_dtype, softcap=softcap,
    )
    if plan.backend == "cuda":
        ext = ops_provider() if ops_provider is not None else _missing_cuda_ops()
        argmax = ext.state_argmax(
            hidden, weight, bias, plan.valid_vocab,
            plan.softcap if plan.softcap is not None else 0.0,
            _dtype_name(plan.compute_dtype), _dtype_name(plan.output_dtype),
        )
    else:
        argmax = _torch_state_argmax(
            hidden, weight, bias, plan.valid_vocab, plan.softcap,
            plan.compute_dtype, plan.output_dtype,
        )
    return LmArgmax(argmax=argmax, plan=plan)


def exact_token_nll(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    states: torch.Tensor,
    targets: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    valid_vocab: Optional[int] = None,
    compute_dtype: Optional[torch.dtype] = None,
    output_dtype: Optional[torch.dtype] = torch.float32,
    softcap: Optional[float] = None,
    ops_provider=None,
) -> ExactScores:
    """Exact conditional NLL per actual target at arbitrary predictor
    positions (S2b, C6) — one full trimmed-vocab LSE per UNIQUE state, reused
    across all candidate targets of that state.

    ``hidden`` is ``(U, d)`` unique predictor states; ``states``/``targets``
    are the flat ``(E,)`` ``(state, target)`` pairs (arbitrary positions, e.g.
    from the layout score map or :func:`build_candidate_pairs`).  The op
    REUSES :func:`exact_state_lse` over ``unique(states)`` and the existing
    S2a candidate op for the per-pair target logits, then computes
    ``nll[e] = lse[state[e]] - logit[state[e], target[e]]`` in the output
    (loss) dtype.  Normalizers are never canceled across differing states.
    Returns :class:`ExactScores`.
    """
    plan = plan_exact_token_nll(
        hidden, weight, states, targets,
        bias=bias, valid_vocab=valid_vocab, compute_dtype=compute_dtype,
        output_dtype=output_dtype, softcap=softcap,
    )
    s = torch.as_tensor(states, dtype=torch.long, device=hidden.device)
    t = torch.as_tensor(targets, dtype=torch.long, device=hidden.device)
    # Reused candidate op for the per-pair target logits (on CUDA this also
    # enforces the pair bounds via the single in-kernel error flag).
    if plan.backend == "cuda":
        logits = _cuda_candidate_logits(hidden, weight, bias, s, t, plan, ops_provider)
    else:
        check_pair_bounds(s, t, plan.n_states, plan.valid_vocab)
        logits = _torch_candidate_logits(
            hidden, weight, bias, s, t, plan.softcap, plan.compute_dtype, plan.output_dtype
        )
    uniq, inv = torch.unique(s, return_inverse=True)
    # One LSE per unique state (reused across all targets of the state) ...
    lse = exact_state_lse(
        hidden[uniq], weight,
        bias=bias, valid_vocab=plan.valid_vocab, compute_dtype=plan.compute_dtype,
        output_dtype=plan.output_dtype, softcap=plan.softcap, ops_provider=ops_provider,
    ).lse
    nll = (lse[inv] - logits.to(plan.output_dtype)).to(plan.output_dtype)
    return ExactScores(nll=nll, lse=lse, logits=logits, plan=plan)


def _missing_cuda_ops():
    raise UnsupportedBackendError("CUDA scoring requires explicitly loaded artifact ops")
