"""Native selected-head scoring and explicit Torch/CUDA backend dispatch.

NativeHead specifies valid vocabulary, bias, compute/output dtype and softcap.
Projection casts hidden/weight/bias to compute dtype, applies linear projection
and tanh softcap in compute dtype, then casts to loss/output dtype. Padded
vocabulary rows are excluded. Unsupported head semantics fail explicitly.

Exact scores use normalized conditional NLL with one LSE per unique predictor
state. Multi-token option scores are means over actual scored tokens. Rank-only
candidate projection is legal only for complete single-token choices sharing
one predictor state. Evaluator ties use the lowest option ID.

Backends consume selected hidden states without another trunk forward. Unknown or
incompatible backends fail explicitly. Built CUDA artifacts use the existing
loader, without runtime compilation. See NativeHead and public scoring functions.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Callable, Optional, Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .layout import PackedBatch, _PromptBatch

__all__ = [
    "NativeHead",
    "ScoringError",
    "UnsupportedHeadError",
    "UnsupportedBackendError",
    "TorchScoringBackend",
    "CudaScoringBackend",
    "SCORING_BACKENDS",
    "candidate_logits",
    "exact_lse",
    "token_nll",
    "lm_argmax",
    "lm_match",
    "get_scoring_backend",
]

# Relative precision ranking used to reject loss-downcast mixed precision.
_PRECISION = {torch.float64: 3, torch.float32: 2, torch.float16: 1, torch.bfloat16: 1}


class ScoringError(ValueError):
    """Scoring inputs violate the C6 contract."""


class UnsupportedHeadError(ScoringError):
    """The native head uses a configuration this baseline does not support."""


class UnsupportedBackendError(RuntimeError):
    """A requested scoring backend cannot be loaded or is unsupported."""


@dataclass(frozen=True)
class NativeHead:
    """Head contract from the native model adapter (C4).

    ``weight`` is the (possibly padded) ``(V_pad, d)`` head matrix; only rows
    ``[0, valid_vocab)`` are valid vocabulary and are ever read — the tail is
    trimmed padding.  ``bias`` is optional with shape ``(V_pad,)``.  The
    projection runs in ``compute_dtype`` (e.g. ``torch.bfloat16``) and returns
    logits in ``output_dtype`` (the loss precision, e.g. ``torch.float32``).
    ``softcap`` is the native tanh softcap applied in compute dtype before the
    output cast.  ``nonlinearity`` must be ``"identity"``: only a linear head
    plus optional softcap is supported.
    """

    weight: torch.Tensor
    bias: Optional[torch.Tensor]
    valid_vocab: int
    compute_dtype: torch.dtype = torch.float32
    output_dtype: torch.dtype = torch.float32
    softcap: Optional[float] = None
    nonlinearity: str = "identity"
    native_projection: Callable | None = None
    vocab_range: tuple[int, int] | None = None
    reduce: Callable | None = None

    def validate(self) -> "NativeHead":
        w = self.weight
        if not isinstance(w, torch.Tensor) or w.dim() != 2:
            raise UnsupportedHeadError(
                f"head weight must be a 2D tensor, got {type(w).__name__} "
                f"with dim {getattr(w, 'dim', lambda: None)() if isinstance(w, torch.Tensor) else 'n/a'}"
            )
        if getattr(w, "is_quantized", False) or not torch.is_floating_point(w):
            raise UnsupportedHeadError(
                f"quantized or non-floating head weight (dtype {w.dtype}) is not supported; "
                "dequantize natively in the adapter first"
            )
        if self.bias is not None:
            b = self.bias
            if not isinstance(b, torch.Tensor) or b.dim() != 1 or b.shape[0] != w.shape[0]:
                raise UnsupportedHeadError(
                    f"head bias must be a 1D tensor of length {w.shape[0]}, got {tuple(b.shape) if isinstance(b, torch.Tensor) else type(b).__name__}"
                )
            if getattr(b, "is_quantized", False) or not torch.is_floating_point(b):
                raise UnsupportedHeadError(f"quantized or non-floating head bias (dtype {b.dtype}) is not supported")
        v = int(self.valid_vocab)
        if self.vocab_range is not None:
            if (not isinstance(self.vocab_range, tuple) or len(self.vocab_range) != 2 or
                    any(type(i) is not int for i in self.vocab_range) or self.reduce is None):
                raise UnsupportedHeadError("expected integer vocabulary ownership and a TP reduction")
            start, stop = self.vocab_range
            if not (0 <= start < stop <= v and stop - start <= w.shape[0]):
                raise UnsupportedHeadError("invalid vocabulary ownership")
        elif not 1 <= v <= w.shape[0]:
            raise UnsupportedHeadError(
                f"valid_vocab must be in [1, {w.shape[0]}] (padded weight rows), got {self.valid_vocab}"
            )
        for name, dt in (("compute_dtype", self.compute_dtype), ("output_dtype", self.output_dtype)):
            if dt not in _PRECISION:
                raise UnsupportedHeadError(
                    f"{name}={dt} is not a supported floating precision; mixed/unsupported precision rejected"
                )
        if _PRECISION[self.output_dtype] < _PRECISION[self.compute_dtype]:
            raise UnsupportedHeadError(
                f"output_dtype {self.output_dtype} is lower precision than compute_dtype "
                f"{self.compute_dtype}; loss-downcast mixed precision is not supported"
            )
        if self.nonlinearity != "identity":
            raise UnsupportedHeadError(
                f"nonlinearity {self.nonlinearity!r} is not supported; only a linear head "
                "with optional tanh softcap is implemented"
            )
        if self.softcap is not None and not (isinstance(self.softcap, (int, float)) and float(self.softcap) > 0 and torch.isfinite(torch.tensor(float(self.softcap)))):
            raise UnsupportedHeadError(f"softcap must be a positive finite number or None, got {self.softcap!r}")
        return self

    @property
    def vocab_size(self) -> int:
        """Actual valid (trimmed) vocabulary size."""
        return int(self.valid_vocab)

    @property
    def head_dim(self) -> int:
        return int(self.weight.shape[1])

    def _selected_rows(self, rows: Optional[Sequence[int] | torch.Tensor]) -> Optional[torch.Tensor]:
        if rows is None:
            return None
        r = torch.as_tensor(rows, dtype=torch.long, device=self.weight.device)
        if r.dim() != 1:
            raise ScoringError(f"rows must be a 1D candidate row index tensor, got shape {tuple(r.shape)}")
        if r.numel() > 0 and (int(r.min()) < 0 or int(r.max()) >= self.valid_vocab):
            raise ScoringError(
                f"candidate rows must be in [0, {self.valid_vocab}) (trimmed valid vocab), "
                f"got [{int(r.min())}, {int(r.max())}]"
            )
        return r

    def project(self, hidden: torch.Tensor, rows: Optional[Sequence[int] | torch.Tensor] = None) -> torch.Tensor:
        """Native selected-head projection.

        ``hidden`` is ``(N, d)`` (selected predictor states only).  With
        ``rows=None`` returns ``(N, valid_vocab)`` logits over the full trimmed
        vocabulary; with ``rows`` returns ``(N, len(rows))`` candidate-row
        logits.  Compute happens in ``compute_dtype`` (linear + bias + softcap)
        and the result is cast to ``output_dtype`` (loss precision).
        """
        self.validate()
        if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or not torch.is_floating_point(hidden):
            raise ScoringError(f"hidden must be a 2D floating tensor (N, d), got {type(hidden).__name__}")
        if hidden.shape[1] != self.head_dim:
            raise ScoringError(f"hidden dim {hidden.shape[1]} != head dim {self.head_dim}")
        if self.native_projection is not None:
            if rows is not None:
                raise UnsupportedHeadError("candidate projection requires an unmodified linear head")
            logits = self.native_projection(hidden)
            if logits.ndim != 2 or logits.shape[0] != hidden.shape[0] or logits.shape[1] < self.valid_vocab:
                raise UnsupportedHeadError("native projection returned incompatible logits")
            return logits[:, :self.valid_vocab].to(self.output_dtype)
        if rows is not None and self.vocab_range is not None:
            raise UnsupportedHeadError("use the TP candidate scorer for sharded rows")
        return self._linear(hidden, self._selected_rows(rows))

    def _linear(self, hidden, r):
        local_vocab = self.valid_vocab if self.vocab_range is None else self.vocab_range[1] - self.vocab_range[0]
        w = self.weight[:local_vocab] if r is None else self.weight[r]
        b = None
        if self.bias is not None:
            b = self.bias[:local_vocab] if r is None else self.bias[r]
        h = hidden.to(self.compute_dtype)
        logits = F.linear(h, w.to(self.compute_dtype), b.to(self.compute_dtype) if b is not None else None)
        if self.softcap is not None:
            sc = float(self.softcap)
            logits = (logits / sc).tanh() * sc
        return logits.to(self.output_dtype)


def _as_pairs(pairs: torch.Tensor, n_states: int, head: NativeHead, name: str = "pairs") -> torch.Tensor:
    p = torch.as_tensor(pairs)
    if p.dim() != 2 or p.shape[1] != 2:
        raise ScoringError(f"{name} must have shape (E, 2) (state, target), got {tuple(p.shape)}")
    p = p.to(torch.long)
    if p.numel() > 0:
        if int(p[:, 0].min()) < 0 or int(p[:, 0].max()) >= n_states:
            raise ScoringError(f"state indices in {name} must be in [0, {n_states}), got [{int(p[:, 0].min())}, {int(p[:, 0].max())}]")
        if int(p[:, 1].min()) < 0 or int(p[:, 1].max()) >= head.vocab_size:
            raise ScoringError(
                f"target ids in {name} must be in [0, {head.vocab_size}) (trimmed valid vocab), "
                f"got [{int(p[:, 1].min())}, {int(p[:, 1].max())}]"
            )
    return p


def candidate_logits(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    rows: Optional[Sequence[int] | torch.Tensor] = None,
) -> torch.Tensor:
    """Rank-only candidate projection (C6): project only candidate weight rows.

    ``hidden`` is ``(N, d)``, ``weight`` is ``(V, d)``; with ``rows`` given,
    only those weight rows are projected, returning ``(N, len(rows))``.
    This is the raw linear primitive in the promoted input dtype — head
    compute dtype / softcap / trimming semantics are applied by
    :meth:`NativeHead.project`, which rank-mode scoring uses.
    """
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or not torch.is_floating_point(hidden):
        raise ScoringError("hidden must be a 2D floating tensor (N, d)")
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2:
        raise ScoringError("weight must be a 2D tensor (V, d)")
    if hidden.shape[1] != weight.shape[1]:
        raise ScoringError(f"hidden dim {hidden.shape[1]} != weight dim {weight.shape[1]}")
    w = weight
    b = bias
    if rows is not None:
        r = torch.as_tensor(rows, dtype=torch.long, device=weight.device)
        if r.dim() != 1 or (r.numel() > 0 and (int(r.min()) < 0 or int(r.max()) >= weight.shape[0])):
            raise ScoringError(f"rows must be 1D indices in [0, {weight.shape[0]})")
        w = weight[r]
        if bias is not None:
            if bias.dim() != 1 or bias.shape[0] != weight.shape[0]:
                raise ScoringError("bias must be 1D with length V")
            b = bias[r]
    return F.linear(hidden, w, b)


def exact_lse(hidden: torch.Tensor, head: NativeHead) -> torch.Tensor:
    """One full trimmed-vocab LSE per unique predictor state (C6).

    ``hidden`` is ``(U, d)`` unique predictor states; returns ``(U,)`` in
    ``head.output_dtype``.  Exactly ``U`` LSE reductions are executed (one row
    of a single ``logsumexp`` over the ``(U, valid_vocab)`` projection).
    """
    head.validate()
    if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2:
        raise ScoringError("hidden must be a 2D tensor (U, d) of unique predictor states")
    u = hidden.shape[0]
    if u == 0:
        return torch.empty(0, dtype=head.output_dtype, device=hidden.device)
    logits = head.project(hidden)
    return _normalization(logits, head)[0]


def token_nll(
    hidden: torch.Tensor,
    head: NativeHead,
    pairs: torch.Tensor,
) -> torch.Tensor:
    """Exact conditional NLL at each actual target (C6).

    ``pairs`` is ``(E, 2)`` int64 ``(state, target)``.  Returns ``(E,)`` in loss
    precision (``head.output_dtype``): ``nll = lse[state] - logit[state,
    target]``.  One full trimmed-vocab projection and one LSE per unique state
    are computed and reused across all targets of that state.
    """
    head.validate()
    u = hidden.shape[0] if isinstance(hidden, torch.Tensor) and hidden.dim() == 2 else -1
    p = _as_pairs(pairs, u, head)
    if p.shape[0] == 0:
        return torch.empty(0, dtype=head.output_dtype, device=hidden.device)
    return _nll_from_projected(head.project(hidden), p, head)


def _owned_targets(pairs, vocab_range):
    start, stop = vocab_range
    ids = pairs[:, 1]
    events = torch.where((ids >= start) & (ids < stop))[0]
    return events, ids[events] - start


def _normalization(logits, head, pairs=None, targets=None):
    if head.vocab_range is None:
        selected = logits[pairs[:, 0], pairs[:, 1]] if pairs is not None else None
        return torch.logsumexp(logits, dim=-1), selected

    size = len(logits)
    maximum = logits.amax(-1)
    head.reduce(maximum, dist.ReduceOp.MAX)
    sums = (logits - maximum[:, None]).exp_().sum(-1)
    if pairs is not None:
        events, local = targets if targets is not None else _owned_targets(pairs, head.vocab_range)
        events, local = events.to(logits.device), local.to(logits.device)
        selected = logits.new_zeros(len(pairs))
        selected[events] = logits[pairs[events, 0], local]
        sums = torch.cat((sums, selected))
    head.reduce(sums)
    return maximum + sums[:size].log(), sums[size:]


def _greedy(logits, head):
    valid = logits.isfinite().all()
    if head.vocab_range is None:
        return valid, logits.argmax(-1)
    values, ids = logits.max(-1)
    maximum = values.clone()
    head.reduce(maximum, dist.ReduceOp.MAX)
    ids = (ids + head.vocab_range[0]).masked_fill(values != maximum, head.vocab_size)
    head.reduce(ids, dist.ReduceOp.MIN)
    return valid, ids


def _nll_from_projected(logits, pairs, head, targets=None):
    lse, selected = _normalization(logits, head, pairs, targets)
    return lse[pairs[:, 0]] - selected


def lm_argmax(hidden: torch.Tensor, head: NativeHead) -> torch.Tensor:
    """Native LM vocabulary argmax reusing the same forward/head projection.

    Returns ``(U,)`` int64 token ids; an exact tie selects the first (lowest)
    vocabulary index, matching native ``argmax``.
    """
    logits = head.project(hidden)
    return _greedy(logits, head)[1]


def lm_match(hidden: torch.Tensor, head: NativeHead, pairs: torch.Tensor) -> torch.Tensor:
    """Per scored token, whether the native greedy argmax equals the target.

    Reuses one projection for both the argmax and the targets; returns a bool
    ``(E,)`` tensor.
    """
    u = hidden.shape[0] if isinstance(hidden, torch.Tensor) and hidden.dim() == 2 else -1
    p = _as_pairs(pairs, u, head)
    if p.shape[0] == 0:
        return torch.empty(0, dtype=torch.bool, device=hidden.device)
    am = lm_argmax(hidden, head)
    return am[p[:, 0]] == p[:, 1]


def _torch_event_scores(
    hidden: torch.Tensor, head: NativeHead, all_pairs: torch.Tensor, *, mode: str, target_plan=None
) -> torch.Tensor:
    """S1 Torch/native per-event scores: exact conditional NLL (one LSE per
    unique state) in ``mode="exact"``, rank-only candidate-logit proxy (zero
    LSE) in ``mode="rank"``."""
    if mode == "exact":
        if all_pairs.shape[0] == 0:
            return torch.empty(0, dtype=head.output_dtype, device=hidden.device)
        return token_nll(hidden, head, all_pairs)
    # Rank-only: project only candidate weight rows, once, for all questions
    # at once; zero LSE.
    if head.vocab_range is not None:
        if target_plan is None:
            events, local = _owned_targets(all_pairs, head.vocab_range)
            candidates, inverse = torch.unique(local, return_inverse=True)
        else:
            events, candidates, inverse = (t.to(hidden.device) for t in target_plan)
        values = hidden.new_zeros(len(all_pairs), dtype=head.output_dtype)
        logits = head._linear(hidden, candidates)
        values[events] = logits[all_pairs[events, 0], inverse]
        head.reduce(values)
        return -values
    states = all_pairs[:, 0]
    cands = all_pairs[:, 1]
    if target_plan is None:
        used_states, s_inv = torch.unique(states, return_inverse=True)
        uniq_cands, c_inv = torch.unique(cands, return_inverse=True)
        hidden = hidden[used_states]
    else:
        s_inv = states
        uniq_cands, c_inv = (t.to(hidden.device) for t in target_plan)
    if head.native_projection is not None:
        # A live adaptation can replace the linear head after layout preparation.
        logits = head.project(hidden)[:, uniq_cands]
    else:
        logits = (head._linear(hidden, uniq_cands) if target_plan is not None else
                  head.project(hidden, rows=uniq_cands))
    return -logits[s_inv, c_inv].to(head.output_dtype)


@dataclass(frozen=True, slots=True)
class _ScorePass:
    mode: str
    rows: list[int]
    pairs: torch.Tensor
    states: torch.Tensor | None
    indices: tuple[torch.Tensor, torch.Tensor]
    chunks: tuple
    metadata: tuple | None


class _ScorePlan(NamedTuple):
    lm_parts: list
    lm_pairs: torch.Tensor | None
    lm_map: tuple | None
    full_states: torch.Tensor | None
    passes: list[_ScorePass]


def _plan_scores(batch, event_pairs, row_slice, planned_rows, scoring, limit, storage, backend, vocab, vocab_range=None):
    def metadata(pairs, count):
        if vocab_range is not None:
            events, local = _owned_targets(pairs, vocab_range)
            targets = torch.unique(local, return_inverse=True) if mode == "rank" else (local,)
            return tuple(t.to(storage) for t in (events, *targets))
        name = backend.candidate.name if mode == "rank" else backend.conditional.name
        if name == "triton":
            from ._tiled import prepare_targets
            _, order, offsets = prepare_targets(pairs, count, vocab)
            return order.to(storage), offsets.to(storage)
        if name == "cuda":
            return ()  # Already bounds-checked and densely indexed on the host.
        if name == "torch" and mode == "rank":
            return tuple(t.to(storage) for t in torch.unique(pairs[:, 1], return_inverse=True))
        return None

    packed = isinstance(batch, PackedBatch)
    prompt = isinstance(batch, _PromptBatch)
    rank = scoring in ("rank", "auto")
    # group this batch's scorable rows by question (appearance order)
    groups: dict[str, list[int]] = {}
    for r in row_slice:
        groups.setdefault(batch.row_meta[r].question_id, []).append(r)

    mode_by_q: dict[str, str] = {}
    lm_parts: list[tuple[str, int, int]] = []  # question, start, end
    for qid, members in groups.items():
        packed_rank = (rank and packed
                       and batch.row_meta[members[0]].kind in ("mc", "schema")
                       and len(members) >= 2 and len(members) == planned_rows[qid]
                       and all(batch.score_map[r].shape[0] == 1 for r in members)
                       and len({int(batch.score_map[r][0, 0]) for r in members}) == 1)
        mode_by_q[qid] = "rank" if packed_rank or (rank and prompt and qid in batch.collapsed) else "exact"
        for r in members:
            if batch.row_meta[r].kind == "lm":
                a, b = row_slice[r]
                lm_parts.append((qid, a, b))

    # Both modes use the existing scoring op. Exact normalization sees only
    # its referenced states when a candidate-only group shares the batch.
    has_rank = "rank" in mode_by_q.values()
    lm_pairs = torch.cat([event_pairs[a:b] for _, a, b in lm_parts]) if lm_parts else None
    passes = []
    for mode in ("exact", "rank"):
        pass_rows = [r for qid, members in groups.items() if mode_by_q[qid] == mode
                     for r in members if batch.row_meta[r].kind != "lm"]
        if not pass_rows:
            continue
        lengths = [row_slice[r][1] - row_slice[r][0] for r in pass_rows]
        pairs = (event_pairs if pass_rows == list(row_slice) else
                 torch.cat([event_pairs[slice(*row_slice[r])] for r in pass_rows]))
        states = None
        if has_rank or lm_pairs is not None:
            states, local = torch.unique(pairs[:, 0], return_inverse=True)
            pairs = torch.stack((local, pairs[:, 1]), dim=1)
        chunks = []
        n_states = int(pairs[:, 0].max()) + 1
        if limit and n_states > limit:
            for start in range(0, n_states, limit):
                end = start + limit
                events = torch.where((pairs[:, 0] >= start) & (pairs[:, 0] < end))[0]
                local_pairs = pairs[events]
                local_pairs[:, 0] -= start
                chunks.append((slice(start, end), events.to(storage), local_pairs.to(storage),
                               metadata(local_pairs, min(n_states-start, limit))))
        indices = tuple(t.to(storage) for t in _option_indices(lengths))
        passes.append(_ScorePass(mode, pass_rows, pairs.to(storage),
                                 states.to(storage) if states is not None else None, indices,
                                 tuple(chunks),
                                 None if chunks else metadata(pairs, n_states)))
    lm_map = None
    if lm_parts:
        lm_map = tuple(t.to(storage) for t in torch.unique(lm_pairs[:, 0], return_inverse=True))
        lm_pairs = lm_pairs.to(storage)
    # Mixed batches buffer only normalized states followed by greedy states.
    full_states = None
    if has_rank:
        full = [step.states for step in passes if step.mode == "exact"]
        if lm_pairs is not None:
            full.append(lm_map[0])
        full_states = torch.cat(full) if full else torch.empty(0, dtype=torch.long, device=storage)
    return _ScorePlan(lm_parts, lm_pairs, lm_map, full_states, passes)


def _option_indices(lengths):
    counts = torch.tensor(lengths)
    slot = torch.tensor([i for i, n in enumerate(lengths) for _ in range(n)],
                        dtype=torch.long)
    return counts, slot


def _option_means(event_scores, indices):
    counts, slot = indices
    counts = counts.to(event_scores)
    slot = slot.to(event_scores.device)
    sums = torch.zeros_like(counts)
    if sums.numel() > 0 and event_scores.shape[0] > 0:
        sums.index_add_(0, slot, event_scores)
    with torch.no_grad():
        return sums / counts  # empty option: 0/0 -> NaN


SCORING_BACKENDS = ("torch", "cuda", "triton")


class TorchScoringBackend:
    """S1 Torch/native scoring backend (C6) — the explicit reference path.

    Exact mode: :func:`token_nll` (one full trimmed-vocab projection, one LSE
    per unique state, exact conditional NLL per actual target).  Rank mode:
    candidate weight rows only, zero LSE.  LM: :func:`lm_match` on the same
    selected states.  Used on CPU, MPS and CUDA.
    """

    name = "torch"
    impl = "s1-native-head"

    def event_scores(self, hidden, head, pairs, *, mode, target_plan=None):
        return _torch_event_scores(hidden, head, pairs, mode=mode, target_plan=target_plan)

    def lm_argmax(self, hidden, head):
        return lm_argmax(hidden, head)


def _artifact_ops(pkg):
    """Find the extension ops (``candidate_scores``/``state_lse``/``state_argmax``)
    on a loaded kernel-builder artifact package."""
    for cand in (pkg, getattr(pkg, "output_scoring", None), getattr(pkg, "cuda", None)):
        if cand is not None and all(
            callable(getattr(cand, f, None)) for f in ("candidate_scores", "state_lse", "state_argmax")
        ):
            return cand
    return None


def _load_k5_artifact_ops():
    """Load the BUILT output-scoring artifact through the official K5 loader.

    ``CORE_EVAL_LOCAL_KERNELS`` points at the locally built kernel-builder
    artifact (``get_local_kernel``); no runtime compilation and no hand-copied
    ``.so`` is ever used.  Returns ``(ops, artifact_path)``; raises
    :class:`UnsupportedBackendError` with the original error chained otherwise.
    """
    local = os.environ.get("CORE_EVAL_SCORING_KERNEL") or os.environ.get("CORE_EVAL_LOCAL_KERNELS", "")
    if not local:
        raise UnsupportedBackendError(
            "scoring_backend='cuda' needs a locally BUILT kernel-builder artifact of "
            "kernels/output_scoring loaded through the official kernels loader (K5): set "
            "CORE_EVAL_LOCAL_KERNELS=<built artifact path>; no artifact is bundled and no "
            "runtime compilation is performed"
        )
    try:
        from kernels import get_local_kernel  # official HF kernels loader (K5)
    except Exception as e:
        raise UnsupportedBackendError(
            f"scoring artifact {local!r} set but the official `kernels` loader is "
            f"not importable: {e}"
        ) from e
    candidates = [Path(local)]
    sub = Path(local) / "kernels" / "output_scoring"
    if sub.is_dir():
        candidates.append(sub)
    last: Optional[Exception] = None
    for cand in candidates:
        try:
            pkg = get_local_kernel(cand)
        except Exception as e:
            last = e
            continue
        ops = _artifact_ops(pkg)
        if ops is not None:
            return ops, str(cand)
        last = UnsupportedBackendError(
            f"artifact at {cand} does not expose candidate_scores/state_lse/state_argmax"
        )
    raise UnsupportedBackendError(
        f"official get_local_kernel failed for all candidate paths "
        f"{[str(c) for c in candidates]} (K5 build pending?): {last}"
    ) from last


class CudaScoringBackend:
    """Reviewed S2a/S2b output-scoring kernel backend (CUDA devices only).

    Connects the kernel ops to the actual selected hidden states (no full
    projection, no second trunk forward): exact conditional NLL per actual
    target via :func:`exact_state_lse` (ONE streamed full trimmed-vocab LSE per
    UNIQUE predictor state, reused across all its targets) plus the S2a
    candidate op for the per-pair target logits; rank mode = the candidate op
    only; LM decisions via :func:`exact_lm_argmax` on the
    selected states.  The kernel extension is the K5-built local artifact
    (``CORE_EVAL_LOCAL_KERNELS`` + ``get_local_kernel``) supplied to the
    installed host module, whose plans and routing then drive the artifact
    kernels; a tiny warmup dispatch at load separates load errors from
    per-batch exec errors and surfaces the original error chained.
    """

    name = "cuda"

    def __init__(self, *, device=None):
        dev = torch.device(device) if device is not None else torch.device("cuda")
        cuda_ok = False
        try:
            cuda_ok = bool(torch.cuda.is_available()) and torch.cuda.device_count() > 0
        except Exception:
            cuda_ok = False
        if dev.type != "cuda" or not cuda_ok:
            raise UnsupportedBackendError(
                f"scoring_backend='cuda' dispatches the reviewed S2a/S2b output-scoring CUDA "
                f"kernels, which execute ONLY on CUDA devices; got device={dev}, "
                f"torch.cuda.is_available()={cuda_ok}; use scoring_backend='torch' (the S1 "
                "native/reference path) on this hardware — no fallback is performed silently"
            )
        self.device = dev
        from . import _output_scoring

        self.module = _output_scoring
        ops, self.artifact = _load_k5_artifact_ops()
        self._ops_provider = lambda: ops
        self._warmup()

    def _warmup(self) -> None:
        """One tiny dispatch per op at load: proves the artifact kernels really
        execute and surfaces original errors chained, before any batch."""
        try:
            d = 8
            h = torch.zeros(2, d, device=self.device)
            w = torch.zeros(4, d, device=self.device)
            s = torch.tensor([0, 1], dtype=torch.long, device=self.device)
            t = torch.tensor([0, 1], dtype=torch.long, device=self.device)
            self._dispatch("candidate_scores",
                h, w, s, t, valid_vocab=4, compute_dtype=torch.float32, output_dtype=torch.float32
            )
            self._dispatch("exact_state_lse",
                h, w, valid_vocab=4, compute_dtype=torch.float32, output_dtype=torch.float32
            )
            self._dispatch("exact_lm_argmax",
                h, w, valid_vocab=4, compute_dtype=torch.float32, output_dtype=torch.float32
            )
        except Exception as e:
            raise UnsupportedBackendError(
                f"cuda scoring backend load/exec probe failed (artifact={self.artifact}): "
                f"{type(e).__name__}: {e}"
            ) from e

    def _dispatch(self, name, *args, **kwargs):
        return getattr(self.module, name)(
            *args, ops_provider=self._ops_provider, **kwargs
        )

    def _head_kwargs(self, head: NativeHead) -> dict:
        return dict(
            bias=head.bias,
            valid_vocab=head.valid_vocab,
            compute_dtype=head.compute_dtype,
            output_dtype=head.output_dtype,
            softcap=head.softcap,
        )

    def event_scores(self, hidden, head, pairs, *, mode, target_plan=None):
        """Per-event scores from the S2a/S2b kernels: exact ``nll =
        lse[state] - logit[state, target]`` (one LSE per unique state) or the
        negated candidate logit in rank mode (zero LSE)."""
        head.validate()
        s = torch.as_tensor(pairs[:, 0], dtype=torch.long, device=hidden.device)
        t = torch.as_tensor(pairs[:, 1], dtype=torch.long, device=hidden.device)
        kw = self._head_kwargs(head)
        if not len(pairs):
            return torch.empty(0, dtype=head.output_dtype, device=hidden.device)
        if mode == "exact" and target_plan is None:
            return self._dispatch("exact_token_nll", hidden, head.weight, s, t, **kw).nll
        target = self._dispatch("candidate_scores", hidden, head.weight, s, t,
                                _prepared=target_plan is not None, **kw).logits
        if mode == "rank":
            return -target
        lse = self._dispatch("exact_state_lse", hidden, head.weight, **kw).lse
        return lse[s] - target

    def lm_argmax(self, hidden, head):
        head.validate()
        if hidden.shape[0] == 0:
            return torch.empty(0, dtype=torch.long, device=hidden.device)
        return self._dispatch("exact_lm_argmax", hidden, head.weight, **self._head_kwargs(head)).argmax


class TiledScoringBackend:
    """SM90 tiled BF16 vocabulary traversal with FP32 online normalization."""
    name = "triton"

    def __init__(self, device):
        from importlib.metadata import version
        if (torch.device(device or "cpu").type != "cuda" or not torch.cuda.is_available()
                or torch.cuda.get_device_capability(device) != (9, 0)):
            raise UnsupportedBackendError("tiled Triton scoring requires CUDA SM90")
        from . import _tiled
        if _tiled.triton is None or version("triton") != "3.6.0":
            raise UnsupportedBackendError("tiled projection requires triton==3.6.0")

    def event_scores(self, hidden, head, pairs, *, mode, target_plan=None):
        from ._tiled import tiled_nll
        if mode != "exact":
            raise UnsupportedBackendError("tiled normalization requires exact scoring")
        plan = (pairs, *(t.to(hidden.device) for t in target_plan)) if target_plan else None
        return tiled_nll(hidden, head, pairs, target_plan=plan)

    def lm_argmax(self, hidden, head):
        from ._tiled import tiled_argmax
        return tiled_argmax(hidden, head)


def get_scoring_backend(name, *, device=None):
    """Resolve the requested provider or surface its original error."""
    if name == "torch":
        return TorchScoringBackend()
    if name == "triton":
        return TiledScoringBackend(device)
    if name == "cuda":
        return CudaScoringBackend(device=device)
    raise ValueError(f"unknown scoring_backend {name!r}; supported: {list(SCORING_BACKENDS)}")


class _Scoring(NamedTuple):
    candidate: object
    conditional: object
    greedy: object

    @property
    def name(self):
        return self.conditional.name if len(set(self)) == 1 else "mixed"


class _BatchScorer:
    """Reduce selected states to option means and greedy token matches."""

    def __init__(self, head, backend, *, limit, accumulate, return_details):
        self.head = head
        self.backend = backend
        self.device = head.weight.device
        self.limit = limit
        self.accumulate = accumulate and backend.name == "torch"
        self.means = []
        self.matches = []
        self.tokens = [] if return_details else None
        self.valid = []
        self.pending = []
        self.pending_states = 0

    def update(self, hidden, unique, plan):
        selected = hidden.reshape(-1, hidden.shape[-1])[unique.to(self.device)]
        if (not self.accumulate or len(selected) > self.limit
                or (plan.full_states is not None and not len(plan.full_states))):
            self.flush_head()
            self.score_batch(selected, plan)
            return
        if self.pending_states + len(selected) > self.limit:
            self.flush_head()
        states = selected if plan.full_states is None else selected[plan.full_states.to(self.device)]
        self.pending.append((selected, plan, states))
        self.pending_states += len(selected)

    def flush_head(self):
        if not self.pending:
            return
        logits = self.head.project(torch.cat([states for _, _, states in self.pending]))
        begin = 0
        for selected, plan, states in self.pending:
            end = begin + len(states)
            self.score_batch(selected, plan, logits[begin:end])
            begin = end
        self.pending.clear()
        self.pending_states = 0

    def _greedy(self, hidden, plan, projected):
        states, inverse = (t.to(self.device) for t in plan.lm_map)
        greedy = self.backend.greedy
        if projected is None and (len(hidden) > self.limit or greedy.name != "torch"
                                  or self.backend.conditional.name != "torch" or plan.full_states is not None):
            ids = []
            selected = hidden[states] if plan.passes else hidden
            for part in selected.split(self.limit):
                if greedy.name == "torch":
                    logits = self.head.project(part)
                    valid, tokens = _greedy(logits, self.head)
                    self.valid.append(valid)
                    ids.append(tokens)
                    del logits
                else:
                    ids.append(greedy.lm_argmax(part, self.head))
            best = torch.cat(ids) if len(ids) > 1 else ids[0]
        else:
            if projected is None:
                projected = self.head.project(hidden)
            # Pure LM batches already contain exactly the unique states in order.
            if not plan.passes:
                logits = projected
            elif plan.full_states is not None:
                logits = projected[-len(states):]
            else:
                logits = projected[states]
            valid, best = _greedy(logits, self.head)
            self.valid.append(valid)
        if best.shape != states.shape:
            raise ScoringError("greedy output does not cover the planned predictor states")
        if greedy.name != "torch":
            self.valid.append(((best >= 0) & (best < self.head.vocab_size)).all())
        tokens = best[inverse]
        self.matches.append(tokens == plan.lm_pairs[:, 1].to(self.device))
        if self.tokens is not None:
            self.tokens.append(tokens)
        return projected

    def score_batch(self, hidden, plan, projected=None):
        if plan.lm_pairs is not None:
            projected = self._greedy(hidden, plan, projected)
        for step in plan.passes:
            states, logits = hidden, projected if step.mode == "exact" else None
            if step.states is not None:
                indices = step.states.to(self.device)
                states = hidden[indices]
                if logits is not None:
                    logits = logits[:len(states)] if plan.full_states is not None else logits[indices]
            if step.chunks:
                scores = hidden.new_empty(len(step.pairs), dtype=self.head.output_dtype)
                for span, events, pairs, metadata in step.chunks:
                    scores[events.to(self.device)] = self._events(states[span], pairs, step.mode, metadata)
            else:
                scores = self._events(states, step.pairs, step.mode, step.metadata, logits)
            self.means.append(_option_means(scores, step.indices))

    def _events(self, states, pairs, mode, metadata, logits=None):
        pairs = pairs.to(self.device)
        backend = self.backend.candidate if mode == "rank" else self.backend.conditional
        if mode == "exact" and backend.name == "torch":
            if logits is None:
                logits = self.head.project(states)
            scores = _nll_from_projected(logits, pairs, self.head, metadata)
        else:
            scores = backend.event_scores(states, self.head, pairs, mode=mode, target_plan=metadata)
        if scores.shape != (len(pairs),):
            raise ScoringError("scores do not cover the planned target events")
        return scores
