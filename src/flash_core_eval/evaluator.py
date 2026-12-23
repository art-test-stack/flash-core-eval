"""CORE evaluation over bounded ordinary or contiguous shared-prefix batches.

Each batch uses one native trunk forward and deduplicated selected predictor
states. MC/schema decisions use mean conditional NLL, with lowest option ID
winning exact ties even for permuted rows. LM correctness requires
every scored token to match native greedy argmax. Rank proxies apply to
eligible shared-state single-token choices.

Preparation binds the selected workload and its attention and scoring maps.
Evaluation reads live parameters and restores the model even on exceptions.
"""

from __future__ import annotations

import hashlib
import os
import warnings
from collections import Counter
from collections.abc import Mapping
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, replace
from typing import Callable

import torch
import torch.distributed as dist

from . import data as D
from .batching import batch_limits
from .sampling import (
    StratifiedReport, StratumReport, StratifiedTaskReport, task_weights, weighted_core_alpha,
    _validate_alpha,
)
from .results import (
    EvaluatorError, EvalResult, ExecutionCounts, TaskAggregate,
    _Coverage, _gather, _prepare_coverage, _decide, _aggregate_counts, _full_evidence, _individual_results,
)
from .attention import (
    ATTENTION_BACKENDS, HOPPER_BACKENDS,
    FA4_VARLEN_BACKENDS,
    UnsupportedBackendError,
    get_attention_backend,
)
from .data import PreparedDataset
from .layout import (
    MAX_LOGICAL_CONTEXT,
    MAX_ROWS_PER_FORWARD,
    PackedBatch,
    _PromptBatch,
    _plan_multi_prefix,
    _plan_prompt_only, _can_collapse, _crop_row,
    plan_ordinary,
    plan_packed,
)
from .model import HFBackend, ModelAdapter, UnsupportedModelError
from .scoring import (
    NativeHead,
    SCORING_BACKENDS,
    _BatchScorer, _Scoring, _ScorePlan,
    get_scoring_backend,
    _as_pairs,
    _plan_scores,
)

__all__ = [
    "FlashCoreEval",
    "EvaluatorError",
    "TaskAggregate",
    "ExecutionCounts",
    "EvalResult",
    "StratumReport",
    "StratifiedTaskReport",
    "StratifiedReport",
    "task_weights",
    "weighted_core_alpha",
]


def _load_dataset(dataset, tokenizer, cap, max_context, strict):
    """Resolve ``dataset`` to a PreparedDataset through the D2/D3 runtime loader.

    Returns ``(ds, config, warnings, source_root)`` where ``source_root``
    is the local artifact directory when the dataset was given as a source
    (None for a ready PreparedDataset or a Hub repo id) — used to resolve bare
    R2 rank-sidecar names as ``<root>/ranks/<name>.json``.
    """
    from pathlib import Path

    warnings: list[str] = []
    if isinstance(dataset, PreparedDataset):
        ds = dataset
        config = ds.config or "full"
        if (ds.preparation_bos_token_id is not None
                and ds.preparation_bos_token_id != D.get_bos_token_id(tokenizer)):
            raise EvaluatorError("prepared dataset BOS conflicts with the caller tokenizer BOS")
        if not ds._matches_encoding(tokenizer):
            raise EvaluatorError("prepared dataset encoding conflicts with the caller tokenizer encoding")
        if (ds.preparation_max_context is not None
                and max_context > ds.preparation_max_context and bool(ds.cropped.any())):
            raise EvaluatorError(
                f"prepared dataset was cropped at preparation context {ds.preparation_max_context}; "
                f"cannot widen to effective context {max_context}"
            )
        if cap is not None:
            want = D._stock_cap(config)
            want = -1 if want is None else int(want)
            if int(cap) != want:
                required = "full" if cap == -1 else f"cap{cap}"
                raise EvaluatorError(
                    f"cap {cap} incompatible with config {config!r} (stock max_per_task={want}). "
                    f"Prepare {required} with python -m dataset.build build --bundle BUNDLE "
                    f"--out DIR --configs {required} and reload that render."
                )
        if not ds.task_table:
            msg = (
                "prepared dataset carries no manifest task table; load it via "
                "flash_core_eval.data.load_prepared (or pass (source, config))"
            )
            if strict:
                raise EvaluatorError(msg)
            warnings.append(msg)
        return ds, config, warnings, None

    if isinstance(dataset, D.ArtifactRef):
        source, config = dataset.root, dataset.config
    elif (
        isinstance(dataset, (tuple, list))
        and len(dataset) == 2
        and isinstance(dataset[0], (str, os.PathLike))
    ):
        source, config = dataset[0], str(dataset[1])
    else:
        source, config = dataset, None
    if config is None:
        config = "full" if cap in (None, -1) else f"cap{cap}"
    source_root = Path(str(source)) if Path(str(source)).is_dir() else None
    ds = D.load_prepared(
        source, config, tokenizer=tokenizer, max_context=max_context, max_per_task=cap,
    )
    return ds, config, warnings, source_root


def _native_head(adapter: ModelAdapter, compute_dtype: torch.dtype, backend, scoring, mesh) -> NativeHead:
    """Build the C6 native head contract from the C4 adapter (never guessed)."""
    lm_head = adapter.lm_head
    if lm_head is None or not hasattr(lm_head, "weight"):
        raise EvaluatorError("model has no lm_head.weight; the C4 adapter requires one")
    adapted = ("forward" in vars(lm_head) or lm_head._forward_hooks or lm_head._forward_pre_hooks
               or (type(lm_head) not in (torch.nn.Linear, getattr(adapter.backend, "linear_head_type", None))))
    if adapted and (backend.name != "torch" or scoring == "rank"):
        raise EvaluatorError("adapted heads require exact native Torch projection")
    if adapted and adapter.vocab_range is not None:
        raise EvaluatorError("vocabulary shards require an unmodified linear head")
    output_dtype = torch.float64 if compute_dtype == torch.float64 else torch.float32
    return NativeHead(
        native_projection=adapter.head if adapted else None,
        weight=lm_head.weight,
        bias=getattr(lm_head, "bias", None),
        valid_vocab=adapter.vocab_size,
        vocab_range=adapter.vocab_range, reduce=mesh.reduce_score if adapter.vocab_range is not None else None,
        compute_dtype=compute_dtype,
        output_dtype=output_dtype,
        softcap=adapter.capabilities.logits_softcap,
    ).validate()


# --------------------------------------------------------------------------- #
# Batch run — ONE execution/scoring path for ordinary AND packed batches      #
# --------------------------------------------------------------------------- #


def _plan_batches(rows, *, strategy, max_rows, max_context, max_width, pad_token_id, scoring,
                  max_batch_tokens=None, batch_size=None, share=True, omit_suffix=True, expanded_limit=None, input_limits=None):
    if strategy == "packed-multi":
        bounds = {} if batch_size is None else {"max_inputs": batch_size}
        batches = _plan_multi_prefix(rows, max_rows=max_rows, max_context=max_context,
                                     max_width=max_width, share=share, omit_suffix=omit_suffix,
                                     input_limits=input_limits, **bounds)
    elif strategy == "packed":
        bounds = {} if batch_size is None else {"_max_inputs": batch_size}
        batches = plan_packed(rows, max_rows=max_rows, max_context=max_context, max_width=max_width,
                              _input_limits=input_limits, **bounds)
    else:
        bounds = dict(max_rows=max_rows, max_context=max_context, pad_token_id=pad_token_id,
                      _input_limits=input_limits)
        if max_batch_tokens is not None:
            bounds.update(max_tokens=max_batch_tokens, max_physical_tokens=max_batch_tokens)
        else:
            bounds["max_tokens"] = max(1024, max_context)
        if strategy == "combined":
            batches = _plan_prompt_only(rows, **bounds, expanded_limit=expanded_limit)
        else:
            batches = plan_ordinary(rows, **bounds)
    for b in batches:  # never silently disable a limit
        if b.n_rows > max_rows:
            raise EvaluatorError(f"planned batch violates row bound: rows={b.n_rows}>{max_rows}")
        if isinstance(b, PackedBatch):
            if b.physical_width > max_width or b.logical_context > max_context:
                raise EvaluatorError(
                    f"planned packed batch violates bounds: physical_width={b.physical_width}>"
                    f"{max_width} or logical_context={b.logical_context}>{max_context}"
                )
        elif b.width > max_context:
            raise EvaluatorError(
                f"planned batch violates bounds: width={b.width}>{max_context}"
            )
    planned_rows = (Counter(m.question_id for batch in batches for m in batch.row_meta)
                    if scoring in ("rank", "auto") and strategy in ("packed", "packed-multi") else {})
    return batches, planned_rows


def _score_mapping(batch):
    ids = batch.input_ids
    device = ids.device
    packed = isinstance(batch, PackedBatch)
    prompt = isinstance(batch, _PromptBatch)
    W = ids.shape[-1]
    row_slice: dict[int, tuple[int, int]] = {}
    packed_maps: list[torch.Tensor] = []
    target_positions: list[int] = []
    offset = 0
    for r, m in enumerate(batch.row_meta):
        if m.score_end <= m.score_start:
            continue
        if packed:
            sm = batch.score_map[r]
            packed_maps.append(sm)
            n = sm.shape[0]
        else:
            start = m.segment * W if prompt else r * W
            target_positions.extend(range(start + m.score_start, start + m.score_end))
            n = m.score_end - m.score_start
        row_slice[r] = (offset, offset + n)
        offset += n
    if not row_slice:
        return None
    if packed:
        score_map = torch.cat(packed_maps).to(device=device, dtype=torch.long)
        keys, target_indices = score_map[:, 0], score_map[:, 1]
    else:
        target_indices = torch.tensor(target_positions, dtype=torch.long, device=device)
        keys = target_indices - 1
    if prompt:
        targets = torch.tensor([token for r in batch.options for token in r.token_ids[r.score_start:r.score_end]],
                               dtype=torch.long, device=device)
    elif packed and batch._source_rows:
        targets = torch.tensor([token for r in row_slice for token in
                                batch._source_rows[r].token_ids[batch.row_meta[r].score_start:batch.row_meta[r].score_end]],
                               dtype=torch.long, device=device)
    else:
        if int(target_indices.min()) < 0 or int(target_indices.max()) >= ids.numel():
            raise EvaluatorError("target index outside the prepared batch")
        targets = ids.reshape(-1)[target_indices].long()
    return keys, targets, row_slice


def _prepare_batches(rows, *, max_questions=None, grouped=False, **limits):
    if max_questions is None and not grouped:
        batches, planned_rows = _plan_batches(rows, **limits)
    else:
        groups = {}
        for row in rows:
            groups.setdefault(row.question_id, []).append(row)
        pools = {}
        for members in groups.values():
            kind = "conditional"
            if grouped:
                if members[0].kind == "lm":
                    kind = "lm"
                elif _can_collapse([_crop_row(r, limits["max_context"]) for r in members]):
                    kind = "prompt"
            pools.setdefault(kind, []).append(members)
        batches, planned_rows = [], Counter()
        for kind, questions in pools.items():
            size = max_questions or len(questions)
            bounds = limits
            if kind != "conditional":
                inputs = limits["batch_size"] or limits["max_rows"]
                bounds = limits | dict(strategy="combined", max_rows=min(limits["max_rows"], inputs))
            for start in range(0, len(questions), size):
                chunk = [r for group in questions[start:start + size] for r in group]
                current, sizes = _plan_batches(chunk, **bounds)
                batches.extend(current)
                planned_rows.update(sizes)
    return batches, planned_rows


@dataclass(slots=True)
class _Forward:
    input_ids: torch.Tensor
    positions: torch.Tensor
    logical: torch.Tensor
    segments: torch.Tensor | None
    attention: Callable | None
    unique: torch.Tensor
    plan: _ScorePlan


class _ScoringFailure(EvaluatorError):
    """A TP peer has already signalled failure at this scoring boundary."""


class _Groups:
    """Caller-owned process groups, resolved once for the lifetime of a monitor."""

    def __init__(self, mesh, device):
        self.device = device
        self.dp = self.tp = None
        self.rank, self.size, self.tp_size = 0, 1, 1
        self.reporting_rank = True
        if mesh is None:
            return
        names = tuple(mesh) if isinstance(mesh, Mapping) else getattr(mesh, "mesh_dim_names", None)
        if not names or set(names) - {"dp", "tp"} or len(set(names)) != len(names):
            raise EvaluatorError("device_mesh needs named dp and/or tp groups")
        if not dist.is_initialized():
            raise EvaluatorError("device_mesh requires initialized process groups")
        groups = mesh if isinstance(mesh, Mapping) else {k: mesh.get_group(k) for k in names}
        if any(group is None or dist.get_rank(group) < 0 for group in groups.values()):
            raise EvaluatorError("worker is not a member of device_mesh")
        if "dp" in groups:
            self.size = dist.get_world_size(groups["dp"])
            if self.size > 1:
                self.dp = groups["dp"]
                self.rank = dist.get_rank(self.dp)
        if "tp" in groups:
            self.tp_size = dist.get_world_size(groups["tp"])
            if self.tp_size > 1:
                self.tp = groups["tp"]
        if self.tp is not None and self.dp is not None:
            row = tuple(dist.get_process_group_ranks(self.tp))
            rows = _gather(row, self.dp)
            columns = _gather(dist.get_process_group_ranks(self.dp), self.tp)
            with self.check():
                members = set().union(*rows)
                if len(members) != self.size * self.tp_size or members != set().union(*columns):
                    raise EvaluatorError("DP and TP groups must form a rectangle")
                # Pick the same DP column even when both axes use different rank orders.
                leader = min(rows, key=min)[0]
                column = next(c for c in columns if leader in c)
                self.rank = next(i for i, rank in enumerate(column) if rank in row)

        self.reporting_rank = self.rank == 0 and (self.tp is None or dist.get_rank(self.tp) == 0)

    @property
    def distributed(self):
        return self.dp is not None or self.tp is not None

    def reduce_score(self, values, op=dist.ReduceOp.SUM):
        # A failed peer enters the enclosing TP check instead of this reduction.
        ready = torch.zeros(1, dtype=torch.long, device=self.device)
        dist.all_reduce(ready, group=self.tp)
        if ready.item():
            raise _ScoringFailure("peer evaluation failed")
        dist.all_reduce(values, op=op, group=self.tp)

    @contextmanager
    def check(self, *, tp_only=False, packet=None, auto_attention=False):
        """Propagate local errors before peers enter the next collective."""
        dp = None if tp_only else self.dp
        if dp is None and self.tp is None:
            yield
            return
        status = packet
        if status is None:
            status = torch.zeros(2 if auto_attention else 1, dtype=torch.long, device=self.device)
        error = None
        try:
            yield
        except dist.DistError:
            # The training runtime must recover a failed collective.
            raise
        except Exception as exc:
            if tp_only and isinstance(exc, _ScoringFailure):
                raise
            # A missing kernel on one rank requires every rank to rebuild the same plan.
            if auto_attention and isinstance(exc, UnsupportedBackendError):
                status[1] = 1
            else:
                status[0] = 1
            error = exc
        if self.tp is not None:
            # TP workers replicate the counts. Sum only failure, mode and numerical status.
            dist.all_reduce(status[:3], group=self.tp)
        if dp is not None:
            dist.all_reduce(status, group=dp)
        if auto_attention:
            failed, unavailable = status.tolist()
            if unavailable and not failed:
                raise error or UnsupportedBackendError("attention kernel unavailable on a peer")
            if failed and (error is None or isinstance(error, UnsupportedBackendError)):
                raise EvaluatorError("peer evaluation failed") from error
        if error is not None:
            raise error
        if not auto_attention and packet is None and status.item():
            raise EvaluatorError("peer evaluation failed")


class FlashCoreEval:
    """Evaluate the current model weights with the base-model CORE protocol.

    Call evaluate() directly, or prepare_eval(dataset=None) to prepare ahead
    of a training loop. Without an explicit dataset, the first preparation
    caches the pinned stock render and tokenized inputs under FCE_CACHE_DIR.

    device_mesh accepts named dp/tp axes or a mapping of existing groups.
    All members enter the same phases and reporting mode. DDP uses the live
    module directly, so synchronize buffers first. TP accepts a replicated head or
    an explicit ModelAdapter vocabulary partition. The training runtime owns failures inside model collectives.

    tasks accepts "core" or comma-separated CORE names. "hellaswag"
    and "hellaswag-zeroshot" are separate tasks. Only complete coverage gives
    result.core. Other runs report result.subset_score and result.per_task.

    max_per_task selects a stock render before demonstrations are drawn.
    A seed reorders those questions within each task. It
    preserves the rendered examples, demonstrations and target spans.

    batch_size is required per DP replica. Supply a positive input limit or a
    mapping covering each evaluated task, optionally with a "default" limit.
    Mixed forwards respect the smallest participating limit. max_seq_len
    bounds each logical sequence and defaults to the supported model context.
    """

    def __init__(self, model, tokenizer=None, *, adapter=None, tasks="core", max_per_task=None,
                 batch_size, max_seq_len=None, seed=None, device=None, device_mesh=None):
        device = device if device is not None else (
            model.device if isinstance(model, ModelAdapter) else next(model.parameters()).device
        )
        cfg = _EvalConfig(device, batch_size, device_mesh=device_mesh, max_per_task=max_per_task,
                          max_seq_len=max_seq_len, seed=seed)
        mesh = cfg.device_mesh
        with mesh.check():
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                # Uneven workloads cannot participate in DDP's forward-time collectives.
                model = model.module
            if adapter is not None:
                model = adapter.bind(model, tokenizer)
            cfg.tasks = D.select_tasks(tasks)
            self._configure(model, tokenizer, cfg)
            live = self.adapter.model
            owned = getattr(live, "_device_mesh", None)
            group = getattr(live, "tp_group", None)
            if isinstance(owned, Mapping):
                group = owned.get("tp", group)
            elif "tp" in (getattr(owned, "mesh_dim_names", None) or ()):
                group = owned.get_group("tp")
            size = getattr(live, "tp_size", None) or getattr(live, "_tp_size", None)
            ranks = dist.get_process_group_ranks(group) if group is not None else None
            if mesh.tp is None and ((isinstance(size, int) and size > 1) or (ranks and len(ranks) > 1)):
                raise EvaluatorError("model TP topology requires an explicit evaluator TP device_mesh")
            if ((isinstance(size, int) and size > 1 and size != mesh.tp_size) or
                    (ranks and mesh.tp is not None and tuple(ranks) != tuple(dist.get_process_group_ranks(mesh.tp)))):
                raise EvaluatorError("model and evaluator TP groups differ")
        if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device) != (9, 0):
            warnings.warn("Flash CORE Eval targets SM90 for optimized CUDA execution. "
                          "Other CUDA architectures use portable defaults.", stacklevel=2)
        self._plan = None

    def _configure(self, model, tokenizer, cfg):
        self.model = model
        self.requested = cfg
        self.config = copy(cfg).validate()
        self.adapter, self.tokenizer, self.device = _resolve_adapter(model, tokenizer, self.config)
        if self.config.strategy in ("packed", "packed-multi") and isinstance(self.adapter.backend, HFBackend):
            self.adapter.backend.validate_packed(self.adapter.model)
        self.config.device_mesh.device = self.device
        if self.adapter.vocab_range is not None and self.config.device_mesh.tp is None:
            raise EvaluatorError("vocabulary shards require an explicit TP group")
        self.context = _context_bound(self.config, self.adapter)
        self.attention = self.setup_attention()
        self.scoring = self.setup_scoring()

    def setup_attention(self):
        cfg = self.config
        return get_attention_backend(cfg.attention_backend, device=self.device,
                                     allow_metal_jit=cfg.allow_metal_jit, dtype=self.adapter.compute_dtype)

    def setup_scoring(self):
        return _bind_scoring(self.config, self.adapter)

    def setup_batching(self, rows, ctx):
        return batch_limits(self.adapter, self.config, self.scoring, rows, ctx)

    def prepare_eval(self, dataset=None, **options):
        """Prepare a reusable workload and choose attention from the device and batch layout."""
        try:
            self._plan = _setup(self, dataset, options, True)
            return self
        except UnsupportedBackendError as exc:
            warnings.warn(f"Optimized attention unavailable ({exc}). Using portable attention.",
                          RuntimeWarning, stacklevel=2)
        # Retry outside the exception handler to release partially bound batches.
        if options.get("share_prefix") is not None or not options.get("omit_suffix", self.requested.omit_suffix):
            options = dict(options, strategy="packed-multi")
        self._plan = _setup(self, dataset, dict(options, attention_backend=None))
        return self

    def _prepare_eval(self, dataset=None, **options):
        """Bind explicit benchmark controls without automatic selection or fallback."""
        self._plan = _setup(self, dataset, options)
        return self

    def evaluate(self, *, return_details=False) -> EvalResult:
        """Prepare on first use, then read the current parameters on every call."""
        if self._plan is None:
            self.prepare_eval()
        return self._plan.evaluate(return_details=return_details)

    def evaluate_full(self, *, return_details=False) -> EvalResult:
        """Evaluate all configured questions once with exact vocabulary scoring."""
        monitor = copy(self)
        if self._plan is not None:
            monitor.config = self._plan.config
            monitor.attention = self._plan.attention
            monitor.scoring = self._plan.scoring
        monitor.config = replace(monitor.config, tasks=self.config.tasks, max_per_task=-1, ranks=None,
                                 stratified_cap=None, seed=self.config.seed, scoring="exact", strict=True)
        monitor.context = _context_bound(monitor.config, monitor.adapter)
        # Fresh full plans need the same selection as evaluate(). Reuse a prepared
        # provider when possible, but keep the exact settings for a portable retry.
        monitor.requested = replace(monitor.config, strategy="auto", attention_backend=None,
                                    routing="fixed", share_prefix=None)
        monitor.prepare_eval()
        return monitor.evaluate(return_details=return_details)


@dataclass(frozen=True, slots=True, repr=False)
class _PreparedEvaluation:
    adapter: ModelAdapter
    device: torch.device
    dtype: torch.dtype
    vocab: int
    scoring: _Scoring
    config: _EvalConfig
    attention: object
    accumulate: bool
    forwards: list[_Forward]
    coverage: _Coverage
    mesh: _Groups

    @torch.no_grad()
    def evaluate(self, *, return_details=False) -> EvalResult:
        """Read current weights. Only full reports materialize individual results."""
        coverage, mesh = self.coverage, self.mesh
        # Distributed packets prepend failure and reporting mode to validity and slot counts.
        prefix = 2 if mesh.distributed else 0
        dtype = torch.int64 if mesh.distributed else torch.int32
        packet = torch.zeros(prefix + 1 + len(coverage.slots), dtype=dtype, device=self.device)
        with mesh.check(packet=packet):
            scorer = self._score(return_details)
            winners, correct, valid = _decide(scorer, coverage)
            if mesh.distributed:
                packet[1] = int(return_details)
            packet[prefix] = ~valid
            packet[prefix + 1:].index_add_(0, coverage.slot_ids, correct.to(dtype))
            if return_details:
                evidence = _full_evidence(coverage, winners, correct, scorer.tokens)

        values = packet.tolist()
        if mesh.distributed:
            failed, detailed, *values = values
            if failed:
                raise EvaluatorError("peer evaluation failed")
            if detailed not in (0, mesh.size * mesh.tp_size):
                raise EvaluatorError("workers disagree on return_details")
        invalid, *counts = values
        if invalid:
            raise EvaluatorError("nonfinite scored values or invalid greedy token in evaluation")
        if return_details and mesh.dp is not None and evidence.numel():
            dist.all_reduce(evidence, group=mesh.dp)
        result = _aggregate_counts(counts, coverage)
        result._reporting_rank = mesh.reporting_rank
        if return_details:
            _individual_results(result, coverage, evidence)
        return result

    def _score(self, return_details):
        with self.mesh.check(tp_only=True):
            adapter = self.adapter
            if (adapter.device != self.device or adapter.compute_dtype != self.dtype
                    or adapter.vocab_size != self.vocab
                    or adapter.backend.capabilities(adapter.model) != adapter.capabilities):
                raise EvaluatorError("model device or capabilities changed. Prepare the evaluation again")
            head = _native_head(adapter, self.dtype, self.scoring, self.config.scoring, self.mesh)
            scorer = _BatchScorer(head, self.scoring, limit=self.config.max_predictor_states,
                                  accumulate=self.accumulate, return_details=return_details)
        custom_backend = type(adapter.backend) is not HFBackend
        error = None
        with adapter.eval_mode():
            for step in self.forwards:
                ids, pos, logical, segments = step.input_ids, step.positions, step.logical, step.segments
                if custom_backend:
                    # Custom backends may mutate their arguments.
                    ids, pos, logical = ids.clone(), pos.clone(), logical.clone()
                    if segments is not None:
                        segments = segments.clone()
                out = adapter._forward(ids, pos, segments, step.attention, logical)
                if adapter.vocab_range is not None:
                    with self.mesh.check(tp_only=True):
                        scorer.update(out.hidden, step.unique, step.plan)
                elif error is None:
                    try:
                        scorer.update(out.hidden, step.unique, step.plan)
                    except Exception as exc:
                        if self.mesh.tp is None:
                            raise
                        # Finish the same TP forwards as our peers before reporting a local scoring failure.
                        error = exc
                del out
            if error is not None:
                raise error
            if adapter.vocab_range is not None and scorer.pending:
                with self.mesh.check(tp_only=True):
                    scorer.flush_head()
            else:
                scorer.flush_head()
        return scorer


def _bind_scoring(cfg, adapter):
    request = cfg.scoring_backend
    if isinstance(request, dict):
        if not request or request.keys() - set(_Scoring._fields):
            raise EvaluatorError("scoring_backend operations are candidate, conditional and greedy")
        names = {key: request.get(key, "torch") for key in _Scoring._fields}
        if names["candidate"] == "triton":
            raise EvaluatorError("Triton does not implement candidate scoring")
    else:
        names = dict.fromkeys(_Scoring._fields, request)
    if any(name not in SCORING_BACKENDS for name in names.values()):
        raise EvaluatorError(f"scoring_backend must be one of {list(SCORING_BACKENDS)}, got {request!r}")
    if "triton" in names.values() and (adapter.compute_dtype != torch.bfloat16 or
                                       (names["candidate"] == "triton" and cfg.scoring != "exact")):
        raise EvaluatorError("Triton scoring requires BF16 and exact mode")
    if adapter.vocab_range is not None and any(name != "torch" for name in names.values()):
        raise EvaluatorError("vocabulary shards require Torch scoring")
    providers = {name: get_scoring_backend(name, device=adapter.device)
                 for name in dict.fromkeys(names.values())}
    return _Scoring(**{key: providers[name] for key, name in names.items()})


@dataclass
class _EvalConfig:
    device: object
    batch_size: int | dict
    device_mesh: object = None
    max_per_task: int | None = None
    tasks: tuple[str, ...] | None = None
    max_rows: int | None = None
    max_seq_len: int | None = None
    strategy: str | None = "auto"
    attention_backend: str | None = None
    max_batch_tokens: int | None = None
    scoring: str = "auto"
    scoring_backend: str | dict = "torch"
    strict: bool = True
    ranks: object = None
    stratified_cap: int | None = None
    alpha: float | None = None
    allow_metal_jit: bool | None = None
    seed: int | None = None
    max_questions_per_forward: int | None = None
    routing: str = "fixed"
    share_prefix: bool | None = None
    omit_suffix: bool = True
    direct_schedule: str | None = None
    max_predictor_states: int = 128
    residency: str = "cpu"

    def __post_init__(self):
        if not isinstance(self.device_mesh, _Groups):
            self.device_mesh = _Groups(self.device_mesh, self.device)

    def validate(self) -> "_EvalConfig":
        """Normalize defaults in place and enforce option compatibility."""
        if self.tasks is None:
            self.tasks = D.CORE_TASKS
        elif not isinstance(self.tasks, tuple):
            self.tasks = D.select_tasks(self.tasks)
        if self.residency not in ("cpu", "device"):
            raise EvaluatorError("residency must be cpu or device")
        requested_device = torch.device(self.device)
        cuda = requested_device.type == "cuda"
        if self.strategy == "auto":
            if self.attention_backend in ("fa4-mask", "fa4-sparse", *FA4_VARLEN_BACKENDS, *HOPPER_BACKENDS):
                self.strategy = "packed-multi"
            elif self.attention_backend == "metal":
                self.strategy = "packed"
            elif self.attention_backend in (None, "native"):
                self.strategy = "combined"
            else:
                self.strategy = "ordinary"
        elif self.strategy is None:
            self.strategy = ("packed-multi" if self.attention_backend in (*FA4_VARLEN_BACKENDS, *HOPPER_BACKENDS)
                             else "ordinary")
        if self.strategy not in ("combined", "ordinary", "packed", "packed-multi"):
            raise EvaluatorError(f"unknown evaluation strategy {self.strategy!r}")
        if self.attention_backend is None:
            self.attention_backend = "native" if self.strategy == "combined" else "torch"
        if self.attention_backend not in ATTENTION_BACKENDS:
            raise EvaluatorError(
                f"attention_backend must be one of {ATTENTION_BACKENDS}, got {self.attention_backend!r}"
            )
        if self.attention_backend in FA4_VARLEN_BACKENDS and self.strategy != "packed-multi":
            raise EvaluatorError("native FA4 varlen requires strategy='packed-multi'")
        if self.routing not in ("fixed", "adaptive", "by_question_type"):
            raise EvaluatorError("routing must be fixed, adaptive or by_question_type")
        if self.routing == "by_question_type" and self.strategy not in ("combined", "packed-multi"):
            raise EvaluatorError("question-type routing requires combined or packed-multi")
        if self.routing == "adaptive" and self.attention_backend not in (
                "direct-fa3", "fa4-mask", "fa4-sparse", *FA4_VARLEN_BACKENDS):
            raise EvaluatorError("adaptive routing requires a shared FlashAttention provider")
        if self.strategy != "packed-multi" and (
                self.attention_backend in HOPPER_BACKENDS or self.share_prefix is not None
                or not self.omit_suffix or self.routing == "adaptive"):
            raise EvaluatorError("varlen and routing controls require packed-multi")
        independent = self.attention_backend in ("fa3-varlen", "fa4-varlen")
        if self.share_prefix is None:
            self.share_prefix = not independent
        if type(self.share_prefix) is not bool or type(self.omit_suffix) is not bool or (self.share_prefix and independent):
            raise EvaluatorError("invalid sharing or suffix setting for the requested attention")
        if self.direct_schedule is not None:
            from ._direct_fa3 import DESIGNS
            if self.attention_backend != "direct-fa3" or self.direct_schedule not in DESIGNS:
                raise EvaluatorError("expected a Direct FA3 schedule")
        packed = self.strategy in ("packed", "packed-multi")
        if packed and self.attention_backend == "native":
            raise EvaluatorError(
                f"strategy={self.strategy!r} requires a C5 segments-aware attention_backend "
                "('torch', 'metal', 'fa4-mask', 'fa4-sparse'): the model's "
                "native attention call cannot express branch isolation over a contiguous packed "
                "buffer (sibling branches would leak into each other); only a C5 "
                "segments-aware op is correct for packed batches"
            )
        if self.strategy == "packed-multi" and self.attention_backend == "metal":
            raise EvaluatorError("strategy='packed-multi' requires a multi-root Torch or FA4 attention backend")
        if self.strategy == "combined" and self.attention_backend != "native":
            raise EvaluatorError("strategy='combined' requires native attention")
        if self.scoring not in ("exact", "rank", "auto"):
            raise EvaluatorError(f"scoring must be 'exact', 'rank' or 'auto', got {self.scoring!r}")
        for label, limit in (("max_rows", self.max_rows), ("max_questions_per_forward", self.max_questions_per_forward)):
            if limit is not None and (type(limit) is not int or limit < 1):
                raise EvaluatorError(f"{label} must be a positive integer")
        if isinstance(self.batch_size, dict):
            if not self.batch_size:
                raise EvaluatorError("batch_size mapping cannot be empty")
            overrides = {}
            for key, value in self.batch_size.items():
                name = "default" if key == "default" else D.task_name(key)
                if name in overrides:
                    raise EvaluatorError(f"duplicate batch_size override for {name}")
                overrides[name] = value
            self.batch_size = overrides
        sizes = self.batch_size.values() if isinstance(self.batch_size, dict) else (self.batch_size,)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise EvaluatorError("batch_size must be a positive integer or a task mapping")
        if self.max_seq_len is not None and (type(self.max_seq_len) is not int or self.max_seq_len < 1
                                             or (not cuda and self.max_seq_len > MAX_LOGICAL_CONTEXT)):
            raise EvaluatorError("max_seq_len outside the supported range")
        if type(self.max_predictor_states) is not int or self.max_predictor_states < 1:
            raise EvaluatorError("max_predictor_states must be positive")
        if self.seed is not None and type(self.seed) is not int:
            raise EvaluatorError("seed must be an integer")
        if self.max_per_task is not None and (type(self.max_per_task) is not int or
                                              (self.max_per_task != -1 and self.max_per_task < 1)):
            raise EvaluatorError("max_per_task must be a positive integer or -1 for full CORE")
        if self.stratified_cap is not None and self.ranks is None:
            raise EvaluatorError("stratified_cap requires ranks and a full render")
        if self.ranks is not None and self.max_per_task not in (None, -1):
            raise EvaluatorError("stratified sampling requires full CORE, separate from a positive stock cap")
        # R2 opt-in parameter validation
        if self.alpha is not None:
            self.alpha = _validate_alpha(self.alpha)
        if self.ranks is not None:
            if self.stratified_cap is None:
                raise EvaluatorError(
                    "ranks=... requires stratified_cap=n (per-task cap selecting ranks "
                    "<= min(n, N_t) from the full population)"
                )
            self.stratified_cap = int(self.stratified_cap)
            if self.stratified_cap < 1:
                raise EvaluatorError(f"stratified_cap must be >= 1, got {self.stratified_cap}")
        return self


def _resolve_adapter(model, tokenizer, cfg: _EvalConfig):
    """Bind the already-in-memory model (no transformers/gpt-lab import)."""
    if isinstance(model, ModelAdapter):
        adapter = model
        if tokenizer is None:
            tokenizer = adapter.tokenizer
    else:
        adapter = ModelAdapter(model, tokenizer, max_rows=cfg.max_rows)
    if tokenizer is None:
        raise EvaluatorError("a tokenizer is required")
    dev = torch.device(cfg.device)
    model_device = adapter.device
    if dev.type != model_device.type or (
        dev.type != "cpu" and dev.index is not None and dev.index != model_device.index
    ):
        raise EvaluatorError(f"requested device {dev} differs from model device {model_device}")
    return adapter, tokenizer, model_device


def _context_bound(cfg: _EvalConfig, adapter) -> int:
    """Effective logical context: laptop limit and actual model capacity."""
    model_cap = int(adapter.capabilities.max_context)
    ctx = min(cfg.max_seq_len or model_cap, model_cap)
    if torch.device(cfg.device).type != "cuda":
        ctx = min(ctx, MAX_LOGICAL_CONTEXT)
    if cfg.max_batch_tokens is not None and (type(cfg.max_batch_tokens) is not int or cfg.max_batch_tokens < 1):
        raise EvaluatorError("max_batch_tokens must be a positive integer")
    packed = cfg.strategy in ("packed", "packed-multi")
    cuda = torch.device(cfg.device).type == "cuda"
    if packed and cfg.max_batch_tokens is not None and cfg.max_batch_tokens > ctx and (cfg.strategy == "packed" or not cuda):
        raise EvaluatorError("packing wider than the context requires CUDA and strategy='packed-multi'")
    return ctx


def _load_sidecar(cfg: _EvalConfig, ds, config, source_root):
    """R2 opt-in: load + validate the rank sidecar and select nested ranks."""
    if cfg.ranks is None:
        return None, None, None
    if config != "full" or cfg.max_per_task not in (None, -1):
        raise EvaluatorError(
            "stratified selection (ranks=...) requires the FULL population: config "
            f"'full' with max_per_task=None/-1 (got config={config!r}, max_per_task={cfg.max_per_task!r}); R1 rank "
            "sidecars are keyed to the full rendered dataset"
        )
    rank_path = D.resolve_rank_path(cfg.ranks, source_root)
    manifest_view = {
        "config": config,
        "fingerprint": ds.manifest_fingerprint,
        "content_sha256": ds.manifest_content_sha256,
        "rank_text": {"sha256": ds.manifest_rank_text_sha256},
        "tasks": ds.task_table,
    }
    sidecar = D.load_rank_sidecar(rank_path, manifest=manifest_view, config="full")
    rank_pairs = {(task, q) for task, qmap in sidecar.by_task.items() for q in qmap}
    data_pairs = set(zip(ds.tasks, ds.question_ids))
    if data_pairs != rank_pairs:
        miss = sorted(rank_pairs - data_pairs)
        extra = sorted(data_pairs - rank_pairs)
        msg = (
            "rank sidecar task/question ID coverage != full prepared population: "
            f"{len(miss)} rank pairs missing from data (e.g. {miss[:3]}), "
            f"{len(extra)} data pairs not in ranks (e.g. {extra[:3]})"
        )
        raise EvaluatorError(msg)
    sel = sidecar.select(cfg.stratified_cap)
    task_order = [str(t["task"]) for t in ds.task_table] or sorted(sidecar.by_task)
    selected_order = [q for t in task_order for q in sel.get(t, [])]
    stratified_proto = {
        "ranks_name": sidecar.name,
        "ranks_path": str(rank_path),
        "rank_content_sha256": sidecar.content_sha256,
        "rank_files": sidecar.files,
        "dataset_fingerprint": sidecar.dataset_fingerprint or ds.manifest_fingerprint,
        "dataset_content_sha256": sidecar.dataset_content_sha256 or ds.manifest_content_sha256,
        "seed": sidecar.seed,
        "cap": cfg.stratified_cap,
    }
    return sidecar, stratified_proto, selected_order


def _question_coverage(ds, strict: bool):
    """Strict coverage checks on the full prepared dataset."""
    question_tasks: dict[str, str] = {}
    question_options: set[tuple[str, int]] = set()
    for q, task, option in zip(ds.question_ids, ds.tasks, ds.options):
        if strict:
            if q in question_tasks and question_tasks[q] != task:
                raise EvaluatorError(f"question ID {q!r} belongs to multiple tasks")
            if (q, option) in question_options:
                raise EvaluatorError(f"duplicate question option {q!r}/{option}")
            question_options.add((q, option))
        question_tasks[q] = task
    if strict and ds.task_table:
        actual = Counter(question_tasks.values())
        expected = {str(t["task"]): int(t["n_selected"]) for t in ds.task_table}
        if len(expected) != len(ds.task_table):
            raise EvaluatorError("duplicate tasks in manifest task table")
        if any(actual[t] != n for t, n in expected.items()) or set(actual) - set(expected):
            raise EvaluatorError(
                f"prepared question group counts {dict(actual)} != manifest selected counts {expected}"
            )
    return question_tasks


def _select_rows(cfg, ds, question_tasks, selected_order):
    if cfg.seed is not None:
        if cfg.ranks is not None:
            raise EvaluatorError("seed and stratified rank ordering are mutually exclusive")
        selected_order = D.seeded_order(question_tasks, cfg.seed)
    order = selected_order if selected_order is not None else list(question_tasks)
    mesh = cfg.device_mesh
    row_order = order[mesh.rank::mesh.size]
    if cfg.ranks is not None:
        # Report in rank order but keep stratified batches in artifact order.
        selected = set(row_order)
        row_order = [q for q in question_tasks if q in selected]
    return order, ds.rows(row_order)


def _bind_plan(monitor, rows, head):
    """Plan batches, bind attention providers and build per-batch operations."""
    cfg, adapter, dev, ctx = monitor.config, monitor.adapter, monitor.device, monitor.context
    cuda = dev.type == "cuda"
    packed = cfg.strategy in ("packed", "packed-multi")
    # A CUDA multi-root row can exceed logical context while every tree stays in range.
    batch_size, limits, tokens = monitor.setup_batching(rows, ctx)
    packed_width = tokens if packed and tokens is not None else ctx

    pad = D.get_pad_token_id(monitor.tokenizer)
    if not cuda:
        batch_size = min(batch_size, MAX_ROWS_PER_FORWARD)
    max_rows = batch_size
    # Packing counts trees separately from expanded option rows.
    if packed:
        max_rows = max(1, len(rows)) if cuda else MAX_ROWS_PER_FORWARD
    elif adapter.max_rows is not None:
        max_rows = min(max_rows, adapter.max_rows)
    if cfg.max_rows is not None:
        max_rows = min(max_rows, cfg.max_rows)
    storage = dev if cfg.residency == "device" else torch.device("cpu")
    expanded_limit = cfg.max_rows
    if not cuda:
        expanded_limit = min(expanded_limit or MAX_ROWS_PER_FORWARD, MAX_ROWS_PER_FORWARD)
    batches, planned_rows = _prepare_batches(
        rows, strategy=cfg.strategy, grouped=cfg.routing == "by_question_type",
        max_rows=max_rows, max_context=ctx,
        max_width=packed_width, pad_token_id=pad, scoring=cfg.scoring,
        max_batch_tokens=tokens, batch_size=batch_size, input_limits=limits,
        max_questions=cfg.max_questions_per_forward,
        share=cfg.share_prefix, omit_suffix=cfg.omit_suffix, expanded_limit=expanded_limit)
    layout = hashlib.sha256() if cfg.device_mesh.tp is not None else None
    providers = {cfg.attention_backend: monitor.attention}
    forwards, choices, lm_parts = [], [], []
    expected = sum(r.score_end - r.score_start for r in (_crop_row(row, ctx) for row in rows))
    events = 0
    for batch in batches:
        mapping = _score_mapping(batch)
        if mapping is None:
            continue
        keys, targets, slices = mapping
        ids = batch.input_ids.reshape(-1, batch.input_ids.shape[-1]).long()
        B, W = ids.shape
        pos = batch.positions.reshape(B, W).long()
        packed_batch = isinstance(batch, PackedBatch)
        segments = batch.segments if packed_batch else None
        adapter.check_batch(ids, pos, segments)
        if int(keys.min()) < 0 or int(keys.max()) >= ids.numel():
            raise EvaluatorError("predictor outside the prepared batch")
        unique, inverse = torch.unique(keys, return_inverse=True)
        pairs = _as_pairs(torch.stack((inverse, targets), dim=1), len(unique), head, name="question events")
        if int(ids.min()) < 0 or int(ids.max()) >= head.vocab_size:
            raise EvaluatorError("input token outside the valid vocabulary")
        plan = _plan_scores(batch, pairs, slices, planned_rows, cfg.scoring, cfg.max_predictor_states,
                            storage, monitor.scoring, head.vocab_size, adapter.vocab_range)
        choices.extend(batch.row_meta[r] for step in plan.passes for r in step.rows)
        lm_parts.extend(plan.lm_parts)
        events += sum(len(step.pairs) for step in plan.passes)
        if plan.lm_pairs is not None:
            events += len(plan.lm_pairs)

        name = "native" if cfg.routing == "by_question_type" and not packed_batch else cfg.attention_backend
        if cfg.routing == "adaptive":
            if not ((segments[:, 3] >= 0) & (segments[:, 1] > segments[:, 0])).any():
                name = "fa3-varlen" if name == "direct-fa3" else "fa4-varlen"
        if name not in providers:
            providers[name] = get_attention_backend(name, device=dev, dtype=adapter.compute_dtype)
        provider = providers[name]
        if name in HOPPER_BACKENDS:
            op = provider.bind(batch, adapter, cfg.direct_schedule or "one 128")
        else:
            op = provider.op_for_batch(segments=segments,
                                       positions=batch.positions.reshape(-1), n_rows=B, row_width=W, device=dev)
        if packed_batch and not callable(op):
            raise EvaluatorError(f"{name} did not bind an attention operation for packed inputs")
        if layout is not None:
            # Hash actual CPU inputs before transfer, including branch isolation and route.
            layout.update(repr((name, ids.shape, batch.row_map)).encode())
            if adapter.vocab_range is not None:
                layout.update(repr((cfg.max_predictor_states, slices,
                                    [(p.mode, p.rows) for p in plan.passes])).encode())
                layout.update(unique.contiguous().numpy())
                layout.update(pairs.contiguous().numpy())
            for tensor in (ids, pos, segments):
                if tensor is not None:
                    layout.update(tensor.contiguous().numpy())
        forwards.append(_Forward(ids.to(storage), pos.to(storage), pos, segments, op, unique.to(storage), plan))
    if events != expected:
        raise EvaluatorError(f"planned {events} scoring events, expected {expected}")
    return batches, forwards, choices, lm_parts, layout and layout.digest()


def _identity(monitor, ds, supplied, order, table, config, sidecar):
    cfg, adapter = monitor.config, monitor.adapter
    # Caller-owned tensors may have been edited after file validation.
    source = (ds.content_digest(), ds.kinds, ds.task_types) if supplied else ds.file_sha256()
    semantics = (source, order, config, table, sidecar and sidecar.content_sha256,
                 cfg.stratified_cap, cfg.seed, cfg.alpha, cfg.strict, monitor.context,
                 cfg.strategy, cfg.routing, cfg.share_prefix, cfg.omit_suffix, cfg.direct_schedule,
                 cfg.scoring, monitor.attention.name, tuple(b.name for b in monitor.scoring),
                 adapter.capabilities, adapter.compute_dtype, adapter.vocab_size, D.get_pad_token_id(monitor.tokenizer))
    return hashlib.sha256(repr(semantics).encode()).digest()


def _automatic_attention(monitor):
    device = monitor.device
    if device.type == "mps":
        return {"attention_backend": "metal"}
    if device.type != "cuda":
        return {}
    if torch.cuda.get_device_capability(device) != (9, 0):
        if monitor.config.device_mesh.distributed:
            raise UnsupportedBackendError("FA4 requires SM90 on every rank")
        return {}
    config = getattr(monitor.adapter.model, "config", None)
    dim = getattr(config, "head_dim", None) or getattr(config, "d_head", None)
    heads = getattr(config, "num_attention_heads", None) or getattr(config, "n_heads", None)
    if dim is None and heads:
        dim = monitor.adapter.lm_head.weight.shape[1] // heads
    if dim != 128:
        raise UnsupportedBackendError("native FA4 varlen requires head dimension 128")
    return {"attention_backend": "fa4-varlen-sparse", "routing": "adaptive"}


def _setup(monitor, dataset, options, auto_attention=False):
    mesh = monitor.config.device_mesh
    with mesh.check(auto_attention=auto_attention):
        if "device_mesh" in options:
            raise EvaluatorError("supply device_mesh when constructing FlashCoreEval")
        if auto_attention:
            if "attention_backend" in options or "routing" in options:
                raise TypeError("prepare_eval chooses attention automatically. Set attention_backend "
                                "and routing in the benchmark runner only.")
            if options.get("strategy", "auto") == "auto" and monitor.config.strategy == "combined":
                options = {**options, **_automatic_attention(monitor)}
        if options:
            cfg = replace(monitor.requested, **options)
            monitor = copy(monitor)
            try:
                monitor._configure(monitor.adapter, monitor.tokenizer, cfg)
            except UnsupportedModelError as exc:
                if not auto_attention or "attention_backend" not in options:
                    raise
                raise UnsupportedBackendError(str(exc)) from exc
            mesh = cfg.device_mesh
        cfg, adapter, tokenizer = monitor.config, monitor.adapter, monitor.tokenizer
        ctx = monitor.context
        if dataset is None:
            dataset = D.stock_artifact(cfg.tasks, cfg.max_per_task)
        if cfg.max_per_task is not None:
            if isinstance(dataset, PreparedDataset) and not dataset.config:
                raise EvaluatorError("unverified prepared config. Load a stock render via load_prepared")
            if isinstance(dataset, D.ArtifactRef):
                dataset = dataset.root
            elif isinstance(dataset, (tuple, list)) and len(dataset) == 2:
                dataset = dataset[0]
        ds, config, warnings, source_root = _load_dataset(
            dataset, tokenizer, cfg.max_per_task, ctx, cfg.strict
        )
        sidecar, stratified_proto, selected_order = _load_sidecar(cfg, ds, config, source_root)

        question_tasks = _question_coverage(ds, cfg.strict)

        if cfg.tasks != D.CORE_TASKS:
            if sidecar is not None:
                raise EvaluatorError("stratified selection requires the complete artifact")
            missing = set(cfg.tasks) - set(question_tasks.values())
            if missing:
                raise EvaluatorError(f"requested tasks missing from dataset: {sorted(missing)}")
            question_tasks = {q: task for q, task in question_tasks.items() if task in cfg.tasks}

        order, rows = _select_rows(cfg, ds, question_tasks, selected_order)
        table = [t for t in ds.task_table if cfg.tasks == D.CORE_TASKS or t["task"] in cfg.tasks]
        scoring = monitor.scoring
        head = _native_head(adapter, adapter.compute_dtype, scoring, cfg.scoring, mesh)
        identity = None
        if mesh.distributed:
            identity = _identity(monitor, ds, isinstance(dataset, PreparedDataset), order, table, config, sidecar)
    with mesh.check(auto_attention=auto_attention):
        batches, forwards, choices, lm_parts, layout = _bind_plan(monitor, rows, head)
    with mesh.check():
        coverage = _prepare_coverage(order, question_tasks, batches, choices, lm_parts, table, sidecar,
                                     stratified_proto, config, warnings, cfg, monitor.device, identity, layout,
                                     adapter.vocab_range, adapter.vocab_size)
    live = copy(adapter)
    live.tokenizer = None
    return _PreparedEvaluation(
        live, monitor.device, adapter.compute_dtype, adapter.vocab_size, scoring, copy(cfg),
        monitor.attention, cfg.strategy == "combined" or cfg.scoring == "exact", forwards, coverage, mesh,
    )
