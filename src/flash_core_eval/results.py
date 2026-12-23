"""Ordered decisions, coverage and task scores."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import torch
import torch.distributed as dist

from . import data as D
from .sampling import StratifiedReport, _finalize_stratified_report, weighted_core_alpha


class EvaluatorError(ValueError):
    """Evaluator input violates the C7 contract."""


def _gather(value, group):
    if group is None:
        return [value]
    parts = [None] * dist.get_world_size(group)
    dist.all_gather_object(parts, value, group=group)
    return parts


def _validate_vocab_ranges(ranges, vocab_size):
    if all(span is None for span in ranges):
        return
    if None in ranges:
        raise EvaluatorError("inconsistent TP vocabulary ownership")
    cursor = 0
    for start, stop in sorted(ranges):
        if start != cursor or stop <= start:
            raise EvaluatorError("overlapping or missing TP vocabulary rows")
        cursor = stop
    if cursor != vocab_size:
        raise EvaluatorError("TP ownership must cover the entire vocabulary")


@dataclass
class TaskAggregate:
    """Per-task aggregate from ACTUAL evaluated questions of this result."""

    task: str
    kind: str
    n_evaluated: int    # denominator: questions actually scored
    n_correct: int      # numerator: questions answered correctly
    a_t: float          # accuracy = n_correct / n_evaluated (nan if none)
    b_t: float          # stock random baseline from the manifest (fraction)
    c_t: float          # centered score (a_t - b_t) / (1 - b_t)
    N_t: int = 0        # full population from the manifest (informational)
    n_selected: int = 0  # config selection size from the manifest


@dataclass
class ExecutionCounts:
    """Coverage of the selected workload."""

    questions_correct: int
    questions_evaluated: int
    questions_skipped: int
    cropped_rows: int


@dataclass
class EvalResult:
    """Individual fields are omitted when return_details=False."""

    core: float | None
    subset_score: float | None
    per_task: dict[str, TaskAggregate]
    counts: ExecutionCounts
    config: str
    selection: str
    warnings: list[str]
    weighted: dict | None
    stratified: StratifiedReport | None
    decisions: dict[str, tuple[int, bool]] | None = None
    predictions: dict[str, list[int]] | None = None
    skipped: list[dict] | None = None
    cropped: list[dict] | None = None

    def print_summary(self):
        """Print host aggregates without executing the model."""
        import math
        if not getattr(self, "_reporting_rank", True):
            return
        def number(value, percent=False):
            if value is None or not math.isfinite(value):
                return "—"
            return f"{value:.2%}" if percent else f"{value:.4f}"
        width = max([4, *(len(t.task) for t in self.per_task.values())])
        print(f"{'Task':<{width}}  {'Type':<8} {'Correct':>7} {'Evaluated':>9} {'Accuracy':>9} {'Centered':>9}")
        for task in self.per_task.values():
            print(f"{task.task:<{width}}  {task.kind:<8} {task.n_correct:>7} {task.n_evaluated:>9} "
                  f"{number(task.a_t, True):>9} {number(task.c_t):>9}")
        counts = self.counts
        selected = counts.questions_evaluated + counts.questions_skipped
        coverage = counts.questions_evaluated / selected if selected else None
        print(f"Coverage {number(coverage, True)} ({counts.questions_evaluated}/{selected})")
        print(f"Correct {counts.questions_correct}  Evaluated {counts.questions_evaluated}  "
              f"Skipped {counts.questions_skipped}  Cropped rows {counts.cropped_rows}")
        label = "CORE" if self.core is not None else "Subset"
        print(f"{label} {number(self.aggregate)}")
        if self.weighted:
            print(f"Weighted {number(self.weighted.get('C_alpha'))}")
        if self.stratified:
            print(f"Stratified {number(self.stratified.c_alpha)}")

    @property
    def aggregate(self):
        """Mean centered score for comparisons over the same selected tasks."""
        return self.core if self.core is not None else self.subset_score

    def core_at_alpha(self, alpha: float) -> float:
        """Recompute the opt-in weighted CORE ``C_alpha`` for another alpha from
        this result's per-task aggregates — pure post-processing, NO inference
        (no extra forward).  ``alpha=0`` == the equal-task aggregate."""
        c, _w = weighted_core_alpha(self.per_task, alpha)
        return c


def _centered(a_t: float, b_t: float) -> float:
    denom = 1.0 - b_t
    if denom == 0.0:
        return float("nan")
    return (a_t - b_t) / denom


def _task_aggregate(task, kind, n_eval, n_correct, b_t, N_t, n_selected) -> TaskAggregate:
    """Finalize task counts."""
    a_t = n_correct / n_eval if n_eval else float("nan")
    return TaskAggregate(
        task=task, kind=kind, n_evaluated=n_eval, n_correct=n_correct,
        a_t=a_t, b_t=b_t, c_t=_centered(a_t, b_t) if n_eval else float("nan"),
        N_t=N_t, n_selected=n_selected,
    )


@dataclass(slots=True)
class _Coverage:
    question_ids: tuple
    gold: torch.Tensor
    choice_rows: torch.Tensor
    options: torch.Tensor
    lm_rows: torch.Tensor
    lm_parts: list
    positions: torch.Tensor | None
    token_offset: int
    token_count: int
    skipped: tuple
    cropped: list
    slots: dict
    slot_ids: torch.Tensor
    denominators: Counter
    selected: Counter
    task_info: dict
    sidecar: D.RankSidecar | None
    proto: dict | None
    config: str
    selection: str
    warnings: list
    alpha: float | None


def _prepare_coverage(order, question_tasks, batches, choices, lm_parts, table, sidecar, proto,
                      config, warnings, cfg, device, identity, layout, vocab_range, vocab_size):
    """Fix question order, scoring indices and task/stratum denominators once."""
    metadata = {}
    skipped = set()
    cropped = []
    for bi, batch in enumerate(batches):
        for r, m in enumerate(batch.row_meta):
            metadata[m.question_id] = m
            if m.score_end <= m.score_start:
                skipped.add(m.question_id)
            if m.cropped:
                cropped.append((m, bi, r, batch.input_ids.shape[-1]))
    mesh = cfg.device_mesh
    local = order[mesh.rank::mesh.size]
    assigned = set(local)
    kinds = {m.task: m.kind for m in metadata.values()}
    local_lm = lm_parts
    token_offset = token_count = 0
    if mesh.distributed:
        peers = _gather((identity, layout, vocab_range), mesh.tp)
        parts = _gather((mesh.rank, identity, skipped, cropped, kinds, lm_parts), mesh.dp)
        if any(peer[:2] != (identity, layout) for peer in peers) or any(p[1] != identity for p in parts):
            raise EvaluatorError("inconsistent workload or TP execution layout")
        _validate_vocab_ranges([span for _, _, span in peers], vocab_size)
        lm_parts, cropped = [], []
        for rank, _, skips, crops, types, spans in sorted(parts):
            skipped.update(skips)
            cropped.extend(crops)
            kinds.update(types)
            if rank == mesh.rank:
                token_offset = token_count
            token_count += sum(b - a for _, a, b in spans)
            lm_parts.extend(spans)

    scored = {m.question_id for m in choices} | {q for q, _, _ in local_lm}
    if scored | (skipped & assigned) != assigned or metadata.keys() != assigned:
        raise EvaluatorError("evaluated and skipped question coverage does not match selection")
    global_ids = tuple(q for q in order if q not in skipped)
    ids = tuple(q for q in local if q not in skipped)
    index = {q: i for i, q in enumerate(ids)}
    if len(set(order)) != len(order):
        raise EvaluatorError("duplicate selected question")
    # A partially cropped question may still have scored options. Discard its slot.
    choice_rows = [index.get(m.question_id, len(ids)) for m in choices]
    lm_rows = [index.get(q, len(ids)) for q, a, b in local_lm for _ in range(b - a)]
    gold = [metadata[q].gold if metadata[q].kind != "lm" else -1 for q in ids]

    def group(q):
        task = question_tasks[q]
        return task, sidecar.by_task[task][q][0] if sidecar else None

    selected = Counter(map(group, order))
    slots = {key: i for i, key in enumerate(selected)}
    denominators = Counter(map(group, global_ids))
    evaluated = Counter(question_tasks[q] for q in global_ids)
    entries = {str(t["task"]): t for t in table}
    task_info = {}
    for task in dict.fromkeys((*entries, *evaluated)):
        if task not in entries:
            if cfg.strict:
                raise EvaluatorError(f"task {task!r} has no manifest entry")
            warnings.append(f"task {task!r} missing from manifest task table; b_t=0 assumed")
        t = entries.get(task, {})
        task_info[task] = dict(kind=str(t.get("type", kinds.get(task, ""))),
                               b_t=float(t.get("random_baseline", 0.0)), N_t=int(t.get("N_t", 0)),
                               n_selected=int(t.get("n_selected", evaluated[task])), n_eval=evaluated[task])

    def indices(values):
        return torch.tensor(values, dtype=torch.long, device=device)

    return _Coverage(
        question_ids=global_ids, gold=indices(gold), choice_rows=indices(choice_rows),
        options=torch.tensor([m.option for m in choices], dtype=torch.float32, device=device),
        lm_rows=indices(lm_rows), lm_parts=lm_parts,
        positions=indices([i for i, q in enumerate(global_ids) if q in index]) if mesh.dp is not None else None,
        token_offset=token_offset, token_count=token_count,
        skipped=tuple((q, question_tasks[q]) for q in sorted(skipped)), cropped=cropped,
        slots=slots, slot_ids=indices([slots[group(q)] for q in ids]),
        denominators=denominators, selected=selected, task_info=task_info, sidecar=sidecar, proto=proto,
        config=config, selection="stratified" if sidecar else "seeded" if cfg.seed is not None else "stock",
        warnings=warnings, alpha=cfg.alpha,
    )


def _decide(scorer, coverage):
    """Resolve all option ties and greedy matches on device in selection order."""
    n = len(coverage.gold)
    device = coverage.gold.device
    valid = torch.stack(scorer.valid).all() if scorer.valid else torch.ones((), dtype=torch.bool, device=device)
    winners = coverage.options.new_full((n + 1,), float("inf"))
    if len(coverage.choice_rows):
        scores = torch.cat(scorer.means)
        rows = coverage.choice_rows
        if scores.shape != rows.shape:
            raise EvaluatorError("option coverage differs from prepared workload")
        valid = valid & scores.isfinite().all()
        best = scores.new_full((n + 1,), float("inf"))
        best.scatter_reduce_(0, rows, scores, reduce="amin")
        # Lowest option ID wins exact ties, even when physical rows were reordered.
        tied = coverage.options.masked_fill(scores != best[rows], float("inf"))
        winners.scatter_reduce_(0, rows, tied, reduce="amin")
    winners = winners[:n]
    winners = winners.masked_fill_(winners.isinf(), -1).long()
    correct = winners == coverage.gold
    if len(coverage.lm_rows):
        matches = torch.cat(scorer.matches)
        if matches.shape != coverage.lm_rows.shape:
            raise EvaluatorError("greedy token coverage differs from prepared workload")
        misses = torch.zeros(n + 1, dtype=torch.int32, device=device)
        misses.index_add_(0, coverage.lm_rows, (~matches).int())
        correct &= misses[:n] == 0
    return winners, correct, valid


def _aggregate_counts(values, coverage):
    totals = Counter()
    strata = {}
    for key, value in zip(coverage.slots, values, strict=True):
        task, h = key
        totals[task] += value
        if h is not None:
            selected = coverage.selected[key]
            evaluated = coverage.denominators[key]
            strata.setdefault(task, {})[h] = dict(n_selected=selected, n_evaluated=evaluated,
                                                  n_correct=value, n_skipped=selected - evaluated)
    per_task = {task: _task_aggregate(task, n_correct=totals[task], **info)
                for task, info in coverage.task_info.items() if info["n_eval"]}
    score = sum(t.c_t for t in per_task.values()) / len(per_task) if per_task else float("nan")
    complete = (per_task.keys() == set(D.CORE_TASKS) and not coverage.skipped
                and coverage.selection != "stratified" and not coverage.config.startswith("nested-")
                and all(t.n_evaluated == t.n_selected > 0 for t in per_task.values()))
    warnings = list(coverage.warnings)
    alpha = coverage.alpha
    stratified = weighted = None
    if coverage.sidecar is not None:
        stratified = _finalize_stratified_report(coverage.sidecar, strata, coverage.task_info,
                                                 alpha=alpha or 0.0, proto=coverage.proto)
        warnings.extend(stratified.warnings)
    if alpha is not None:
        c_alpha, weights = weighted_core_alpha(per_task, alpha)
        weighted = dict(alpha=alpha, C_alpha=c_alpha, weights=weights,
                        label=f"C_alpha(alpha={alpha}) over evaluated tasks with manifest N_t weights, reported separately")
    return EvalResult(
        core=score if complete else None, subset_score=None if complete else score, per_task=per_task,
        counts=ExecutionCounts(sum(values), len(coverage.question_ids), len(coverage.skipped), len(coverage.cropped)),
        config=coverage.config, selection=coverage.selection, warnings=warnings,
        weighted=weighted, stratified=stratified,
    )


def _full_evidence(coverage, winners, correct, tokens):
    """Each replica fills disjoint decision positions and one greedy token span."""
    greedy = torch.cat(tokens) if tokens else winners[:0]
    if len(greedy) != len(coverage.lm_rows):
        raise EvaluatorError("greedy prediction coverage mismatch")
    if coverage.positions is None:
        return torch.cat((winners, correct, greedy))
    n = len(coverage.question_ids)
    data = winners.new_zeros(2 * n + coverage.token_count)
    data[:n][coverage.positions] = winners
    data[n:2 * n][coverage.positions] = correct.long()
    start = 2 * n + coverage.token_offset
    data[start:start + len(greedy)] = greedy
    return data


def _individual_results(result, coverage, evidence):
    ids = coverage.question_ids
    n = len(ids)
    data = evidence.tolist()
    result.decisions = {q: (data[i], bool(data[n + i])) for i, q in enumerate(ids)}
    greedy = data[2 * n:]
    predictions = {}
    start = 0
    for q, a, b in coverage.lm_parts:
        end = start + b - a
        if q in result.decisions:
            predictions.setdefault(q, []).extend(greedy[start:end])
        start = end
    result.predictions = {q: predictions[q] for q in ids if q in predictions}
    result.skipped = [dict(question_id=q, task=task, reason="unscorable: empty scored span after crop")
                      for q, task in coverage.skipped]
    result.cropped = [dict(question_id=m.question_id, option=m.option, task=m.task,
                           original_length=m.original_length, batch=bi, row=r, padded_width=width)
                      for m, bi, r, width in coverage.cropped]
