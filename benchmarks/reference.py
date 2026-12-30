"""Independent full-vocabulary reference over already prepared CORE rows."""

from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from flash_core_eval.data import get_pad_token_id
from flash_core_eval.model import HFBackend
from flash_core_eval.results import EvaluatorError, TaskAggregate
from benchmarks.metrics import Evidence, QuestionAudit
from flash_core_eval.layout import MAX_LOGICAL_CONTEXT, MAX_ROWS_PER_FORWARD


def _reference_rows(rows, context):
    """Independent left crop; losing the first predictor empties the whole span."""
    result = []
    for row in rows:
        shift = max(0, len(row.token_ids) - context)
        start, end = row.score_start - shift, row.score_end - shift
        if start < 1:
            start = end = 1
        result.append(SimpleNamespace(question_id=row.question_id, option=row.option,
            kind=row.kind, gold=row.gold, task=row.task,
            token_ids=tuple(row.token_ids[shift:]), score_start=start,
            score_end=end,
            original_length=len(row.token_ids), cropped=row.cropped or bool(shift)))
    return result


def _ordinary(rows, pad, width=None):
    width = max(len(row.token_ids) for row in rows) if width is None else width
    ids = torch.full((len(rows), width), pad, dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(rows):
        if len(row.token_ids) > width:
            raise EvaluatorError("native reference row exceeds observed width")
        ids[i, :len(row.token_ids)] = torch.tensor(row.token_ids)
        mask[i, :len(row.token_ids)] = True
    return SimpleNamespace(input_ids=ids, attention_mask=mask,
        positions=torch.arange(width).repeat(len(rows), 1), row_meta=rows,
        width=width, n_rows=len(rows), logical_tokens=int(mask.sum()))


def _matched_batches(dataset, geometry, packed, context, max_rows, pad):
    if geometry is None:
        raise EvaluatorError("missing observed native reference geometry")
    canonical = {(r.question_id, r.option): r for r in _reference_rows(dataset.rows(), context)}
    seen = []
    for shape in geometry:
        members, width = shape["rows"], shape["width"]
        if not members or len(members) > max_rows or not 1 <= width <= context:
            raise EvaluatorError("invalid observed native reference geometry")
        try:
            rows = [canonical[key] for key in members]
        except KeyError as exc:
            raise EvaluatorError("unknown observed native reference row") from exc
        seen.extend(members)
        if not packed:
            yield _ordinary(rows, pad, width)
            continue
        segments = shape["segments"]
        row_segments = shape["row_segments"]
        if len(row_segments) != len(rows) or len(set(row_segments)) != len(rows):
            raise EvaluatorError("invalid native reference row-to-branch membership")
        root_width = segments[0][1] if segments and 0 not in row_segments else 0
        ids, positions = [None] * width, [None] * width
        occupancy = set()
        for row, ordinal in zip(rows, row_segments):
            if not 0 <= ordinal < len(segments):
                raise EvaluatorError("invalid native reference branch ordinal")
            start, end, prefix = segments[ordinal]
            if (not 0 <= prefix <= start <= end <= width or
                    (prefix and prefix != root_width) or
                    end - start + prefix != len(row.token_ids)):
                raise EvaluatorError("invalid native reference branch extent")
            path = list(range(prefix)) + list(range(start, end))
            for logical, physical in enumerate(path):
                value = row.token_ids[logical]
                if ids[physical] is not None and (ids[physical], positions[physical]) != (value, logical):
                    raise EvaluatorError("incompatible native reference shared prefix")
                ids[physical], positions[physical] = value, logical
            occupancy.add(ordinal)
            row.segment = ordinal
        # Branches must partition physical storage, with at most one shared root.
        expected = 0
        for ordinal, (start, end, prefix) in enumerate(segments):
            if start != expected or not start <= end <= width:
                raise EvaluatorError("invalid native reference segment partition")
            if ordinal not in occupancy and (ordinal != 0 or start != 0 or prefix != 0):
                raise EvaluatorError("unowned native reference segment")
            expected = end
        if expected != width or any(value is None for value in ids):
            raise EvaluatorError("incomplete native reference branch occupancy")
        yield SimpleNamespace(input_ids=torch.tensor(ids), positions=torch.tensor(positions),
            segments=torch.tensor(segments), row_meta=rows)
    if len(seen) != len(set(seen)) or set(seen) != set(canonical):
        raise EvaluatorError("incomplete or duplicate native reference membership")


def diagnostic_scores(logits, targets, adapter, group, *, greedy=False):
    """Independent full-vocabulary check over native output, outside timing."""
    if adapter.vocab_range is None:
        logits = logits[:, :adapter.vocab_size]
        return F.cross_entropy(logits, targets, reduction="none"), logits.argmax(-1) if greedy else None

    # Combine local log normalizers independently of production's shifted sums.
    start, stop = adapter.vocab_range
    logits = logits[:, :stop-start]
    local = targets - start
    target = logits.gather(1, local.clamp(0, stop-start-1)[:, None]).squeeze(1)
    target = target.masked_fill((targets < start) | (targets >= stop), 0)
    peak, ids = logits.max(-1)
    summary = torch.stack((logits.logsumexp(-1), target, peak))
    parts = [torch.empty_like(summary) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, summary, group=group)
    lse, owned, peaks = torch.stack(parts, dim=1)
    if greedy:
        ids = (ids + start).masked_fill(peak != peaks.amax(0), adapter.vocab_size)
        dist.all_reduce(ids, op=dist.ReduceOp.MIN, group=group)
    return lse.logsumexp(0) - owned.sum(0), ids if greedy else None


def native_logits(adapter, ids):
    """Run the original tensor-returning decoder, including its vocabulary head."""
    model = adapter.model
    if adapter.capabilities.attn_layout == "THD" and hasattr(model, "_get_attention_metadata"):
        # TorchTitan uses flattened tokens. Restart positions and attention at each row.
        positions = torch.arange(ids.size(1), device=ids.device).repeat(ids.size(0))
        metadata = model._get_attention_metadata(positions)
        logits = model(ids.flatten(), positions=positions, attention_metadata=metadata).unflatten(0, ids.shape)
    else:
        logits = model(ids)
    if not isinstance(logits, torch.Tensor) or logits.shape != (*ids.shape, adapter.vocab_size):
        raise EvaluatorError("unexpected native logits shape")
    return logits


def native_reference(adapter, dataset, *, max_rows=4, max_context=258, audit=False, tp_group=None):
    """Use native full forwards and CE, retaining vocabulary logits for one batch.

    Questions retain prepared order. Options may span ordinary microbatches, and
    one unscorable option excludes its whole question from the denominator.
    """
    model, device = adapter.model, adapter.device
    from benchmarks.gptlab import GPTLabBackend
    gptlab = isinstance(adapter.backend, GPTLabBackend)
    hf = isinstance(adapter.backend, HFBackend)
    if min(max_rows, max_context) < 1 or (device.type != "cuda" and (max_rows > MAX_ROWS_PER_FORWARD or max_context > MAX_LOGICAL_CONTEXT)):
        raise EvaluatorError("native reference row/context budget exceeds supported bounds")
    context = min(max_context, int(adapter.capabilities.max_context))
    max_rows = min(max_rows, adapter.max_rows or max_rows)
    pad_token_id = get_pad_token_id(adapter.tokenizer)
    groups = {}
    for row in dataset.rows():
        groups.setdefault(row.question_id, []).append(row)
    offset = 0
    outcomes, skipped, cropped = {}, [], []
    records = [] if audit else None
    with adapter.eval_mode(), torch.no_grad():
        for question_id, rows in groups.items():
            batches, pending = [], []
            for row in _reference_rows(rows, context):
                if pending and (len(pending) == max_rows or
                                sum(len(r.token_ids) for r in pending) + len(row.token_ids) > 1024):
                    batches.append(_ordinary(pending, pad_token_id))
                    pending = []
                pending.append(row)
            if pending:
                batches.append(_ordinary(pending, pad_token_id))
            unscorable = False
            for bi, batch in enumerate(batches, offset):
                for r, meta in enumerate(batch.row_meta):
                    unscorable |= meta.score_start == meta.score_end
                    if meta.cropped:
                        cropped.append(dict(question_id=question_id, option=meta.option,
                            task=meta.task, original_length=meta.original_length,
                            batch=bi, row=r, padded_width=batch.width))
            first = rows[0]
            start_batch = offset
            offset += len(batches)
            if unscorable:
                skipped.append(dict(question_id=question_id, task=first.task,
                                    reason="unscorable: empty scored span after crop"))
                continue
            scores, spans, tokens, flags, traces, options = [], [], [], [], [], []
            event_nlls, greedy_tokens = [], []
            lm_correct = True
            for bi, batch in enumerate(batches, start_batch):
                ids = batch.input_ids.to(device=device, dtype=torch.long)
                if hf:
                    logits = model(input_ids=ids, attention_mask=batch.attention_mask.to(device),
                                   position_ids=batch.positions.to(device), use_cache=False, return_dict=True).logits
                elif gptlab:
                    logits = model(ids, labels=ids).logits
                else:
                    logits = native_logits(adapter, ids)
                logits = logits[..., :adapter.vocab_size]
                for r, meta in enumerate(batch.row_meta):
                    start, end = meta.score_start, meta.score_end
                    prediction_logits = logits[r, start - 1:end - 1].float()
                    targets = ids[r, start:end]
                    nll, greedy = diagnostic_scores(prediction_logits, targets, adapter, tp_group,
                                                    greedy=meta.kind == "lm")
                    if not torch.isfinite(nll).all():
                        raise EvaluatorError("nonfinite native reference token NLL")
                    scores.append(float(nll.mean()))
                    options.append(meta.option)
                    if meta.kind == "lm":
                        lm_correct &= bool((greedy == targets).all())
                        if audit:
                            greedy_tokens.extend(greedy.tolist())
                    if audit:
                        length = int(batch.attention_mask[r].sum())
                        tokens.append(batch.input_ids[r, :length].tolist())
                        spans.append((start, end))
                        flags.append(meta.cropped)
                        traces.append((bi, r))
                        event_nlls.extend(nll.tolist())
                    del prediction_logits, nll
                del logits
            winner = -1 if first.kind == "lm" else min(zip(scores, options))[1]
            correct = lm_correct if first.kind == "lm" else winner == first.gold
            outcomes[question_id] = (first.task, first.kind, first.gold, correct, winner)
            if audit:
                records.append(QuestionAudit(
                    question_id=question_id, task=first.task, kind=first.kind,
                    gold=first.gold, n_options=len(options), winner=winner, correct=correct,
                    option_scores=scores,
                    score_spans=spans, token_ids=tokens, cropped=flags,
                    batch_rows=traces, event_nlls=event_nlls, greedy_tokens=greedy_tokens,
                    option_ids=options))
    per_task = {}
    remaining = {outcome[0] for outcome in outcomes.values()}
    for entry in dataset.task_table or []:
        task = str(entry["task"])
        selected = [outcome for outcome in outcomes.values() if outcome[0] == task]
        if not selected:
            continue
        remaining.discard(task)
        correct = sum(bool(outcome[3]) for outcome in selected)
        accuracy, baseline = correct / len(selected), float(entry.get("random_baseline", 0.0))
        centered = (accuracy - baseline) / (1 - baseline) if baseline != 1 else float("nan")
        per_task[task] = TaskAggregate(task, str(entry.get("type", selected[0][1])),
            len(selected), correct, accuracy, baseline, centered,
            int(entry.get("N_t", 0)), int(entry.get("n_selected", len(selected))))
    if remaining:
        if dataset.task_table:
            raise EvaluatorError(
                f"prepared rows reference tasks missing from the manifest task table: {sorted(remaining)}")
        task = next(iter(remaining))
        raise EvaluatorError(f"task {task!r} has no manifest entry; cannot take its random baseline")
    return Evidence(per_task, dataset.config or "full", records,
                    {q: (outcome[4], outcome[3]) for q, outcome in outcomes.items()},
                    {a.question_id: a.greedy_tokens for a in records or () if a.kind == "lm"}, skipped, cropped)


def shape_matched_native_nll(adapter, dataset, result, *, max_rows, max_context, pad_token_id,
                             geometry, packed, flattened_oracle, tp_group=None):
    """Audit-only native full forwards at an evaluator arm's actual tensor shapes."""
    batches = _matched_batches(dataset, geometry, packed, max_context,
                               min(max_rows, adapter.max_rows or max_rows), pad_token_id)
    if packed and adapter.capabilities.sliding_window:
        raise EvaluatorError("shape-matched native packed reference does not support sliding-window visibility")
    evaluated = {record.question_id for record in result.audit or []}
    records = {}
    with adapter.eval_mode(), torch.no_grad():
        for batch in batches:
            if not any(meta.question_id in evaluated for meta in batch.row_meta):
                continue
            ids = batch.input_ids.to(device=adapter.device, dtype=torch.long)
            positions = batch.positions.to(device=adapter.device, dtype=torch.long)
            if packed:
                # Independently encode each branch's own causal path and shared prefix.
                width = int(batch.input_ids.numel())
                visibility = torch.zeros((width, width), dtype=torch.bool)
                for start, end, prefix in batch.segments.tolist():
                    visibility[start:end, start:end] = torch.ones(
                        (end - start, end - start), dtype=torch.bool).tril()
                    visibility[start:end, :prefix] = True
                mask = torch.zeros(visibility.shape, dtype=adapter.compute_dtype,
                                   device=adapter.device).masked_fill(~visibility.to(adapter.device), float("-inf"))
                mask = mask.unsqueeze(0).unsqueeze(0)
                ids, positions = ids.unsqueeze(0), positions.unsqueeze(0)
            else:
                mask = batch.attention_mask.to(adapter.device)
            flatten = flattened_oracle and ids.numel() <= min(max_context, adapter.capabilities.max_context)
            if flatten:
                rows, width = ids.shape
                block = torch.ones((width, width), device=ids.device, dtype=torch.bool).tril()
                visible = torch.block_diag(*([block] * rows))
                mask = torch.zeros_like(visible, dtype=adapter.compute_dtype).masked_fill(~visible, -torch.inf)
                mask = mask[None, None]
            logits = adapter.model(input_ids=ids.reshape(1, -1) if flatten else ids,
                                   position_ids=positions.reshape(1, -1) if flatten else positions,
                                   attention_mask=mask, use_cache=False, return_dict=True).logits[..., :adapter.vocab_size]
            if flatten:
                logits = logits.reshape(rows, width, -1)
            for row, meta in enumerate(batch.row_meta):
                if meta.question_id not in evaluated:
                    continue
                if packed:
                    start, _, prefix = batch.segments[meta.segment].tolist()
                    targets = [j if j < prefix else start + j - prefix
                               for j in range(meta.score_start, meta.score_end)]
                    predictors = [j if j < prefix else start + j - prefix
                                  for j in range(meta.score_start - 1, meta.score_end - 1)]
                    prediction = logits[0, predictors].float()
                    target = ids[0, targets]
                else:
                    prediction = logits[row, meta.score_start - 1:meta.score_end - 1].float()
                    target = ids[row, meta.score_start:meta.score_end]
                nll, _ = diagnostic_scores(prediction, target, adapter, tp_group)
                if nll.numel() == 0 or not torch.isfinite(nll).all():
                    raise EvaluatorError("empty or nonfinite shape-matched native token NLL")
                record = records.setdefault(meta.question_id, {"option_ids": [], "scores": [], "events": [],
                    "token_ids": [], "positions": [], "score_spans": []})
                if packed:
                    start, end, prefix = batch.segments[meta.segment].tolist()
                    path = list(range(prefix)) + list(range(start, end))
                    record["token_ids"].append(ids[0, path].tolist())
                    record["positions"].append(positions[0, path].tolist())
                else:
                    length = int(batch.attention_mask[row].sum())
                    record["token_ids"].append(ids[row, :length].tolist())
                    record["positions"].append(positions[row, :length].tolist())
                record["score_spans"].append((meta.score_start, meta.score_end))
                record["option_ids"].append(meta.option)
                record["scores"].append(float(nll.mean()))
                record["events"].extend(nll.tolist())
            del logits
    return records
