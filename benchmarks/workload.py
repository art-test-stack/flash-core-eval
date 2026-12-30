"""Select whole questions without re-rendering their few-shot examples."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import zip_longest
import json

from flash_core_eval.data import PreparedData, PreparedDataset, seeded_order


def _groups(dataset):
    groups = defaultdict(list)
    for i, q in enumerate(dataset.question_ids):
        groups[q].append(i)
    return groups


def select(dataset, questions, *, seed=7):
    """CLI samples use the same intact, uncropped population as the full comparison."""
    groups = _groups(dataset)
    eligible = {q: dataset.tasks[indices[0]] for q, indices in groups.items()
                if all(not dataset.cropped[i] and dataset.score_start[i] < dataset.score_end[i]
                       for i in indices)}
    order = seeded_order(eligible, seed)
    if questions != "all":
        by_task = defaultdict(list)
        for q in order:
            by_task[eligible[q]].append(q)
        order = [q for group in zip_longest(*by_task.values()) for q in group if q is not None][:questions]
        if len(order) != questions:
            raise ValueError("insufficient eligible questions")
    if not order:
        raise ValueError("no eligible questions")
    return _view(dataset, groups, order)


def scorable(dataset, context):
    """Keep whole questions with intact targets after preparation at model capacity."""
    counts = Counter(dict(zip(dataset.question_ids, dataset.tasks, strict=True)).values())
    if not counts or counts != {t["task"]: t["n_selected"] for t in dataset.task_table}:
        raise ValueError("question coverage differs from the prepared manifest")
    lengths = dataset.row_lengths()
    start, end = dataset.score_start, dataset.score_end
    if (start < 1).any() or (end < start).any() or (end > lengths).any() or (lengths > context).any():
        raise ValueError("invalid scoring span or row length")
    cropped = dataset.cropped.bool()
    if cropped.any() and (dataset.preparation_max_context != context or (lengths[cropped] != context).any()):
        raise ValueError("cropped rows must match the model's preparation context")
    excluded = {dataset.question_ids[i] for i in (start == end).nonzero().flatten().tolist()}
    if not excluded:
        return dataset, []
    groups = {q: rows for q, rows in _groups(dataset).items() if q not in excluded}
    if {dataset.tasks[rows[0]] for rows in groups.values()} != set(dataset.tasks):
        raise ValueError("no scorable questions left for a task")
    return _view(dataset, groups, list(groups)), sorted(excluded)


def warmup(dataset):
    """One complete question per task from the same prepared render."""
    groups = _groups(dataset)
    first = {}
    for q, rows in groups.items():
        first.setdefault(dataset.tasks[rows[0]], q)
    return _view(dataset, groups, list(first.values())) if len(first) < len(groups) else dataset


def _view(dataset, groups, order):
    data = PreparedData(strings=list(dataset.strings))
    for q in order:
        for i in groups[q]:
            row = dataset.row(i)
            data.token_ids.extend(row.token_ids)
            data.row_offsets.append(len(data.token_ids))
            data.question_ids.append(q)
            data.tasks.append(row.task)
            data.kinds.append(row.kind)
            data.options.append(row.option)
            for name in ("qid_idx", "task_idx", "score_start", "score_end", "gold", "cropped"):
                getattr(data, name).append(int(getattr(dataset, name)[i]))
    view = PreparedDataset(data, task_types=dataset.task_types, source=dataset.source)
    for name in ("preparation_encoding_fingerprint", "preparation_bos_token_id", "preparation_max_context",
                 "manifest_fingerprint", "manifest_content_sha256"):
        setattr(view, name, getattr(dataset, name))
    counts = Counter(dataset.tasks[groups[q][0]] for q in order)
    view.task_table = [dict(t, n_selected=counts[t["task"]]) for t in dataset.task_table if counts[t["task"]]]
    view.config = "nested-" + sha256(json.dumps(order).encode()).hexdigest()
    return view
