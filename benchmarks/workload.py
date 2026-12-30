"""Fixed studies over an already eligible, locally staged full-render artifact."""
from collections import Counter, defaultdict
from hashlib import sha256
import json

from flash_core_eval.data import PreparedData, PreparedDataset, seeded_order


def clearance(root, config, manifest, policy, exclusions):
    """Match an operator-approved manifest before looking at any question or demonstration."""
    import re
    hashes = dict(manifest=manifest, policy=policy, exclusions=exclusions)
    if any(not re.fullmatch("[0-9a-f]{64}", value) for value in hashes.values()):
        raise ValueError("clearance requires three SHA-256 digests")
    data = (root / "manifests" / f"{config}.json").read_bytes()
    if sha256(data).hexdigest() != manifest:
        raise ValueError("manifest differs from clearance")
    files = [f for f in json.loads(data)["files"] if f["path"].endswith(".parquet")]
    if not files or any(not re.fullmatch("[0-9a-f]{64}", f.get("sha256", ""))
                        or not (root / f["path"]).resolve().is_relative_to(root.resolve()) for f in files):
        raise ValueError("clearance requires hashed local shards")
    return hashes


def geometry(rows):
    if any(r.cropped or not r.scorable for r in rows):
        return set()
    first = rows[0]
    if first.kind == "lm":
        return {"lm"}
    if first.kind == "mc" and len(rows) == 1:
        return {"one-option"}
    lengths = [r.score_end - r.score_start for r in rows]
    labels = set()
    if max(lengths) == 1:
        contexts = {r.token_ids[:r.score_start] for r in rows}
        labels.add("collapsed" if len(contexts) == 1 else "distinct")
    elif min(lengths) > 1:
        labels.add("long")
    else:
        labels.add("mixed")
    if first.kind == "schema":
        from os.path import commonprefix
        prefix = len(commonprefix([r.token_ids for r in rows]))
        saving = prefix * (len(rows)-1) / sum(r.length for r in rows)
        labels = {"schema", "schema-low" if saving < .25 else "schema-high"}
    return labels


def select(dataset, *, seed, panel=None, questions=None, per_task=None, task=None):
    """Select complete groups. Never redraw demonstrations or infer permission from a panel name."""
    if dataset.config != "full":
        raise ValueError("nested studies require a frozen full render")
    if (questions is None) == (per_task is None):
        raise ValueError("specify either questions or per_task")
    limit = questions if questions is not None else per_task
    if limit != "all" and (type(limit) is not int or limit < 1):
        raise ValueError("question count must be positive")
    groups = defaultdict(list)
    for i, q in enumerate(dataset.question_ids):
        if task is None or dataset.tasks[i] == task:
            groups[q].append(i)
    eligible = {}
    for q, indices in groups.items():
        labels = geometry([dataset.row(i) for i in indices])
        if labels and (panel is None or panel in labels):
            eligible[q] = dataset.tasks[indices[0]]
    order = seeded_order(eligible, seed)
    if questions == "all":
        pass
    elif questions is not None:
        # Interleave tasks so a pooled prefix does not exhaust one task first.
        by_task = defaultdict(list)
        for q in order:
            by_task[eligible[q]].append(q)
        from itertools import zip_longest
        order = [q for group in zip_longest(*by_task.values()) for q in group if q is not None][:questions]
        if len(order) != questions:
            raise ValueError("insufficient eligible questions for this panel")
    else:
        ranks = Counter()
        selected = []
        for q in order:
            ranks[eligible[q]] += 1
            if ranks[eligible[q]] <= per_task:
                selected.append(q)
        order = selected
    if not order:
        raise ValueError("no eligible questions")
    return _view(dataset, groups, order)


def scorable(dataset, context):
    """Keep whole questions with intact targets after preparation at model capacity."""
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
    groups = defaultdict(list)
    for i, q in enumerate(dataset.question_ids):
        if q not in excluded:
            groups[q].append(i)
    if {dataset.tasks[rows[0]] for rows in groups.values()} != set(dataset.tasks):
        raise ValueError("no scorable questions left for a task")
    return _view(dataset, groups, list(groups)), sorted(excluded)


def warmup(dataset):
    """One complete question per task from the same prepared render."""
    groups, first = defaultdict(list), {}
    for i, (q, task) in enumerate(zip(dataset.question_ids, dataset.tasks)):
        groups[q].append(i)
        first.setdefault(task, q)
    if len(first) < len(groups):
        return _view(dataset, groups, list(first.values()))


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
