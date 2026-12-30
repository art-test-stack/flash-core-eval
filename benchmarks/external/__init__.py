"""Fixed token requests, native provider scoring and common CORE reporting."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import cache
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace
import math
import re

import torch

from flash_core_eval.data import get_bos_token_id, get_pad_token_id, seeded_order
from flash_core_eval.model import HFBackend
from flash_core_eval.results import TaskAggregate
from benchmarks.metrics import Evidence, QuestionAudit
from benchmarks.reference import native_logits


class ReplayModel(torch.nn.Module):
    """Expose native logits to providers that expect a Transformers model."""

    def __init__(self, adapter):
        super().__init__()
        from transformers import PretrainedConfig

        self.native = adapter.model
        self.adapter = adapter
        self.device = adapter.device
        self.config = PretrainedConfig(vocab_size=adapter.vocab_size, tie_word_embeddings=False)
        self.config.use_cache = False

    def tie_weights(self):
        # Harness must leave the existing weights and ties intact.
        pass

    def forward(self, input_ids, use_cache=False):
        return SimpleNamespace(logits=native_logits(self.adapter, input_ids))


def replay(adapter):
    if isinstance(adapter.backend, HFBackend):
        return adapter
    ids = SimpleNamespace(vocab_size=adapter.vocab_size, bos_token_id=get_bos_token_id(adapter.tokenizer),
                          pad_token_id=get_pad_token_id(adapter.tokenizer), chat_template=None)
    return SimpleNamespace(model=ReplayModel(adapter), tokenizer=ids, device=adapter.device,
                           compute_dtype=adapter.compute_dtype, eval_mode=adapter.eval_mode,
                           capabilities=adapter.capabilities, vocab_size=adapter.vocab_size, fixed_token_ids=True)


def cuda_workspace(device):
    """Include idle allocator blocks, excluding active and trapped split bytes."""
    free, _ = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    reserved = stats["reserved_bytes.all.current"]
    allocated = stats["allocated_bytes.all.current"]
    inactive = reserved - max(allocated, stats["active_bytes.all.current"])
    cached = max(0, inactive - stats["inactive_split_bytes.all.current"])
    return dict(free_bytes=free, reserved_bytes=reserved, allocated_bytes=allocated, cached_bytes=cached)


@contextmanager
def timed_probe(probe, device, width):
    if "history" not in probe:
        yield
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    yield
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    probe["history"].append(dict(width=width, start=probe["start"], selected=probe["selected"],
                                 seconds=perf_counter() - start))


def _likelihood(adapter, groups, provider, context, max_rows, audit, sizing, softmax_dtype="float32", *,
                single_pass=False):
    if not getattr(adapter, "fixed_token_ids", False) and adapter.model.lm_head.weight.shape[0] != adapter.vocab_size:
        raise ValueError("provider cannot trim a padded vocabulary")
    rows = [r for group in groups for r in group]
    requests = [(list(r.token_ids[:r.score_start]), list(r.token_ids[r.score_start:r.score_end])) for r in rows]
    # Mirror the pinned collators for observation only. Harness groups equal
    # predictors and breaks length ties lexically. LightEval's sort is stable.
    if provider.OMIT_LAST:
        owners = defaultdict(list)
        for i, row in enumerate(rows):
            indices = owners[tuple(row.token_ids[:row.score_end-1])]
            # Pinned HFLM gathers shorter targets from the start of the
            # longest continuation's logits, even though its match uses the end.
            if indices and rows[indices[0]].score_start != row.score_start:
                raise ValueError("Harness grouped unequal continuation lengths")
            indices.append(i)
        # Distinct equal-length groups always differ before the final target.
        physical = [owners[key] for key in sorted(owners, key=lambda key: (-len(key), key))]
    else:
        physical = [[i] for i in sorted(range(len(rows)), key=lambda i: -rows[i].score_end)]
    lengths = [rows[indices[0]].score_end - int(provider.OMIT_LAST) for indices in physical]
    probe = {}
    if isinstance(max_rows, str):
        probe["width"] = lengths[0]
        if adapter.device.type == "cuda":
            sizing["memory"] = cuda_workspace(adapter.device)
            probe.update(sizing["memory"])
    batches, probes, traces = [], [], {}
    native = {}
    offset = 0

    def observe(ids, logits, pad):
        nonlocal offset
        if logits is None:
            probes.append(tuple(ids.shape))
            return
        if logits.shape != (*ids.shape, adapter.vocab_size):
            raise ValueError("provider changed the scoring vocabulary or sequence")
        bi = len(batches)
        batches.append(tuple(ids.shape))
        if not audit:
            return
        if offset + len(ids) > len(lengths) or not len(ids) or ids.shape[1] != lengths[offset]:
            raise ValueError("provider changed the batch width")
        for i, tokens in enumerate(ids.tolist()):
            row = rows[physical[offset][0]]
            length = lengths[offset]
            if tokens[:length] != list(row.token_ids[:length]) or any(t != pad for t in tokens[length:]):
                raise ValueError("provider changed an input or its padding")
            indices = physical[offset]
            offset += 1
            for index in indices:
                prefix, target = requests[index]
                start = len(prefix) - 1
                part = logits[i, start:start+len(target)]
                targets = ids.new_tensor(target)[:, None]
                scores = part.float().log_softmax(-1)
                traces[index] = (-scores.gather(1, targets).flatten(), scores.argmax(-1), (bi, i))
                if softmax_dtype is None:
                    scores = part.log_softmax(-1)
                    native[index] = (-scores.gather(1, targets).flatten(), scores.argmax(-1))

    with adapter.eval_mode(), torch.no_grad():
        params = [(m, k, p, p.requires_grad) for m in adapter.model.modules()
                  for k, p in m.named_parameters(recurse=False, remove_duplicate=False)]
        try:
            collect = audit or (single_pass and probe)
            score = provider.bind(adapter, context, max_rows, requests, observe if collect else None, probe, softmax_dtype)
        finally:
            for module, name, param, grad in params:
                if getattr(module, name) is not param:
                    setattr(module, name, param)
                param.requires_grad_(grad)

    def run():
        nonlocal offset
        offset = 0
        batches.clear()
        probes.clear()
        traces.clear()
        if single_pass and probe:
            probe["history"] = []
        if audit and softmax_dtype is None:
            native.clear()
            diagnostic = sizing["fp32_diagnostic"] = dict(loss_failures=0, match_failures=0, max_mean_error=0.)
        answers = score()
        if len(answers) != len(requests) or (audit and offset != len(lengths)):
            raise ValueError("incomplete likelihood requests")
        for i, (row, (_, target), (logprob, match)) in enumerate(zip(rows, requests, answers, strict=True)):
            value = -logprob / len(target)
            losses = predictions = location = None
            if audit:
                losses, predictions, location = traces.pop(i)
                error = abs(float(losses.mean()) - value)
                mismatch = (predictions.tolist() == target) != match
                if not math.isfinite(error):
                    raise ValueError("nonfinite FP32 diagnostic")
                if softmax_dtype is None:
                    diagnostic["loss_failures"] += error > 0.001
                    diagnostic["match_failures"] += mismatch
                    diagnostic["max_mean_error"] = max(diagnostic["max_mean_error"], error)
                    losses, predictions = native.pop(i)
                    # The providers sum before converting to Python. A BF16 mean rounds twice.
                    error = abs(float(losses.sum()) + logprob)
                    mismatch = (predictions.tolist() == target) != match
                if error > 0.001 or mismatch:
                    raise ValueError("native loglikelihood and observed logits disagree")
            yield row, losses, predictions, location, False, match if row.kind == "lm" else None, value

    return run, batches, probes, probe, sum(lengths)


@cache
def _check_source(module, digest):
    if sha256(Path(find_spec(module).origin).read_bytes()).hexdigest() != digest:
        raise ValueError(f"unqualified source for {module}")


def prepare(adapter, dataset, provider, *, context=258, max_rows=4, seed=None, audit=False, sizing=None,
            softmax_dtype="float32", single_pass=False):
    likelihood = hasattr(provider, "bind")
    if softmax_dtype not in ("float32", "native") or (not likelihood and softmax_dtype == "native"):
        raise ValueError("softmax_dtype must be 'float32' or, for Harness and LightEval, 'native'")
    auto = likelihood and (max_rows == "auto" or (
        single_pass and provider.OMIT_LAST and re.fullmatch(r"auto:[1-9][0-9]*", str(max_rows))))
    if context < 1 or (not auto and (type(max_rows) is not int or max_rows < 1)):
        raise ValueError("invalid replay limits")
    if adapter.device.type != "cuda" and (context > 258 or (not auto and min(max_rows, dataset.n_rows) > 4)):
        raise ValueError("invalid replay limits")
    if hasattr(provider, "SOURCE"):
        _check_source(*provider.SOURCE)
    groups = defaultdict(list)
    cropped = []
    for row in dataset.rows():
        if ((row.cropped and not single_pass)
                or not 1 <= row.score_start < row.score_end <= len(row.token_ids) <= context):
            raise ValueError(f"replay requires intact targets and context for {row.question_id}")
        if row.cropped:
            cropped.append(dict(question_id=row.question_id, option=row.option))
        groups[row.question_id].append(row)
    tasks = {q: rows[0].task for q, rows in groups.items()}
    order = list(groups) if seed is None else seeded_order(tasks, seed)
    ordered = [groups[q] for q in order]
    context = min(context, adapter.capabilities.max_context)
    if any(len(r.token_ids) > context for rows in ordered for r in rows):
        raise ValueError("model capacity below replay context")
    if likelihood:
        run, batches, probes, probe, unpadded = _likelihood(
            adapter, ordered, provider, context, max_rows, audit, {} if sizing is None else sizing,
            None if softmax_dtype == "native" else softmax_dtype, single_pass=single_pass)
    else:
        run = provider.prepare(adapter, ordered, context, max_rows, audit=audit)
    table = {t["task"]: t for t in dataset.task_table}

    @torch.no_grad()
    def evaluate():
        records = [] if audit else None
        decisions, predictions = {}, {}
        shapes = []
        correct = defaultdict(list)
        with adapter.eval_mode():
            events = iter(run())
            for q in order:
                rows = groups[q]
                first = rows[0]
                scores, tokens, losses, traces = [], [], [], []
                for expected in rows:
                    row, nll, greedy, layout, new_batch, decision, value = next(events)
                    if row is not expected or (nll is not None and len(nll) != row.score_end - row.score_start):
                        raise ValueError(f"native result order or target coverage changed at {q}")
                    if value is not None and not math.isfinite(value):
                        raise ValueError(f"nonfinite loss at {q}")
                    if audit and not likelihood:
                        if new_batch:
                            shapes.append([0, layout])
                        shapes[-1][0] += 1
                    scores.append(value)
                    if row.kind == "lm" and greedy is not None:
                        tokens.extend(greedy.tolist())
                    if audit:
                        losses.extend(nll.tolist())
                        traces.append(layout if likelihood else (len(shapes)-1, shapes[-1][0]-1))
                lm = first.kind == "lm"
                if lm and tokens and (likelihood or decision is None):
                    predictions[q] = tokens
                winner = -1 if lm else (decision if scores[0] is None else rows[scores.index(min(scores))].option)
                if lm and not tokens:
                    if decision is None:
                        raise ValueError(f"missing native LM decision for {q}")
                    ok = decision
                else:
                    ok = tokens == list(first.token_ids[first.score_start:first.score_end]) if lm else winner == first.gold
                if decision is not None and decision != (ok if lm else winner):
                    raise ValueError(f"native decision and score evidence diverge for {q}")
                decisions[q] = (winner, ok)
                correct[first.task].append(ok)
                if audit:
                    records.append(QuestionAudit(q, first.task, first.kind, first.gold, len(rows), winner,
                        ok, scores, [(r.score_start, r.score_end) for r in rows], [list(r.token_ids) for r in rows],
                        [r.cropped for r in rows], traces, losses, tokens, option_ids=[r.option for r in rows],
                        score_source="native mean, diagnostic tokens" if likelihood else (
                            "diagnostic logits" if decision is not None else "observed")))
            if next(events, None) is not None:
                raise ValueError("extra native results")
        load = dict(revision=provider.REVISION)
        if auto:
            load["probe"] = dict(probe)
        if audit or (single_pass and auto):
            if likelihood:
                shapes = list(batches)
            load.update(input_shapes=shapes, probe_shapes=list(probes) if likelihood else [],
                        unpadded=unpadded if likelihood else sum(len(r.token_ids) for rows in ordered for r in rows))
        if audit:
            complete = Counter()
            for record in records:
                indices = {b for b,_ in record.batch_rows}
                if len(indices) == 1:
                    complete.update(indices)
            load["batch_shapes"] = [(n, complete[i], n*w) for i,(n,w) in enumerate(shapes)]
        per_task = {}
        for task, values in correct.items():
            entry = table[task]
            baseline = float(entry["random_baseline"])
            acc = mean(values)
            per_task[task] = TaskAggregate(task, entry["type"], len(values), sum(values), acc, baseline,
                (acc - baseline) / (1 - baseline), entry["N_t"], entry["n_selected"])
        return Evidence(per_task, dataset.config, records, decisions, predictions, cropped=cropped, load=load,
                        selection="stock" if seed is None else "seeded")

    return evaluate
