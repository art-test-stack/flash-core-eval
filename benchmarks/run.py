"""Interleave public CORE evaluations on one fixed workload and live checkpoint."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
import gc
from functools import partial
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
from itertools import product
import json
import math
import os
import subprocess
from pathlib import Path
from statistics import fmean, median, quantiles
from time import perf_counter
import tomllib
import weakref

import torch

from flash_core_eval import FlashCoreEval, ModelAdapter, load_prepared
from flash_core_eval.attention import UnsupportedBackendError as UnsupportedAttention
from flash_core_eval.data import get_bos_token_id, get_pad_token_id, seeded_order, task_name
from flash_core_eval.layout import MAX_LOGICAL_CONTEXT, MAX_ROWS_PER_FORWARD
from flash_core_eval.scoring import UnsupportedBackendError as UnsupportedScoring
from benchmarks import external, workload
from benchmarks.placement import Placement
from benchmarks.metrics import compare, linear_work, rates, timed_drift
from benchmarks.observe import Observation, audit as production_audit, observe, signature
from benchmarks.reference import native_reference, shape_matched_native_nll


def expand(path):
    with open(path, "rb") as stream:
        return _expand(tomllib.load(stream))


def _expand(config):
    cells = []
    for experiment in config["experiments"]:
        grid = experiment.pop("grid", {})
        if any(not isinstance(v, list) or not v for v in grid.values()):
            raise ValueError("each grid axis needs a nonempty array")
        for values in product(*grid.values()):
            cells.append(config.get("defaults", {}) | experiment | dict(zip(grid, values)))
    if not cells:
        raise ValueError("empty comparison")
    return cells


def verify(reference, result, matched=None):
    """Reject structural errors. Report numerical qualification independently."""
    if any(not r.audit or r.skipped or r.cropped for r in (reference, result)):
        raise ValueError("comparison requires complete, uncropped questions")
    report = compare(reference, result)
    if report["structural_failures"]:
        raise ValueError(f"request mismatch: {report['structural_failures']}")
    drift = max([report["core"]["absolute_drift"]] +
                [v["centered_core"]["absolute_drift"] for v in report["per_task"].values()])
    losses = compare(reference, result, matched=matched) if matched is not None else report
    loss = max(losses[k]["maximum_absolute"] or 0 for k in
               ("token_nll", "option_nll", "ranking_proxy_additive_invariant_margins"))
    checks = dict(decisions=report["decisions"]["changed"] == 0,
                  greedy=report["lm_disagreement"]["token_disagreements"] == 0,
                  loss_or_margin=loss <= 1e-3, task_or_core=drift <= 1e-6)
    return dict(max_loss_or_margin=loss, max_task_or_core=drift, core=report["core"]["signed_drift"],
                shape_matched=matched is not None, checks=checks, qualified=all(checks.values()), comparison=report)


def _evidence(result, *, inputs=False):
    """Keep inputs once per comparison and no raw text, hidden states or vocabulary logits."""
    def numbers(values):
        # A failed audit must still be writable as strict JSON. Verification
        # always reads the untouched numeric values from the original audit.
        return [v if math.isfinite(v) else str(v) for v in values]

    records = {}
    for a in result.audit:
        row = dict(winner=a.winner, correct=a.correct, scores=numbers(a.option_scores), kind=a.score_kind,
                   score_source=a.score_source, greedy=a.greedy_tokens, rows=a.batch_rows, nll=numbers(a.event_nlls))
        if inputs:
            row.update(task=a.task, type=a.kind, gold=a.gold, options=a.option_ids, spans=a.score_spans)
        records[a.question_id] = row
    return records


def grouped_questions(evidence):
    """Require every option of every question in one actual forward."""
    return bool(evidence.audit) and all(
        len(a.batch_rows) == len(a.option_ids) and bool(a.batch_rows)
        and len({tuple(location) for location in a.batch_rows}) == len(a.batch_rows)
        and len({tuple(location[:-1]) for location in a.batch_rows}) == 1
        for a in evidence.audit
    )


def _decision_targets(reference, dataset):
    if reference.audit is not None:
        for a in reference.audit:
            target = a.token_ids[0][slice(*a.score_spans[0])] if a.kind == "lm" else None
            yield a.question_id, a.task, a.gold, a.option_ids, target
        return
    # Timed nanochat returns decisions without a token-loss audit. Check them against the prepared rows.
    groups = defaultdict(list)
    for i, q in enumerate(dataset.question_ids):
        groups[q].append(i)
    for q, indices in groups.items():
        row = dataset.row(indices[0])
        target = list(row.token_ids[row.score_start:row.score_end]) if row.kind == "lm" else None
        yield q, row.task, row.gold, [int(dataset.options[i]) for i in indices], target


def check_execution(result, cell, reference, *, expected_crops=(), dataset=None):
    """Check returned coverage and validity without gating on numerical agreement."""
    expected = len(reference.audit) if reference.audit is not None else len(set(dataset.question_ids))
    crops = sorted([r["question_id"], r["option"]] for r in result.cropped or ())
    if (result.skipped or crops != sorted(expected_crops)
            or (result.decisions is not None and len(result.decisions) != expected)
            or set(result.per_task) != set(reference.per_task)
            or any(t.n_evaluated != reference.per_task[q].n_evaluated for q, t in result.per_task.items())):
        raise ValueError("incomplete question or scoring coverage")
    if any(not 0 <= t.n_correct <= t.n_evaluated or not math.isfinite(t.c_t)
           or t.a_t != t.n_correct / t.n_evaluated or t.b_t != reference.per_task[name].b_t
           or not math.isclose(t.c_t * (1 - t.b_t), t.a_t - t.b_t, abs_tol=1e-12)
           for name, t in result.per_task.items()):
        raise ValueError("invalid task counts or scores")
    if result.aggregate is None or not math.isfinite(result.aggregate):
        raise ValueError("missing or nonfinite aggregate")
    if not math.isclose(result.aggregate, fmean(t.c_t for t in result.per_task.values()), abs_tol=1e-12):
        raise ValueError("aggregate differs from task scores")
    if cell.get("engine", "flash") == "flash":
        counts = result.counts
        if (counts.questions_evaluated != expected or counts.questions_skipped
                or counts.cropped_rows != len(expected_crops)
                or counts.questions_correct != sum(t.n_correct for t in result.per_task.values())):
            raise ValueError("inconsistent aggregate coverage")
        if result.decisions is None:
            return
    correct = Counter()
    for q, task, gold, options, target in _decision_targets(reference, dataset):
        decision = result.decisions.get(q)
        if target is not None:
            options = (-1,)
        if not decision or len(decision) != 2 or decision[0] not in options or not isinstance(decision[1], bool):
            raise ValueError("missing or invalid question decision")
        if target is not None and cell.get("engine", "flash") in ("flash", "nanochat"):
            if not result.predictions or len(result.predictions.get(q, ())) != len(target):
                raise ValueError("incomplete greedy token coverage")
            if decision[1] != (result.predictions[q] == target):
                raise ValueError("inconsistent greedy decision")
        elif target is None and decision[1] != (decision[0] == gold):
            raise ValueError("inconsistent option decision")
        correct[task] += decision[1]
    if any(t.n_correct != correct[q] for q, t in result.per_task.items()):
        raise ValueError("inconsistent question totals")


@contextmanager
def _configured_model(adapter, cell):
    """Select the native Transformers implementation outside the timed pair."""
    compile_mode = cell.get("compile", "off")
    if compile_mode != "off":
        if (compile_mode not in ("static", "dynamic") or cell.get("attention_backend") != "native"
                or cell.get("engine", "flash") != "flash"):
            raise ValueError("compile requires a native Flash trunk and static or dynamic shapes")
        trunk = torch.compile(adapter.backend.trunk, dynamic=compile_mode == "dynamic", fullgraph=True,
                              options={"emulate_precision_casts": True})
        adapter = ModelAdapter(adapter.model, adapter.tokenizer, backend=adapter.backend,
                               max_rows=adapter.max_rows, trunk=trunk, vocab_range=adapter.vocab_range)
    requested = cell.get("attn_implementation")
    if requested is None:
        yield adapter
        return
    if requested not in ("sdpa", "flash_attention_4") or cell.get("attention_backend", "native") != "native":
        raise ValueError("attn_implementation requires native SDPA or padded FlashAttention 4")
    if requested == "flash_attention_4":
        from transformers.utils import is_flash_attn_4_available
        from flash_core_eval.attention import _import_fa4_glue
        branch_mask, _ = _import_fa4_glue()
        if not is_flash_attn_4_available() or not branch_mask.fa4_available():
            raise ValueError(f"padded FA4 requires local flash-attn-4=={branch_mask.FA4_VERSION}")
    model = adapter.model
    previous = model.config._attn_implementation
    try:
        model.set_attn_implementation(requested)
        if model.config._attn_implementation != requested:
            raise ValueError("model rejected requested attention")
        yield ModelAdapter(model, adapter.tokenizer, backend=adapter.backend, max_rows=adapter.max_rows,
                           trunk=adapter._trunk, vocab_range=adapter.vocab_range)
    finally:
        model.set_attn_implementation(previous)
        if model.config._attn_implementation != previous:
            raise RuntimeError("could not restore model attention")


class BenchmarkEvaluator(FlashCoreEval):
    """Keep controlled preparation layouts fixed while checking live feasibility."""

    _benchmark_sizing = None

    def prepare_eval(self, dataset=None, **options):
        if dataset is not None:
            return super()._prepare_eval(dataset, **options)
        # Keep the temporary exhaustive plan just through post-timer verification.
        source = self._benchmark_full_source
        super()._prepare_eval(source() if callable(source) else source)
        self._owner._plan = self._plan
        return self

    def setup_batching(self, rows, ctx):
        from flash_core_eval.batching import batch_limits

        state = self._benchmark_sizing
        if state is None:
            raise RuntimeError("BenchmarkEvaluator requires sizing state before setup_batching()")
        available = None
        if self.device.type == "cuda":
            memory = state["memory"] = external.cuda_workspace(self.device)
            available = memory["free_bytes"] + memory["cached_bytes"]
        inputs, limits, tokens = batch_limits(self.adapter, self.config, self.scoring, rows, ctx,
                                               available_bytes=available)
        # Only the token ceiling depends on free memory. Respect explicit input limits.
        ceiling = state.setdefault("max_batch_tokens", tokens)
        if tokens < state.get("peak_positions", 0):
            raise MemoryError("controlled benchmark layout no longer fits available workspace")
        return inputs, limits, min(tokens, ceiling)


def _context(cell, adapter):
    """Match FlashCoreEval's model capacity and laptop bound without overriding its defaults."""
    capacity = adapter.capabilities.max_context
    local = adapter.device.type != "cuda"
    requested = cell.get("max_seq_len", min(capacity, MAX_LOGICAL_CONTEXT) if local else capacity)
    if type(requested) is not int or requested < 1:
        raise ValueError("max_seq_len must be a positive integer")
    if local and requested > MAX_LOGICAL_CONTEXT:
        raise ValueError("context exceeds laptop bounds")
    return min(requested, capacity)


def _resolve(cell, dataset, sizing, *, device_mesh=None, full_source=None):
    """Resolve one grid entry before measuring any preparation or evaluation."""
    options = dict(cell)
    options.pop("attn_implementation", None)
    options.pop("compile", None)
    lifecycle = options.pop("lifecycle", None)
    details = options.pop("return_details", False)
    engine = options.pop("engine", "flash")
    cap = options.pop("max_per_task", -1)
    if cap != -1 and dataset.config != f"cap{cap}":
        raise ValueError("stock cap must match the rendered artifact")
    if engine == "flash":
        if options.keys() & {"rank_id", "world_size", "device_mesh", "profile", "audit", "sharding"}:
            raise ValueError("use benchmark placement and untimed diagnostics")
        kwargs = {} if device_mesh is None else {"device_mesh": device_mesh}
        kwargs["batch_size"] = options.pop("batch_size", MAX_ROWS_PER_FORWARD)
        mode = options.pop("scoring", "exact")
        if mode != "auto":
            options["scoring"] = mode
        if cap != -1:
            kwargs["max_per_task"] = cap
        for key in ("seed", "max_seq_len"):
            if key in options:
                kwargs[key] = options.pop(key)
        if options.get("strategy") == "auto":
            options.pop("strategy")

        def prepare(adapter, dataset, *, audit=False):
            evaluator = BenchmarkEvaluator(adapter, **kwargs)
            evaluator._benchmark_sizing = sizing
            evaluator._benchmark_return_details = details
            if lifecycle == "full":
                if dataset.config != "full" or cap != -1 or mode not in ("auto", "exact"):
                    raise ValueError("full lifecycle requires a complete artifact and exact scoring")
                if options:
                    evaluator._configure(adapter, None, replace(evaluator.requested, **options))
                evaluator._owner = weakref.proxy(evaluator)
                evaluator._benchmark_full_source = full_source if full_source is not None else dataset
            else:
                evaluator.prepare_eval(dataset, **options)
            return evaluator

        return prepare
    if lifecycle == "full":
        raise ValueError("full lifecycle requires Flash evaluate_full")
    if engine not in ("nanochat", "dclm", "harness", "lighteval"):
        raise ValueError(f"unsupported engine {engine}")
    provider = import_module("benchmarks.external." + engine)
    options.pop("max_seq_len", None)
    batch = options.pop("batch_size", 4)
    return lambda adapter, dataset, **kwargs: external.prepare(
        adapter, dataset, provider=provider, context=_context(cell, adapter),
        max_rows=batch, sizing=sizing, **options, **kwargs)


def _run(plan, *, return_details=None):
    if callable(plan):
        return plan()
    if return_details is None:
        return_details = getattr(plan, "_benchmark_return_details", False)
    if hasattr(plan, "_benchmark_full_source"):
        return plan.evaluate_full(return_details=return_details)
    return plan.evaluate(return_details=return_details)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _measure(device, placement, operation, *, memory=False):
    """All benchmark collectives and memory queries are outside the wall timer."""
    _sync(device)
    placement.barrier()
    memory = memory and device.type == "cuda"
    if memory:
        allocated = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    result = operation()
    _sync(device)
    elapsed = perf_counter() - start
    usage = {}
    if memory:
        peak = torch.cuda.max_memory_allocated(device)
        usage = dict(allocated=peak, increase=peak-allocated, reserved=torch.cuda.max_memory_reserved(device))
    return result, placement.maximum(elapsed, device), placement.all_values(usage) if memory else []


def single_pass(adapter, dataset, engine, *, checkpoint, batch_size=8, reference=None):
    """Measure one prepared pass against a native or grouped nanochat reference."""
    if engine not in ("native", "flash", "nanochat", "harness", "lighteval"):
        raise ValueError("unknown single-pass engine")
    context = _context({}, adapter)
    counts = Counter(dict(zip(dataset.question_ids, dataset.tasks, strict=True)).values())
    if not counts or counts != {t["task"]: t["n_selected"] for t in dataset.task_table}:
        raise ValueError("question coverage differs from the prepared manifest")
    if not isinstance(checkpoint, str) or not checkpoint.strip():
        raise ValueError("provide the identity of the loaded checkpoint")
    source = dataset.content_digest()
    dataset, excluded = workload.scorable(dataset, context)
    crops = [[dataset.question_ids[i], int(dataset.options[i])] for i in dataset.cropped.nonzero().flatten().tolist()]
    identity = dict(checkpoint=checkpoint, workload=dataset.content_digest() if excluded else source,
                    source_workload=source, config=dataset.config, context=context, dtype=str(adapter.compute_dtype),
                    excluded_question_ids=excluded, cropped_rows=crops)
    baseline = engine == "native" or (engine == "nanochat" and reference is None)
    if not baseline and (reference is None or reference.load != identity):
        raise ValueError("provide the native reference or grouped nanochat result for this checkpoint and workload")
    if engine == "nanochat":
        batch_size = max(Counter(dataset.question_ids).values())

    def prepare(data):
        if engine == "native":
            return partial(native_reference, adapter, data, max_context=context, audit=True)
        if engine == "flash":
            return FlashCoreEval(adapter, batch_size=batch_size).prepare_eval(data, residency="device")
        replay = _resolve(dict(engine=engine, batch_size=batch_size), data, {})
        return replay(external.replay(adapter), data, single_pass=True)

    sample = workload.warmup(dataset)
    if sample is not None:
        _run(prepare(sample), return_details=True)
    plan = prepare(dataset)
    result, elapsed, memory = _measure(adapter.device, Placement(), partial(_run, plan, return_details=True),
                                       memory=True)
    report = dict(identity, engine=engine, seconds=elapsed,
                  per_task={k: vars(v) for k, v in result.per_task.items()},
                  peak_bytes=memory[0]["allocated"] if memory else None,
                  questions=len(result.decisions), questions_per_second=len(result.decisions) / elapsed,
                  aggregate=result.aggregate, decisions=result.decisions, predictions=result.predictions)
    if engine == "flash":
        cfg = plan._plan.config
        report.update(batch_size=batch_size, attention=cfg.attention_backend, routing=cfg.routing,
                      scoring=cfg.scoring, residency=cfg.residency, warnings=result.warnings)
    elif engine != "native":
        report.update(batch_size=batch_size, **result.load)
        if "probe" in report:
            report["probe_seconds"] = sum(p["seconds"] for p in report["probe"]["history"])
            report["seconds_without_probes"] = elapsed - report["probe_seconds"]
    if baseline:
        result.load = identity
        reference = result
    report["reference_engine"] = "nanochat" if reference.audit is None else "native"
    check_execution(result, dict(engine=engine), reference, expected_crops=crops, dataset=dataset)
    if not baseline:
        report["drift"] = timed_drift(reference, result)
    return result, report


def _batch_report(cell, tasks, per_rank):
    """Report actual shapes and apply the two-full-forward test only to a fixed axis."""
    questions = cell.get("max_questions_per_forward")
    limit = questions if questions is not None else cell.get("batch_size", MAX_ROWS_PER_FORWARD)
    if isinstance(limit, dict):
        overrides = {task_name(k): v for k, v in limit.items() if k != "default"}
        sizes = {overrides.get(task, limit.get("default")) for task in tasks}
        limit = sizes.pop() if len(sizes) == 1 else None
    full = None
    if isinstance(limit, int):
        axis = 1 if questions is not None else 0
        full = min(sum(shape[axis] == limit for shape in shard) for shard in per_rank)
    return dict(batch_shapes=per_rank, full_forwards=full,
                batch_comparable=None if full is None else full >= 2)


def _outputs(cell):
    engine = cell.get("engine", "flash")
    if engine == "flash" and not cell.get("return_details", False):
        return "aggregate"
    if engine in ("flash", "nanochat"):
        return "individual results"
    return "decisions and LM match flags"


def _same_aggregates(left, right):
    return all(getattr(left, k) == getattr(right, k)
               for k in ("counts", "per_task", "core", "subset_score", "weighted", "stratified"))


def _modes(lifecycle):
    return (lifecycle,) if lifecycle in ("fresh", "reused", "full") else ("fresh", "reused")


def _sample_stage(iteration, mode):
    return f"{'warmup' if iteration < 0 else 'measured'} {iteration} {mode}"


def _materialization_issue(control, detailed, modes):
    """Check reporting consistency independently of differences from the native method."""
    if "failure" in control:
        return "aggregate control failed"
    if not control.get("workload") or control["workload"] != detailed.get("workload"):
        return "missing or different workload"
    repeats, warmups = control.get("repeats"), control.get("warmups")
    if not repeats or warmups is None or (repeats, warmups) != (detailed.get("repeats"), detailed.get("warmups")):
        return "missing or different repeat and warmup counts"
    stages = ["first"]
    if "empty_cache_to_result_s" in control:
        stages.extend(("empty_cache", "warm_cache"))
    stages.extend(_sample_stage(i, m) for i in range(-warmups, repeats) for m in modes)
    common = None
    for record in (control, detailed):
        cell = record["cell"]
        geometry = record.get("geometry_sha256")
        if not geometry or not record.get("audit_geometry_sha256"):
            return f"cell {cell} missing execution geometry"
        if geometry != record["audit_geometry_sha256"] or geometry != control["geometry_sha256"]:
            return "different execution geometry"
        if record.get("reporting_agreement") is None:
            return f"cell {cell} missing untimed reporting comparison"
        if not record["reporting_agreement"]:
            return f"cell {cell} untimed aggregate and detailed results disagree"
        if any(len(record.get(m, {}).get("samples_s", [])) != repeats for m in modes):
            return f"cell {cell} incomplete timing samples"
        observations = record.get("timed_observations", [])
        if [o.get("stage") for o in observations] != stages:
            return f"cell {cell} missing or misaligned timed observations"
        for row in observations:
            stage = row["stage"]
            if row.get("geometry_matches_audit") is not True:
                return f"cell {cell} {stage} unverified execution geometry"
            if (row.get("aggregate_matches_audit") is None or not row.get("per_task")
                    or not row.get("evaluated") or row.get("score") not in ("core", "subset_score")
                    or row.get("aggregate", {}).get("candidate") is None):
                return f"cell {cell} {stage} missing aggregate evidence"
            if not row["aggregate_matches_audit"]:
                return f"cell {cell} {stage} aggregates disagree with audit"
            # Equal overall scores can conceal opposite changes in two tasks.
            values = row["score"], row["aggregate"], row["evaluated"], row["per_task"]
            if common is None:
                common = values
            elif values != common:
                return f"cell {cell} {stage} aggregates differ from aggregate control"


def _compare_outputs(records):
    """Charge only the reporting change, paired by iteration and lifecycle."""
    for detailed in records:
        cell = detailed["options"]
        if cell.get("engine", "flash") != "flash" or not cell.get("return_details") or "failure" in detailed:
            continue
        controls = [r for r in records if not r["options"].get("return_details")
                    and dict(r["options"], return_details=True) == cell]
        if len(controls) != 1:
            detailed["materialization_unavailable"] = ("ambiguous" if controls else "missing") + " aggregate control"
            continue
        control = controls[0]
        lifecycle = cell.get("lifecycle", "both")
        modes = _modes(lifecycle)
        issue = _materialization_issue(control, detailed, modes)
        if issue:
            detailed["materialization_unavailable"] = issue
            continue
        for mode in modes:
            samples = zip(detailed[mode]["samples_s"], control[mode]["samples_s"], strict=True)
            detailed[mode]["materialization"] = dict(aggregate_cell=control["cell"],
                                                     median_extra_s=median(d - a for d, a in samples))


def benchmark(model, tokenizer, dataset, cells, *, repeats=3, warmups=1, placement=Placement(),
              profile=False, reload=None, progress=None, peak_tflops=None):
    """Time one workload. Pass progress(event) to persist JSON-ready records
    outside timing and continue recoverable single-rank failures. Cell numbers
    start at one in the selected list. Exclude incomplete records from paired
    summaries. Without a sink the first failure propagates.
    """
    if repeats < 1 or warmups < 0 or not cells:
        raise ValueError("need cells and positive repeats")
    if peak_tflops is not None and (type(peak_tflops) not in (int, float)
                                    or not math.isfinite(peak_tflops) or peak_tflops <= 0):
        raise ValueError("peak_tflops must be a positive finite number per GPU")
    if placement.dp > 1 and any(c.get("engine", "flash") != "flash" for c in cells):
        raise ValueError("external DP replay has not been qualified")
    if placement.dp * placement.tp > 1 and placement.mesh is None:
        raise ValueError("distributed evaluation requires a training device mesh")
    adapter = model if isinstance(model, ModelAdapter) else ModelAdapter(model, tokenizer)
    device = adapter.device
    tp_group = placement.validate(adapter)
    sharded = adapter.vocab_range is not None
    if sharded and any(c.get("engine", "flash") != "flash" for c in cells):
        raise ValueError("external providers require replicated heads")
    context = _context(cells[0], adapter)
    seed = cells[0].get("seed")
    if any(c.get("seed") != seed or _context(c, adapter) != context for c in cells):
        raise ValueError("seed and context must be fixed within a comparison")
    selection = {k: cells[0][k] for k in ("panel", "questions", "per_task", "task") if k in cells[0]}
    if any({k: c[k] for k in ("panel", "questions", "per_task", "task") if k in c} != selection for c in cells):
        raise ValueError("one comparison cannot mix workloads")
    if selection:
        if any(c.get("lifecycle") == "full" for c in cells):
            raise ValueError("full lifecycle cannot use a nested workload")
        selection["seed"] = seed
        if seed is None:
            raise ValueError("a nested comparison requires one fixed seed and selection")
        dataset = workload.select(dataset, **selection)
        cells = [{k: v for k, v in c.items() if k not in selection} for c in cells]
        seed = None
    reference = native_reference(adapter, dataset, max_context=context, audit=True, tp_group=tp_group)
    by_id = {a.question_id: a for a in reference.audit}
    order = list(by_id)
    if seed is not None:
        order = seeded_order({q: a.task for q, a in by_id.items()}, seed)
        reference = replace(reference, selection="seeded", audit=[by_id[q] for q in order])
    digest = sha256()
    for a in reference.audit:
        digest.update(json.dumps([a.task, a.question_id, a.gold, a.token_ids, a.score_spans]).encode())
    records, audits = [], []
    # Bind the grouped SDPA control before any cell can fail or switch attention.
    native = getattr(getattr(adapter.model, "config", None), "_attn_implementation", None)
    anchors = [i for i, c in enumerate(cells) if c.get("engine") == "nanochat"
               and c.get("attn_implementation", native) == "sdpa"]
    if placement.tp * placement.dp > 1:
        identity = (digest.hexdigest(), [(a.winner, a.correct, a.greedy_tokens) for a in reference.audit])
        if any(other != identity for other in placement.all_values(identity)):
            raise ValueError("ranks disagree on workload or reference decisions")

    def emit(stage, **fields):
        if progress is not None and placement.rank == 0:
            try:
                progress(dict(stage=stage, **fields))
            except Exception as error:
                raise OSError("could not persist benchmark evidence") from error

    rows = {(r.question_id, r.option): r for r in dataset.rows()}
    if len(rows) != sum(a.n_options for a in reference.audit) or reference.skipped or reference.cropped:
        raise ValueError("comparison requires unique, complete, uncropped rows")
    logical = sum(len(r.token_ids) for r in rows.values())
    events = sum(r.score_end - r.score_start for r in rows.values())
    baseline = dict(audit=_evidence(reference, inputs=True),
                    counts=dict(questions_evaluated=len(order), logical_tokens=logical))
    emit("reference", workload=digest.hexdigest(), reference=baseline)

    def failure(record, error):
        record["failure"] = dict(stage=record["stage"], type=type(error).__name__, reason=str(error))
        if "unverified" in record:
            record["failure"]["unverified"] = record.pop("unverified")
        record["status"] = "incomplete"
        reused.pop(record["cell"], None)
        emit("failure", cell=record["cell"], failure=record["failure"], sizing=record["sizing"])
        # A rank-local failure can strand other ranks in collectives. Unknown
        # runtime errors (in particular a poisoned CUDA context) are fatal.
        if (progress is None or placement.tp * placement.dp > 1
                or not isinstance(error, (ValueError, ImportError, MemoryError, torch.cuda.OutOfMemoryError,
                                          UnsupportedAttention, UnsupportedScoring))):
            raise
        _sync(device)

    def release_plans():
        # Drop unreachable provider cycles between plans, never inside a timed
        # region or between a fresh call and its immediate reuse.
        if device.type == "cuda":
            gc.collect()

    preparations, reused, qualified = {}, {}, {}
    sizes = Counter(q for q, _ in rows)

    def validate(record, plan, result):
        check_execution(result, record["options"], reference)
        if callable(plan):
            probe = result.load.get("probe", {})
            if probe.get("selected") != (record.get("probe") or {}).get("selected"):
                raise ValueError("provider changed automatic batch size")
            return
        actual = placement.replicas(signature(plan))
        if actual != record["geometry_sha256"]:
            raise ValueError("timed plan changed batch membership or positions")
        return actual

    def observation(record, result, geometry):
        audit = qualified[record["cell"]]
        details = record["options"].get("return_details", False)
        if record["options"].get("engine", "flash") == "flash" and (result.decisions is not None) != details:
            raise ValueError("unexpected timed reporting mode")
        row = timed_drift(audit, result)
        row["stage"] = record["stage"]
        if geometry is not None:
            row["aggregate_matches_audit"] = _same_aggregates(audit, result)
            row["geometry_matches_audit"] = geometry == record["audit_geometry_sha256"]
        record.setdefault("timed_observations", []).append(row)
        return row

    def qualify(record, adapter):
        cell, sizing = record["options"], record["sizing"]
        prepare = preparations[record["cell"]] = _resolve(cell, dataset, sizing, device_mesh=placement.mesh,
                     full_source=getattr(reload, "full_source", None))
        if record["lifecycle"] == "reused":
            first_plan = prepare(adapter, dataset)
        else:
            first_plan, seconds, _ = _measure(device, placement, lambda: prepare(adapter, dataset))
            record["preparation_s"] = seconds
        emit("prepared", cell=record["cell"], preparation_s=record.get("preparation_s"), sizing=dict(sizing))
        record["stage"] = "first"
        execute = partial(_run, first_plan)
        first, seconds, _ = _measure(device, placement, execute)
        record["first_s"] = seconds
        emit("first", cell=record["cell"], first_s=seconds)
        check_execution(first, cell, reference)
        provider = callable(first_plan)
        fingerprint = None if provider else placement.replicas(signature(first_plan))
        record["geometry_sha256"] = fingerprint
        if not provider:
            sizing["peak_positions"] = max((s.input_ids.numel() for s in first_plan._plan.forwards), default=0)
        if profile and cell.get("lifecycle") != "full":
            record["stage"] = "profile"
            from benchmarks.profile import profile as measure
            diagnostic = measure(first_plan, device, execute)
            record["profile"] = ({"ranks": placement.all_values(diagnostic)}
                                 if placement.tp * placement.dp > 1 else diagnostic)
        if record["lifecycle"] == "reused":
            reused[record["cell"]] = first_plan
        del first_plan, execute
        release_plans()
        record["stage"] = "audit"
        observer = Observation(adapter, cell)
        with observe(observer.preparation):
            check = prepare(adapter, dataset, audit=True)
        raw = observer.evaluate(check, partial(_run, return_details=True))
        check_execution(raw, cell, reference)
        if not provider:
            aggregate = check._plan.evaluate(return_details=False)
            check_execution(aggregate, cell, reference)
            record["reporting_agreement"] = _same_aggregates(aggregate, raw)
        if placement.tp > 1:
            placement.replicas((raw.decisions, raw.predictions))
        geometry = []
        record["effective"] = observer.effective
        if provider:
            result = raw
            load = result.load
            shapes = load["input_shapes"]
            probes = load["probe_shapes"]
            record["effective"].update(batch_size=load.get("probe", {}).get("selected", cell.get("batch_size", 4)),
                                       max_context=context)
            if cell.get("batch_size") == "auto" and (not probes or not load["probe"].get("selected")):
                raise ValueError("missing provider probing evidence")
            if observer.shapes[-len(shapes):] != [tuple(s) for s in shapes] or len(observer.shapes) > len(shapes)+len(probes):
                raise ValueError("provider forward coverage differs from scored batches")
            if cell["engine"] in ("nanochat", "dclm"):
                pad = (get_bos_token_id if cell["engine"] == "nanochat" else get_pad_token_id)(adapter.tokenizer)
                for a in result.audit:
                    for tokens, (bi, r) in zip(a.token_ids, a.batch_rows, strict=True):
                        actual = observer.inputs[bi][r].tolist()
                        if actual != tokens + [pad] * (len(actual)-len(tokens)):
                            raise ValueError("provider changed an input or its padding")
            attention = observer.attention({"native": len(shapes)}, probes)
            record.update(provider_revision=load["revision"], probe=load.get("probe"), probe_shapes=probes,
                          probe_forwards=len(observer.shapes)-len(shapes),
                          probe_positions=sum(n*w for n,w in observer.shapes[:-len(shapes)]))
            if probes and "reused" in record["samples"]:
                repeat = Observation(adapter, cell)
                again = repeat.evaluate(check, _run)
                validate(record, check, again)
                if (repeat.shapes != observer.shapes or again.load["probe_shapes"] != probes
                        or again.load["input_shapes"] != shapes):
                    raise ValueError("provider changed probe or scored work on reuse")
                repeat.attention({"native": len(shapes)}, probes)
            per_rank = (load["batch_shapes"],)
            unpadded = load["unpadded"]
            dots = Counter()
            scoring = {"implementation": cell["engine"]}
            observed = None
        else:
            record["observed_sizing"] = placement.replicas(observer.sizing)
            local = observer.flash_evidence(check, rows)
            # Decisions and geometry must agree within TP. Use one numerical
            # trace per replica without demanding bitwise identical losses.
            shards = placement.all_values(local if placement.rank % placement.tp == 0 else None)[::placement.tp]
            result = production_audit(raw, reference, shards, cell.get("scoring", "exact"))
            geometry = [b for shard in shards for b in shard["geometry"]]
            per_rank = tuple(tuple((n, sum(k == sizes[q] for q,k in members.items()), positions)
                                   for n, members, positions in shard["shapes"]) for shard in shards)
            shapes = [(positions // g["width"], g["width"])
                      for g, (_, _, positions) in zip(geometry, (s for rank in per_rank for s in rank), strict=True)]
            unpadded = sum(shard["unpadded"] for shard in shards)
            dots = sum((Counter(shard["dots"]) for shard in shards), Counter())
            if sharded:
                dots["candidate_dots"] = sum(placement.all_values(local["dots"].get("candidate_dots", 0)))
            attention = {k: dict(sum((Counter(s["attention"][k]) for s in shards), Counter()))
                         for k in ("routes", "calls", "launches")}
            scoring = dict(operations=local["scoring"]["operations"],
                           **{k: dict(sum((Counter(s["scoring"][k]) for s in shards), Counter()))
                              for k in ("events", "launches")})
            observed = placement.replicas(signature(check))
        if "native" in attention["routes"]:
            record["native_attention"] = dict(implementation=observer.native,
                                              evidence="matching CUDA launches" if observer.compiled else "calls",
                                              calls_including_probes=attention["calls"]["native"])
        physical = sum(n*w for n,w in shapes)
        counts = dict(questions_evaluated=len(result.decisions), forwards=len(shapes), scoring_events=events,
                      physical_tokens=physical, logical_tokens=logical, unique_tokens=unpadded,
                      max_width=max(w for _,w in shapes), rows=sum(n for n,_ in shapes),
                      full_vocab_states=physical if provider else dots["full_vocab_states"],
                      candidate_dots=dots["candidate_dots"])
        counts["probe_positions"] = record.get("probe_positions", 0)
        counts["transformer_forwards"] = len(shapes) + record.get("probe_forwards", 0)
        record.update(_batch_report(cell, result.per_task, per_rank))
        record.update(input_shapes=shapes, counts=counts, forwards=len(shapes), questions=len(result.decisions),
                      transformer_forwards=counts["transformer_forwards"],
                      physical=physical, logical=logical, padding_tokens=physical-unpadded,
                      attention=attention, routes=attention["routes"], scoring=scoring,
                      estimated_linear_flops=linear_work(adapter.model.config, counts, placement.tp, full_head=provider,
                                                         sharded=sharded))
        record["stage"] = "verification"
        record["audit"] = _evidence(result)
        emit("audit", cell=record["cell"], audit=record["audit"], counts=counts,
             sizing=dict(sizing), effective=record["effective"], first_geometry=fingerprint, audit_geometry=observed,
             shapes=per_rank, attention=attention, scoring=scoring, probe=record.get("probe"),
             probe_shapes=record.get("probe_shapes"), native_attention=record.get("native_attention"))
        if [a.question_id for a in result.audit] != order or list(raw.decisions) != order:
            raise ValueError("question order changed")
        matched = None
        strategy = cell.get("strategy", "auto")
        if (device.type == "cpu" and adapter.compute_dtype == torch.bfloat16
                and getattr(adapter.model.config, "model_type", None) == "llama"
                and strategy in ("ordinary", "packed") and not provider):
            matched = shape_matched_native_nll(adapter, dataset, result, max_rows=4, max_context=context,
                pad_token_id=get_pad_token_id(adapter.tokenizer), geometry=geometry, packed=strategy == "packed",
                flattened_oracle=strategy == "ordinary" and cell.get("attention_backend", "torch") == "torch",
                tp_group=tp_group)
        record["drift"] = verify(reference, result, matched)
        record.update(core=raw.core, subset_score=raw.subset_score, audit_geometry_sha256=observed)
        qualified[record["cell"]] = raw
        record["stage"] = "first"
        first_row = observation(record, first, fingerprint)
        emit("comparison", cell=record["cell"], drift=record["drift"], core=raw.core, subset_score=raw.subset_score,
             reporting_agreement=record.get("reporting_agreement"), first_observation=first_row)
        record["stage"] = "verification"
        if fingerprint != observed:
            record["unverified"] = dict(first=fingerprint, audit=observed)
            raise ValueError("first execution changed batch membership or positions")
        if provider:
            validate(record, check, first)
        if cell.get("scoring") == "rank" and not scoring["events"].get("candidate"):
            raise ValueError("no eligible candidate-only decisions")
        for a in result.audit:
            a.token_ids = by_id[a.question_id].token_ids
        del check, observer
        if reload and ({"fresh", "full"} & record["samples"].keys()):
            with placement.cache_directory(reload.root) as cache:
                def replay():
                    source = reload(cache)
                    if selection:
                        source = workload.select(source, **selection)
                    plan = prepare(adapter, source)
                    if record["lifecycle"] == "full":
                        plan._benchmark_full_source = source
                    return source, plan, _run(plan)

                for label in ("empty_cache", "warm_cache"):
                    record["stage"] = label
                    (source, plan, cold), seconds, _ = _measure(device, placement, replay)
                    record[label+"_to_result_s"] = seconds
                    if (source.manifest_content_sha256 != dataset.manifest_content_sha256
                            or source.preparation_encoding_fingerprint != dataset.preparation_encoding_fingerprint
                            or source.content_digest() != dataset.content_digest()):
                        raise ValueError("disk replay identity changed")
                    actual = validate(record, plan, cold)
                    emit(label, cell=record["cell"], seconds=seconds, observation=observation(record, cold, actual))
                    del source, plan, cold
        return result

    for number, cell in enumerate(cells, 1):
        record = dict(cell=number, options=cell, workload=digest.hexdigest(), config=dataset.config,
                      selection=selection or ("stock" if seed is None else "seeded"),
                      manifest=dataset.manifest_content_sha256, encoding=dataset.preparation_encoding_fingerprint,
                      bos=dataset.preparation_bos_token_id, pad=get_pad_token_id(adapter.tokenizer),
                      torch=torch.__version__, device=str(device), dtype=str(adapter.compute_dtype),
                      tp=placement.tp, dp=placement.dp, warmups=warmups, repeats=repeats,
                      result_materialization=_outputs(cell),
                      vocabulary_head="sharded" if sharded else "replicated",
                      historical_result_materialization=_outputs(dict(cell, return_details=True)),
                      peak_tflops=peak_tflops, work_source="untimed qualification")
        lifecycle = record["lifecycle"] = cell.get("lifecycle", "both")
        emit("configuration", **record)
        modes = _modes(lifecycle)
        record.update(stage="preparation", profile={}, sizing={}, samples={mode: [] for mode in modes})
        records.append(record)
        release_plans()
        try:
            if lifecycle not in ("both", "fresh", "reused", "full"):
                raise ValueError("lifecycle must be fresh, reused, both or full")
            with _configured_model(adapter, cell) as active:
                audit = qualify(record, active)
            audits.append(audit)
        except Exception as error:
            failure(record, error)
            audits.append(None)
    records[0]["reference"] = baseline

    def sample(i, iteration, adapter):
        record = records[i]
        prepare = preparations[record["cell"]]
        release_plans()
        def fresh():
            plan = prepare(adapter, dataset)
            return plan, _run(plan)

        plan = reused.get(record["cell"])
        for mode in record["samples"]:
            record["stage"] = _sample_stage(iteration, mode)
            if mode == "fresh":
                (plan, result), seconds, usage = _measure(device, placement, fresh, memory=True)
            else:
                if mode == "full":
                    plan = prepare(adapter, dataset)
                # Paired mode reuses the immediately preceding fresh preparation.
                result, seconds, usage = _measure(device, placement, lambda: _run(plan), memory=True)
            peak = usage[placement.rank]["allocated"] if usage else None
            record["unverified"] = dict(seconds=seconds, peak_bytes=peak, shapes=record["batch_shapes"])
            actual = validate(record, plan, result)
            observed = observation(record, result, actual)
            del record["unverified"]
            if iteration >= 0:
                record["samples"][mode].append(seconds)
                if usage:
                    memory = record.setdefault("memory", {}).setdefault(mode, {})
                    for key in usage[0]:
                        ranks = [r[key] for r in usage]
                        memory[key] = [max(a,b) for a,b in zip(memory.get(key, ranks), ranks)]
                        memory["max_"+key] = max(memory[key])
            emit("sample", cell=i+1, iteration=iteration, mode=mode, seconds=seconds,
                 observation=observed, peak_bytes=peak, rank_memory=usage, workspace=record["sizing"].get("memory"),
                 probe=result.load.get("probe") if callable(plan) else None)

    sequence = range(len(cells))
    for iteration in range(-warmups, repeats):
        for i in sequence if iteration % 2 == 0 else reversed(sequence):
            record = records[i]
            if "failure" in record:
                continue
            try:
                with _configured_model(adapter, record["options"]) as active:
                    sample(i, iteration, active)
            except Exception as error:
                failure(record, error)
    # A control can still fail after its audit, including on the last timed call.
    eligible = [i for i in anchors if "failure" not in records[i]
                and audits[i] is not None and grouped_questions(audits[i])]
    nano = audits[eligible[0]] if len(eligible) == 1 else None
    if nano is None:
        reason = "missing SDPA control" if not anchors else "incomplete control or split alternatives"
        if eligible:
            reason = "ambiguous grouped SDPA controls"
        for record in records:
            record["nanochat_unavailable"] = reason

    for record, audit in zip(records, audits, strict=True):
        if nano is not None and audit is not nano and "failure" not in record:
            record["stage"] = "nanochat"
            try:
                record["vs_nanochat"] = verify(nano, audit)
                emit("nanochat", cell=record["cell"], drift=record["vs_nanochat"])
            except Exception as error:
                failure(record, error)
        del record["stage"]
        if "failure" in record:
            continue
        record["status"] = "complete"
        paired = record.pop("samples")
        if record["lifecycle"] == "both":
            record["paired_speedup"] = median(f/r for f, r in zip(paired["fresh"], paired["reused"], strict=True))
        for mode, samples in paired.items():
            seconds = median(samples)
            q1, _, q3 = quantiles(samples, method="inclusive") if len(samples) > 1 else [seconds]*3
            record[mode] = dict(seconds=seconds, samples_s=samples, iqr_s=q3-q1,
                                questions_s=record["questions"]/seconds, logical_tokens_s=record["logical"]/seconds)
            record[mode].update(physical_tokens_s=record["physical"]/seconds,
                                **rates(record["estimated_linear_flops"], seconds,
                                        placement.tp * placement.dp, peak_tflops))
    if nano is not None:
        control = records[eligible[0]]
        for record in records:
            if "failure" in record:
                continue
            record["nanochat_baseline_cell"] = control["cell"]
            record["nanochat_output_match"] = record["result_materialization"] == control["result_materialization"]
            for mode in ("fresh", "reused"):
                if mode in control and mode in record:
                    record[mode]["speedup_vs_nanochat"] = control[mode]["seconds"] / record[mode]["seconds"]
    _compare_outputs(records)
    return records


DEFAULT_MODEL = "Nanbeige/Nanbeige4-3B-Base"
DEFAULT_REVISION = "8eeb73458b8e0ae66f612ef32eca7b1e47f63f47"


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", type=Path, help="TOML study with a verified local artifact")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model", help=f"Hugging Face model ID (default: {DEFAULT_MODEL})")
    model.add_argument("--checkpoint", type=Path, help="local model and tokenizer directory")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--questions", type=int, help="total stock CORE questions, balanced across tasks")
    size.add_argument("--full", dest="questions", action="store_const", const="all",
                      help="compare all eligible stock CORE questions")
    parser.add_argument("--artifact", type=Path)
    for name in ("manifest", "policy", "exclusions"):
        parser.add_argument("--"+name+"-sha256")
    parser.add_argument("--placement", default="1x1", help="TPxDP, must match a configured allocation")
    parser.add_argument("--vocabulary-head", choices=("replicated", "sharded"), default="replicated")
    parser.add_argument("--engine", action="append", help="restrict a study to installed engines")
    parser.add_argument("--cell", type=int, help="zero-based expanded cell index")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--reader", choices=("python", "rust"), default="python")
    parser.add_argument("--study", help="geometry panel in the configuration")
    parser.add_argument("--device")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--evidence", type=Path, help="stream JSONL and isolate recoverable single-rank failures")
    args = parser.parse_args(argv)
    public = args.config is None
    local = (args.artifact, args.manifest_sha256, args.policy_sha256, args.exclusions_sha256)
    if public:
        if any(value is not None for value in local):
            parser.error("local artifacts require a TOML study and all three digests")
        if args.questions is None or (args.questions != "all" and args.questions < 1):
            parser.error("choose --questions N with N positive, or --full")
        args.config = Path(__file__).with_name("configs") / "release.toml"
    elif args.questions is not None or not all(local):
        parser.error("TOML studies define their own sample and require --artifact and all three digests")
    if args.checkpoint is None and args.model is None:
        if not public:
            parser.error("specify --checkpoint or --model for a TOML study")
        args.model = DEFAULT_MODEL
    if args.device is None:
        args.device = "cuda" if public else "cpu"
    if args.repeats is None:
        args.repeats = 4 if public else 3
    with args.config.open("rb") as stream:
        study = tomllib.load(stream)
    if public:
        study["defaults"].pop("per_task")
        study["defaults"]["questions"] = args.questions
        # A small sample may have no single-token choices to rank.
        for cell in study["experiments"]:
            if cell.get("scoring") == "rank":
                cell["scoring"] = "auto"
    cells = _expand(study)
    cells = [c for i, c in enumerate(cells) if c.get("panel") == args.study
             and (args.engine is None or c.get("engine", "flash") in args.engine)
             and (args.cell is None or args.cell == i)]
    if not cells:
        parser.error("select an available panel with --study")
    return args, study, cells


def main():
    args, study, cells = _parse_args()
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cap, = {cell.get("max_per_task", -1) for cell in cells}
    config = "full" if cap == -1 else f"cap{cap}"
    if any(args.placement not in c.pop("placements", ["1x1"]) for c in cells):
        raise ValueError("placement outside configured comparison")
    public = args.artifact is None
    approved = None if public else workload.clearance(
        args.artifact, config, args.manifest_sha256, args.policy_sha256, args.exclusions_sha256)
    if args.model is not None:
        from huggingface_hub import snapshot_download
        args.checkpoint = Path(snapshot_download(
            args.model, revision=DEFAULT_REVISION if args.model == DEFAULT_MODEL else None,
            allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"]))

    from hashlib import file_digest
    checkpoint = sha256()
    for path in sorted(args.checkpoint.iterdir()):
        if path.suffix in (".safetensors", ".bin", ".json", ".model"):
            with path.open("rb") as stream:
                checkpoint.update(path.name.encode() + file_digest(stream, "sha256").digest())
    startup = perf_counter()
    cfg = AutoConfig.from_pretrained(args.checkpoint, local_files_only=True)
    device = torch.device(args.device)
    tp, dp = map(int, args.placement.split("x"))
    placement = Placement(tp, dp, int(os.getenv("RANK", "0")))
    if device.type == "cuda":
        device = torch.device("cuda", int(os.getenv("LOCAL_RANK", device.index or 0)))
        weight_bytes = sum(p.stat().st_size for p in args.checkpoint.glob("*.safetensors"))
        if weight_bytes and weight_bytes // tp > torch.cuda.mem_get_info(device)[0]:
            raise ValueError("even an evenly sharded checkpoint exceeds free device memory")
    placement, kwargs = placement.setup(cfg, device)
    if device.type != "cuda" and (cfg.num_hidden_layers > 2 or cfg.num_attention_heads > 2
            or cfg.hidden_size > 32 * cfg.num_hidden_layers or any(c.get("max_seq_len", 0) > MAX_LOGICAL_CONTEXT for c in cells)):
        raise ValueError("checkpoint or context exceeds laptop bounds")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, local_files_only=True,
                                                 dtype=torch.bfloat16, **kwargs)
    if tp == 1:
        model.to(device)
    span = placement.partition_head(model) if args.vocabulary_head == "sharded" else None
    _sync(device)
    startup = placement.maximum(perf_counter() - startup, device)

    adapter = ModelAdapter(model, tokenizer, vocab_range=span)
    context = _context(cells[0], adapter)
    if public:
        from flash_core_eval.data import CORE_TASKS, stock_artifact
        args.artifact, config = stock_artifact(CORE_TASKS, None)

    def read(cache):
        return load_prepared(args.artifact, config, tokenizer=tokenizer,
                             backend=args.reader, strict=True, cache_dir=cache,
                             max_context=context)

    read.root = Path(".tmp/codex/benchmark")
    read.root.mkdir(parents=True, exist_ok=True)
    output = args.evidence.open("x", buffering=1) if args.evidence and placement.rank == 0 else nullcontext()
    with output as stream, placement.cache_directory(read.root) as cache:
        read.full_source = partial(read, cache)
        dataset = read(None if public else cache)
        def write(event):
            print(json.dumps(event, allow_nan=False), file=stream)
        records = benchmark(adapter, tokenizer, dataset, cells, repeats=args.repeats, warmups=args.warmups,
                            placement=placement, profile=args.profile, reload=None if public else read,
                            progress=write if stream else None,
                            peak_tflops=study.get("environment", {}).get("peak_tflops"))
    if placement.rank == 0:
        from importlib.metadata import version
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                  text=True, capture_output=True).stdout.strip() or None
        provenance = dict(checkpoint=checkpoint.hexdigest(), clearance=approved, startup_s=startup,
                          reader=args.reader, revision=revision, transformers=version("transformers"),
                          accelerator=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
        if public:
            provenance.update(source="stock", population=len(set(dataset.question_ids)))
        if args.model is not None:
            provenance.update(model=args.model, model_revision=args.checkpoint.name)
        for record in records:
            print(json.dumps(record | provenance, allow_nan=False))
        if any("failure" in record for record in records):
            raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, ImportError, OSError, KeyError) as error:
        if int(os.getenv("RANK", "0")) == 0:
            print(json.dumps(dict(failure=type(error).__name__, reason=str(error))))
        raise SystemExit(1) from error
