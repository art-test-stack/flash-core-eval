"""Untimed checks against the real preparation, Transformer and score reductions."""
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from hashlib import sha256
from inspect import getclosurevars
import sys

import torch

from flash_core_eval import ModelAdapter, scoring
from flash_core_eval.batching import batch_limits
from flash_core_eval.attention import _validate_layout, shared_prefix_attn
from benchmarks.metrics import Evidence
from benchmarks.reference import diagnostic_scores


def signature(evaluator):
    """Fingerprint actual prepared tensors after the timer, without executing a model."""
    h = sha256()

    def add(t):
        if isinstance(t, torch.Tensor):
            h.update(str((t.dtype, tuple(t.shape))).encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(t, (list, tuple)):
            h.update(f"[{len(t)}]".encode())
            for item in t:
                add(item)
        else:
            h.update((repr(t) + ",").encode())

    coverage = evaluator._plan.coverage
    add((coverage.question_ids, coverage.choice_rows, coverage.options, coverage.lm_rows))
    for step in evaluator._plan.forwards:
        unique, plan = step.unique, step.plan
        op = step.attention
        if op:
            owner = getclosurevars(op).nonlocals.get("self")
            add((op.__qualname__, getattr(owner, "name", None)))
        add((step.input_ids, step.positions, step.logical, step.segments, unique,
             plan.lm_pairs, plan.lm_parts, plan.lm_map, plan.full_states))
        for p in plan.passes:
            add((p.mode, p.rows, p.pairs, p.states, p.indices, [(span, events, pairs) for span, events, pairs, _ in p.chunks]))
    return h.hexdigest()


@contextmanager
def observe(callback):
    """Confine call/return observation to this thread and restore the caller's profiler."""
    previous = sys.getprofile()
    if previous is not None:
        raise ValueError("qualification needs an idle Python profiler")
    sys.setprofile(callback)
    try:
        yield
    finally:
        sys.setprofile(previous)


def _paths(step, batch, rows, cell):
    """Reconstruct visible row paths, including shared roots and omitted targets."""
    ids = step.input_ids.flatten().tolist()
    positions = step.positions.flatten().tolist()
    width = step.input_ids.shape[-1]
    if step.segments is not None:
        _validate_layout(step.segments, step.logical.flatten(), width, None)
        segments = step.segments.tolist()
        if not cell.get("share_prefix", True) and any(s[2] for s in segments):
            raise ValueError("unexpected shared attention path")
    else:
        segments = None
    paths, occupied = [], set()
    for m in batch.row_meta:
        row = rows.get((m.question_id, m.option))
        if row is None or (row.kind, row.task, row.gold, row.score_start, row.score_end) != (
                m.kind, m.task, m.gold, m.score_start, m.score_end):
            raise ValueError("question, option or scoring span changed")
        stop = len(row.token_ids)
        if segments is None:
            if row.question_id in getattr(batch, "collapsed", ()):
                stop = row.score_start
            start = m.segment * width
            path = list(range(start, start + stop))
        else:
            start, end, prefix, *parent = segments[m.segment]
            root = segments[parent[0]][0] if prefix and parent else 0
            path = list(range(root, root + prefix)) + list(range(start, end))
            if len(segments[0]) == 4 and cell.get("omit_suffix", True):
                stop = row.score_end - 1
        if (len(path) != stop or not path or path[-1] >= len(ids)
                or [ids[j] for j in path] != list(row.token_ids[:stop])
                or [positions[j] for j in path] != list(range(stop))):
            raise ValueError("incorrect input, position or attention path")
        occupied.update(path)
        paths.append([(path[t-1], row.token_ids[t]) for t in range(m.score_start, m.score_end)])
    if segments is not None and len(occupied) != len(ids):
        raise ValueError("unowned packed positions")
    if segments is None and any(t != batch.pad_token_id for j, t in enumerate(ids) if j not in occupied):
        raise ValueError("unexpected ordinary padding")
    return paths, segments, len(occupied)


def _route(cell, segments):
    name = cell["attention_backend"]
    if cell.get("routing") == "by_question_type" and segments is None:
        return "native"
    if cell.get("routing") == "adaptive" and not any(s[3] >= 0 and s[1] > s[0] for s in segments):
        return "fa3-varlen" if name == "direct-fa3" else "fa4-varlen"
    return name


class Observation:
    def __init__(self, adapter, cell):
        self.adapter, self.cell = adapter, cell
        self.effective = dict(attn_implementation=adapter.capabilities.attn_impl)
        self.sizing = {}
        self.batches, self.trunks, self.reductions, self.greedy = [], [], [], []
        self.calls, self.dots = Counter(), Counter()
        self.layers = len(adapter.model.model.layers if hasattr(adapter.model, "model") else adapter.model.blocks)
        self.dispatch = []
        self.shapes, self.inputs, self.plans, self.head_shapes = [], [], [], []
        self.kernels = defaultdict(list)
        self.compiled = cell.get("compile", "off") != "off"
        self.native = adapter.capabilities.attn_impl
        self.flash = None
        if self.native == "flash_attention_4":
            from flash_attn.cute import flash_attn_func
            self.flash = flash_attn_func.__code__

    def preparation(self, frame, event, result):
        if event == "return" and frame.f_code is scoring._plan_scores.__code__:
            self.batches.append(frame.f_locals["batch"])
        elif event == "return" and frame.f_code is batch_limits.__code__ and result is not None:
            cfg = frame.f_locals["cfg"]
            self.effective.update({k: getattr(cfg, k) for k in (
                "strategy", "batch_size", "attention_backend", "scoring", "direct_schedule",
                "max_questions_per_forward", "share_prefix", "omit_suffix", "routing", "residency",
                "max_predictor_states", "seed")})
            self.effective["max_seq_len"] = frame.f_locals["ctx"]
            bound = frame.f_locals["scoring"]
            self.effective["scoring_backend"] = {
                k: getattr(bound, k).name for k in ("candidate", "conditional", "greedy")}
        elif event == "return" and frame.f_code.co_name == "setup_batching" and result is not None:
            self.sizing.update(max_inputs=result[0], input_limits=result[1], max_batch_tokens=result[2])

    def execution(self, frame, event, result):
        code = frame.f_code
        if event == "call" and code is scoring._BatchScorer.score_batch.__code__:
            f = frame.f_locals
            plan = f["plan"]
            self.plans.append(plan)
            if plan.lm_pairs is not None:
                hidden = f["hidden"]
                self.greedy.append(hidden[plan.lm_pairs[:, 0].to(hidden.device)].detach().cpu())
        if event == "c_return":
            if result is torch.nn.functional.scaled_dot_product_attention:
                self.calls["sdpa"] += 1
        if event != "return" or result is None:
            return
        if code is ModelAdapter._forward.__code__:
            f = frame.f_locals
            self.trunks.append((f["input_ids"], f["positions"], f["attention_op"], f["segments"]))
            self.dispatch.append(self.calls.copy())
        elif code is torch.nn.functional.log_softmax.__code__ and frame.f_back.f_code.co_name == "_loglikelihood_tokens":
            logits = frame.f_locals["input"]
            dtypes = dict(logits=str(logits.dtype), log_softmax=str(result.dtype),
                          autocast=torch.is_autocast_enabled(logits.device.type))
            if self.effective.setdefault("normalization", dtypes) != dtypes:
                raise ValueError("provider normalization precision changed between batches")
            self.calls["log_softmax"] += 1
        elif code is self.flash:
            self.calls["flash_attention_4"] += 1
        elif code.co_name == "eager_attention_forward":
            self.calls["eager"] += 1
        elif code is shared_prefix_attn.__code__:
            self.calls["torch"] += 1
        elif code.co_name == "op" and frame.f_globals.get("__name__") == "flash_core_eval.attention":
            name = "metal" if code.co_qualname.startswith("MetalAttentionBackend.") else frame.f_locals["self"].name
            self.calls[name] += 1
        elif frame.f_globals.get("__name__") == scoring.__name__:
            f = frame.f_locals
            if code is scoring._option_means.__code__:
                self.reductions.append((f["event_scores"], result))
            elif code is scoring._greedy.__code__:
                self.calls["greedy", "torch"] += len(result[1])
            elif code is scoring._nll_from_projected.__code__:
                self.calls["conditional", "torch"] += len(result)
            elif code is scoring.NativeHead.project.__code__ and f["rows"] is None:
                self.dots["full_vocab_states"] += len(result)
            elif code is scoring.NativeHead._linear.__code__ and f["r"] is not None:
                self.dots["candidate_dots"] += result.numel()
                self.calls["candidate_projection"] += 1
            elif code.co_name == "event_scores":
                name = f["self"].name
                rank = f["mode"] == "rank"
                if rank or name != "torch":
                    self.calls["candidate" if rank else "conditional", name] += len(result)
                if name != "torch" and not rank:
                    self.dots["full_vocab_states"] += len(f["hidden"])
                if name == "cuda":
                    self.dots["candidate_dots"] += len(result)
                    self.calls["candidate_projection"] += int(rank)
            elif code.co_name == "lm_argmax" and "self" in f:
                self.calls["greedy", f["self"].name] += len(result)
                self.dots["full_vocab_states"] += len(result)

    def _cuda_scope(self, frame, event, result):
        # Correlate each invocation, even if two routes use the same kernel family.
        code = frame.f_code
        if event == "call":
            name = None
            if code is self.flash:
                name = "flash_attention_4"
            elif code.co_name == "op" and frame.f_globals.get("__name__") == "flash_core_eval.attention":
                name = frame.f_locals["self"].name
            elif code.co_name in ("event_scores", "lm_argmax") and frame.f_globals.get("__name__") == scoring.__name__:
                f = frame.f_locals
                if "self" in f and f["self"].name != "torch":
                    name = "greedy" if code.co_name == "lm_argmax" else (
                        "candidate" if f["mode"] == "rank" else "conditional")
            if name:
                scope = self.active[frame] = torch.profiler.record_function("qualify." + name)
                scope.__enter__()
        elif event == "return" and frame in self.active:
            self.active.pop(frame).__exit__(None, None, None)
        self.execution(frame, event, result)

    def evaluate(self, plan, run):
        model = self.adapter.model
        module = model.model if hasattr(model, "model") else model.embeds

        def completed(_, args, kwargs, output):
            ids = args[0] if args else kwargs["input_ids"]
            self.shapes.append(tuple(ids.shape))
            self.inputs.append(ids.detach().cpu())
            if not callable(plan) and hasattr(model, "model"):
                steps = plan._plan.forwards
                pos = kwargs.get("position_ids")
                if pos is None or not torch.equal(pos.cpu(), steps[len(self.shapes)-1].logical.cpu()):
                    raise ValueError("model received different input positions")

        def projected(_, args, output):
            self.head_shapes.append(tuple(output.shape[:-1]))

        requested = self.cell.get("scoring_backend", "torch")
        scorers = requested.values() if isinstance(requested, dict) else [requested]
        specialized = (self.native == "flash_attention_4" or self.compiled
                       or self.cell.get("attention_backend", "native") not in ("native", "torch")
                       or any(name != "torch" for name in scorers))
        capture = self.adapter.device.type == "cuda" and specialized
        self.active = {}
        full = hasattr(plan, "_benchmark_full_source")
        # A Python hook inside a compiled graph would change what gets compiled.
        hook = None if self.compiled else module.register_forward_hook(completed, with_kwargs=True)
        head = None
        try:
            if callable(plan):
                head = model.lm_head.register_forward_hook(projected)
            with torch.profiler.profile() if capture else nullcontext() as trace:
                callback = self._cuda_scope if capture else self.execution

                def observe_full(frame, event, value):
                    self.preparation(frame, event, value)
                    callback(frame, event, value)

                with observe(observe_full if full else callback):
                    result = run(plan)
                if capture:
                    torch.cuda.synchronize(self.adapter.device)
            if trace:
                events = trace.events()
                scopes = {e.id: [] for e in events if e.name.startswith("qualify.")}
                for event in events:
                    if event.id in scopes:
                        self.kernels[event.name.removeprefix("qualify.")].append(scopes[event.id])
                    if not event.kernels:
                        continue
                    parent = event
                    while parent is not None and parent.id not in scopes:
                        parent = parent.cpu_parent
                    if parent is not None:
                        scopes[parent.id].extend(k.name.lower() for k in event.kernels)
                if self.compiled:
                    self.kernels[self.native] = [[k.name.lower() for e in events for k in e.kernels]]
            if self.compiled:
                self.shapes = [tuple(ids.shape) for ids, *_ in self.trunks]
            if callable(plan) and self.head_shapes != self.shapes:
                raise ValueError("provider full-vocabulary projections differ from completed forwards")
            if self.cell.get("softmax_dtype") == "native" and self.calls["log_softmax"] != len(result.load["input_shapes"]):
                raise ValueError("missing native normalization evidence")
            return result
        finally:
            if hook is not None:
                hook.remove()
            if head is not None:
                head.remove()

    def require_kernels(self, operation, markers, minimum=1):
        matches = [sum(any(m in name for m in markers) for name in kernels)
                   for kernels in self.kernels[operation]]
        if sum(matches) < minimum or not all(matches):
            raise ValueError(f"incomplete CUDA launch evidence for {operation} {markers}")
        return sum(matches)

    def attention(self, routes, probes=()):
        layers = self.layers
        launches = {}
        for route, n in routes.items():
            entry = self.native if route == "native" else route
            calls = self.calls[entry]
            if self.adapter.device.type == "cuda" and (entry not in ("sdpa", "eager", "torch") or self.compiled):
                markers = ("branch_forward",) if entry == "direct-fa3" else ("flash_fwd", "flashattn", "flash_attn", "fmha")
                if self.compiled and entry == "sdpa":
                    markers += ("scaled_dot_product", "efficient_attention")
                launches[route] = self.require_kernels(entry, markers, layers*n)
            if self.compiled:
                if route not in launches:
                    raise ValueError("compiled attention requires correlated CUDA evidence")
                calls = launches[route]
                self.calls[entry] = calls
            if not layers*n <= calls <= layers*(n + len(probes)):
                raise ValueError(f"{entry} dispatch mismatch ({calls} calls for {layers*n} scored layers)")
        return dict(routes=dict(routes), launches=launches, calls={r: self.calls[self.native if r == "native" else r] for r in routes})

    @torch.no_grad()
    def flash_evidence(self, evaluator, rows):
        steps = evaluator._plan.forwards
        if any(len(steps) != len(seen) for seen in (self.batches, self.trunks, self.shapes, self.plans)):
            raise ValueError("missing Transformer forward or scoring plan")
        geometry, shapes, samples = [], [], {}
        routes, expected = Counter(), Counter()
        unpadded = 0
        reductions, greedy = iter(self.reductions), iter(self.greedy)
        for i, (step, batch, (ids, pos, op, layout)) in enumerate(zip(steps, self.batches, self.trunks)):
            if (self.shapes[i] != tuple(step.input_ids.shape) or op is not step.attention
                    or not torch.equal(ids.cpu(), step.input_ids.cpu()) or not torch.equal(pos.cpu(), step.logical.cpu())):
                raise ValueError("executed inputs differ from preparation")
            if ((layout is None) != (step.segments is None)
                    or layout is not None and not torch.equal(layout.cpu(), step.segments.cpu())):
                raise ValueError("executed attention layout differs from preparation")
            if not self.compiled and not torch.equal(self.inputs[i], ids.cpu()):
                raise ValueError("model received different input tokens")
            paths, segments, occupied = _paths(step, batch, rows, self.effective)
            route = _route(self.effective, segments)
            entry = self.native if route == "native" else route
            calls = self.dispatch[i][entry] - (self.dispatch[i-1][entry] if i else 0)
            if (op is None) != (route == "native") or (not self.compiled and calls != self.layers):
                raise ValueError("attention dispatch mismatch")
            routes[route] += 1
            unique, plan = step.unique, step.plan
            if self.plans[i] is not plan:
                raise ValueError("executed scoring plan differs from preparation")
            keys = unique.tolist()
            members = batch.row_map
            geometry.append(dict(rows=members, width=ids.shape[1], segments=segments,
                                 row_segments=[m.segment for m in batch.row_meta]))
            n = ids.shape[0] if segments is None else sum(s[2] == 0 for s in segments)
            unpadded += occupied
            shapes.append((n, Counter(q for q, _ in members), ids.numel()))
            for p in plan.passes:
                states = keys if p.states is None else [keys[j] for j in p.states.tolist()]
                actual = [(states[j], t) for j,t in p.pairs.tolist()]
                if actual != [pair for r in p.rows for pair in paths[r]]:
                    raise ValueError("scoring predictor or target changed")
                expected["candidate" if p.mode == "rank" else "conditional"] += len(actual)
                events, means = next(reductions, (None, None))
                if events is None or len(events) != len(actual) or len(means) != len(p.rows):
                    raise ValueError("missing option reduction")
                chunks = events.split([len(paths[r]) for r in p.rows])
                for r, mean, losses in zip(p.rows, means.tolist(), chunks):
                    samples[members[r]] = (i, r, p.mode, mean, losses.tolist())
            if plan.lm_pairs is not None:
                lm = [r for r,m in enumerate(batch.row_meta) if m.kind == "lm"]
                actual = [(keys[j], t) for j,t in plan.lm_pairs.tolist()]
                if actual != [pair for r in lm for pair in paths[r]]:
                    raise ValueError("greedy target or predictor changed")
                expected["greedy"] += len(plan.lm_map[0])
                # Greedy production evaluation computes no LM NLL. Project only
                # captured LM states, after execution and outside observation.
                hidden = next(greedy, None)
                if hidden is None or len(hidden) != len(actual):
                    raise ValueError("missing greedy predictor states")
                losses = []
                for part in hidden.split(evaluator._plan.config.max_predictor_states):
                    logits = self.adapter.head(part.to(self.adapter.device), upcast=True)
                    target = plan.lm_pairs[len(losses):len(losses)+len(part), 1].to(logits.device)
                    nll, _ = diagnostic_scores(logits, target, self.adapter, evaluator._plan.mesh.tp)
                    losses.extend(nll.tolist())
                    del logits
                offset = 0
                for r in lm:
                    values = losses[offset:offset+len(paths[r])]
                    samples[members[r]] = (i, r, "lm", sum(values)/len(values), values)
                    offset += len(values)
        if next(reductions, None) is not None or next(greedy, None) is not None:
            raise ValueError("extra option reduction")
        if len(samples) != sum(len(b.row_meta) for b in self.batches):
            raise ValueError("duplicate or missing scored option")
        requested = self.cell.get("scoring_backend", "torch")
        operations = {op: requested.get(op, "torch") if isinstance(requested, dict) else requested
                      for op in ("candidate", "conditional", "greedy")}
        launches = {}
        for op, name in operations.items():
            if (self.effective["scoring_backend"][op] != name
                    or expected[op] != self.calls[op, name]):
                raise ValueError(f"missing or incorrect {op} scoring dispatch")
            if expected[op] and name != "torch":
                markers = ("_project_tiles",) if name == "triton" else ({
                    "candidate": "candidate_dot_kernel", "conditional": "state_lse_kernel",
                    "greedy": "state_argmax_kernel"}[op],)
                launches[op] = self.require_kernels(op, markers)
                if name == "cuda" and op == "conditional":
                    launches[op] += self.require_kernels(op, ("candidate_dot_kernel",))
        if expected["candidate"] and not self.calls["candidate_projection"]:
            raise ValueError("no candidate-only projection")
        return dict(geometry=geometry, shapes=shapes, unpadded=unpadded, samples=samples,
                    attention=self.attention(routes), scoring=dict(operations=operations, events=dict(expected), launches=launches),
                    dots=dict(self.dots))


def audit(result, reference, shards, mode):
    """Keep public decisions. Only LM losses need a separate native projection."""
    samples = {}
    for replica, shard in enumerate(shards):
        for key, sample in shard["samples"].items():
            if key in samples:
                raise ValueError("duplicate option across replicas")
            samples[key] = (replica, *sample)
    records = []
    for a in reference.audit:
        q = a.question_id
        scores, events, locations, kinds = [], [], [], set()
        for option in a.option_ids:
            sample = samples.pop((q, option), None)
            if sample is None:
                raise ValueError("missing question or option")
            replica, i, r, kind, mean, losses = sample
            kinds.add(kind)
            locations.append((replica, i, r))
            scores.append(mean)
            if kind != "rank":
                events.extend(losses)
        if len(kinds) != 1:
            raise ValueError("inconsistent scoring within question")
        winner, correct = result.decisions[q]
        records.append(replace(a, winner=winner, correct=correct, batch_rows=locations, option_scores=scores,
                               event_nlls=events, greedy_tokens=result.predictions.get(q, []),
                               score_kind="ranking_proxy" if kind == "rank" else "nll",
                               score_source="diagnostic LM projection" if kind == "lm" else "observed"))
    if samples:
        raise ValueError("unexpected question or option")
    return Evidence(result.per_task, result.config, records, result.decisions, result.predictions,
                    result.skipped, result.cropped, result.selection, mode)
