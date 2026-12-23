"""Optional PyTorch operator and launch attribution on a separate evaluation."""
from collections import Counter
from contextlib import nullcontext

import torch

from benchmarks.observe import observe


def profile(plan, device, execute):
    if device.type not in ("cpu", "cuda"):
        return {"unavailable": "PyTorch operator capture requires CPU or CUDA"}
    from torch.profiler import profile as capture, ProfilerActivity, record_function
    from flash_core_eval.scoring import _BatchScorer
    scopes = {"aten::scaled_dot_product_attention": "attention",
              "core.attention": "attention", "core.output": "output"}
    entries = {_BatchScorer.flush_head.__code__: "core.output", _BatchScorer.score_batch.__code__: "core.output"}
    if not callable(plan):
        entries.update({step.attention.__code__: "core.attention" for step in plan._plan.forwards if step.attention})
    active = {}

    def mark(frame, event, result):
        if frame.f_code in entries:
            if event == "call":
                if frame.f_code is _BatchScorer.flush_head.__code__ and not frame.f_locals["self"].pending:
                    return
                scope = active[frame] = record_function(entries[frame.f_code])
                scope.__enter__()
            elif event == "return" and frame in active:
                active.pop(frame).__exit__(None, None, None)

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with capture(activities=activities, profile_memory=callable(plan)) as trace:
        with nullcontext() if callable(plan) else observe(mark):
            execute()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    operators = {e.key: dict(calls=e.count, self_cpu_us=e.self_cpu_time_total,
                             self_device_us=e.self_device_time_total)
                 for e in trace.key_averages() if e.key in scopes or e.key in
                 ("aten::_log_softmax", "aten::argmax", "aten::item", "aten::_to_copy")
                 or "nccl" in e.key.lower() or "c10d" in e.key}
    if callable(plan):
        # Direct children separate the model, cast, normalization and final
        # host copy. CUDA runtime calls overlap their enclosing operations.
        events = trace.events()
        probe = []
        for scope in events:
            if scope.name != "lighteval.probe":
                continue
            for e in [scope, *scope.cpu_children]:
                probe.append(dict(name=e.name, cpu_us=e.cpu_time_total, device_us=e.device_time_total,
                                  cpu_bytes=e.cpu_memory_usage, device_bytes=e.device_memory_usage))
            for e in events:
                if e.name.startswith(("cudaMemcpy", "cudaMalloc", "cudaFree")) or "Synchronize" in e.name:
                    if scope.time_range.start <= e.time_range.start < scope.time_range.end:
                        probe.append(dict(name=e.name, cpu_us=e.cpu_time_total))
        return dict(probe_events=probe, operators=operators)
    if device.type == "cpu":
        return dict(operators=operators)
    events = trace.events()
    # Attribute each launch once, including nested projection flushes.
    times, launches = Counter(), Counter()
    covered = set()
    for event in events:
        if not event.kernels:
            continue
        parent = event
        while parent is not None and parent.name not in scopes:
            parent = parent.cpu_parent
        if parent is None:
            continue
        # A custom op may call SDPA internally. Charge its enclosing scope.
        outer = parent.cpu_parent
        while outer is not None:
            if outer.name in scopes:
                parent = outer
            outer = outer.cpu_parent
        for kernel in event.kernels:
            if kernel.name.startswith(("Memcpy", "Memset")):
                continue
            covered.add(parent.id)
            times[scopes[parent.name]] += kernel.duration
            launches[scopes[parent.name]] += 1
    def top_level(event):
        parent = event.cpu_parent
        while parent is not None:
            if parent.name in scopes:
                return False
            parent = parent.cpu_parent
        return True

    expected = [e for e in events if e.name in scopes and top_level(e)]
    model = plan._plan.adapter.model
    layers = len(model.model.layers if hasattr(model, "model") else model.blocks)
    if (sum(scopes[e.name] == "attention" for e in expected) != layers * len(plan._plan.forwards)
            or not launches["attention"] or not launches["output"] or any(e.id not in covered for e in expected)):
        return dict(operators=operators, unavailable="incomplete attention or output kernel correlation")
    return dict(operators=operators, kernel_us=dict(times), launches=dict(launches))
