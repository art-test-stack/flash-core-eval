"""Synchronize accelerator work and time the same callable for every evaluator."""
from statistics import median
from time import perf_counter

import torch


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def measure(device, operation):
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    result = operation()
    sync(device)
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    return result, elapsed, peak


def timings(samples, questions):
    seconds = median(samples)
    return dict(seconds=seconds, samples_s=samples, questions_s=questions / seconds)


def run(prepare, device, data, *, sample, warmups, repeats, fresh):
    """Warm separately, then optionally pair each fresh call with its prepared call."""
    if warmups:
        warm = prepare(sample)
        for _ in range(warmups):
            warm()
        del warm
    def first():
        plan = prepare(data)
        return plan, plan()

    cold, reused, peaks = [], [], []
    reference = None
    evaluate = None if fresh else prepare(data)
    for _ in range(repeats):
        if fresh:
            evaluate = None  # Release the previous plan before resetting peak memory.
            (evaluate, initial), elapsed, peak = measure(device, first)
            cold.append(elapsed)
            peaks.append(peak)
        result, elapsed, peak = measure(device, evaluate)
        reused.append(elapsed)
        peaks.append(peak)
        if reference is None:
            reference = result
        for output in (initial, result) if fresh else (result,):
            if any(output[k] != reference[k] for k in ("decisions", "predictions")):
                raise ValueError("inconsistent results across measured passes")
    n = len(result["decisions"])
    result["reused"] = timings(reused, n)
    if fresh:
        result["fresh"] = timings(cold, n)
    result["seconds"] = result["reused"]["seconds"]
    result["questions_per_second"] = result["reused"]["questions_s"]
    if "probe_seconds" in result and repeats == 1:
        result["seconds_without_probes"] = reused[0] - result["probe_seconds"]
    result["peak_bytes"] = max(peaks) if device.type == "cuda" else None
    return result
