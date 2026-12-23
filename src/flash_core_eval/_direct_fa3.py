"""Prepared traversal for the experimental direct Hopper forward.

This module does not substitute a stock or masked attention implementation.
"""
from dataclasses import dataclass

UPSTREAM = "0816ef12f424c6ec94b057a72c275b14f6e6edb2"


@dataclass(frozen=True)
class Fragment:
    segment: int
    kv_head: int
    query_start: int
    query_stop: int
    fold: int
    root: tuple[int, int]
    private: tuple[int, int]

    def query(self, row):
        """Invert a packed row into its physical position and query head."""
        if not self.query_start <= row < self.query_stop:
            raise ValueError("row outside fragment")
        return self.private[0] + row // self.fold, self.kv_head * self.fold + row % self.fold


def schedule(segments, *, heads, kv_heads, head_dim, tile=128, folded=False):
    """Build persistent fragments from [start, stop, prefix length, parent].

    Roots stay unpacked. Children may fold heads that share one KV head.
    Tile size is a scheduling parameter, never a change to causal visibility.
    """
    if head_dim not in (64, 128) or tile not in (64, 128):
        raise ValueError("unsupported head dimension or query tile")
    if min(heads, kv_heads) < 1 or heads % kv_heads:
        raise ValueError("query heads must be a positive multiple of KV heads")
    rows = [tuple(map(int, row)) for row in segments]
    end = 0
    result = []
    for i, row in enumerate(rows):
        if len(row) != 4:
            raise ValueError("segments require four columns")
        start, stop, prefix, parent = row
        if start != end or stop < start or (parent == -1 and stop == start):
            raise ValueError("segments must partition contiguous storage with nonempty roots")
        if parent == -1:
            if prefix:
                raise ValueError("root prefix must be zero")
            root = (start, start)
        else:
            if not 0 <= parent < i or rows[parent][3] != -1:
                raise ValueError("child parent must be an earlier root")
            root = rows[parent][:2]
            if prefix != root[1] - root[0]:
                raise ValueError("child must see its entire root")
        fold = heads // kv_heads if folded and parent != -1 else 1
        # Unfolded fragments are enumerated per query head.
        for head in range(kv_heads if fold > 1 else heads):
            for q in range(0, (stop - start) * fold, tile):
                result.append(Fragment(i, head, q, min(q + tile, (stop-start)*fold), fold, root, (start, stop)))
        end = stop
    if not rows:
        raise ValueError("empty layout")
    return tuple(result)


def visible(fragment, row, *, window=None):
    """Exact visible physical positions for a packed query row, for CPU audit."""
    position, _ = fragment.query(row)
    prefix = fragment.root[1] - fragment.root[0]
    logical = prefix + position - fragment.private[0]
    first = 0 if window is None else max(0, logical - window + 1)
    if window is not None and (type(window) is not int or window < 1):
        raise ValueError("window must be a positive logical width")
    return tuple(k for k in range(*fragment.root) if k-fragment.root[0] >= first) + tuple(
        k for k in range(fragment.private[0], position+1)
        if prefix+k-fragment.private[0] >= first)


DESIGNS = ("one 128", "one 64", "paired 64", "paired 64 narrow",
           "split packed prefix", "GQA 128", "GQA 128 narrow",
           "GQA paired", "GQA paired narrow")


def worklists(segments, heads, kv_heads, head_dim, design):
    """Two 64-row consumers per CTA, optionally sharing the prompt load.

    Descriptors contain physical origin, prompt origin and length, head base,
    fold, first packed row, valid rows, and offset into split scratch (or -1).
    Empty option suffixes retain their predictor but need no query work.
    """
    from collections import defaultdict
    if design not in DESIGNS:
        raise ValueError("unknown direct traversal")
    rows = [tuple(map(int, row)) for row in segments]
    paired = "paired" in design
    split = design == "split packed prefix"
    folded = design.startswith("GQA")
    fragments = schedule(rows, heads=heads, kv_heads=kv_heads, head_dim=head_dim,
                         tile=64 if paired or split or design == "one 64" else 128, folded=folded)
    groups = defaultdict(list)
    scratch = 0
    offsets = {}
    for i, (start, end, _, parent) in enumerate(rows):
        if parent >= 0:
            offsets[i] = scratch
            scratch += end - start
    for f in fragments:
        start, _, prefix, parent = rows[f.segment]
        head = f.kv_head * f.fold
        # All roots use the same 128 policy. Combine contiguous 64s below.
        key = parent, head, f.fold
        if parent < 0:
            key = -1, head, f.segment
        for first in range(f.query_start, f.query_stop, 64):
            groups[key].append((start, f.root[0], prefix, head, f.fold, first,
                                min(64, f.query_stop-first), offsets[f.segment] if split and prefix else -1))

    work, packed = [], []
    def emit(target, parts, mode):
        # mode 0 shares both regions, 1 shares only the prefix, 2 uses one WG.
        step = 1 if mode == 2 else 2
        for i in range(0, len(parts), step):
            a = parts[i]
            b = parts[i+1] if step == 2 and i+1 < len(parts) else (*a[:6], 0, a[7])
            target.append((*a, *b, mode))

    for (parent, head, _), parts in groups.items():
        if parent < 0:
            emit(work, parts, 0)
        elif split:
            emit(work, parts, 2)
            # Concatenate query *coordinates* only, never gather Q or KV.
            first, last = parts[0], parts[-1]
            n = last[0] + last[5] + last[6] - first[0]
            if n != sum(x[6] for x in parts):
                raise ValueError("split prefix needs contiguous siblings")
            emit(packed, [(*first[:5], i, min(64, n-i), first[7])
                          for i in range(0, n, 64)], 0)
        elif paired or design == "one 64":
            emit(work, parts, 1 if paired else 2)
        else:
            from itertools import groupby
            for _, branch in groupby(parts, key=lambda x: x[0]):
                emit(work, list(branch), 0)
    return work, packed, scratch if split else 0


def bind(segments, *, heads, kv_heads, head_dim, device, design, dtype=None):
    """Prepare once. Import the offline-built extension without JIT or fallback."""
    import math
    import torch
    import core_eval_direct_sm90 as ext

    device = torch.device(device)
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        raise ValueError("direct traversal requires SM90")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if segments.device.type != "cpu" or segments.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer CPU layout")
    rows = segments.tolist()
    work, prefix, scratch = worklists(rows, heads, kv_heads, head_dim, design)
    length = rows[-1][1]
    if length * heads >= 2**31 or length <= 0:
        raise ValueError("query index out of range")
    jobs = torch.tensor(prefix + work, device=device, dtype=torch.int32)
    count = len(prefix)
    narrow = design.endswith("narrow")

    def forward(q, k, v, *, scale, window=None, softcap=None):
        if window is not None and (type(window) is not int or not 1 <= window < 2**31):
            raise ValueError("expected positive logical window")
        left = -1 if window is None else window - 1
        if count and left != -1:
            raise ValueError("unsupported sliding window for this schedule")
        cap = 0. if softcap is None else float(softcap)
        if not math.isfinite(cap) or cap < 0 or not math.isfinite(scale) or scale <= 0:
            raise ValueError("invalid attention parameters")
        if dtype is not None and dtype != q.dtype:
            raise ValueError("compute dtype changed")
        for t, h in ((q, heads), (k, kv_heads), (v, kv_heads)):
            if (t.shape != (length, h, head_dim) or not t.is_contiguous() or t.device != device
                    or t.dtype != q.dtype or t.data_ptr() % 16 or t.requires_grad):
                raise ValueError("expected aligned, contiguous inference tensors on the bound device")
        if version is not None and jobs._version != version:
            raise ValueError("schedule modified")
        return ext.forward(q, k, v, jobs, count, scratch, narrow, scale, left, cap)

    # Inference tensors have no version counters. Keep the table private instead.
    version = None if jobs.is_inference() else jobs._version
    return forward
