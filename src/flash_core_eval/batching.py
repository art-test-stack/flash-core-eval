"""Conservative preparation-time packing limits, independent of task identity."""
from collections import defaultdict
from math import isqrt

import torch

from .layout import MAX_LOGICAL_CONTEXT, MAX_ROWS_PER_FORWARD, _can_collapse, _crop_row, _packed_cost


def _device_budget(adapter, cfg, scoring, native_width, events, width, intermediate, heads, kv_heads, dim,
                   available_bytes=None):
    """Return the temporary-memory ceiling in token positions."""
    device = adapter.device
    if device.type == "cpu":
        return MAX_LOGICAL_CONTEXT * MAX_ROWS_PER_FORWARD
    vocab = adapter.vocab_size if adapter.vocab_range is None else adapter.vocab_range[1] - adapter.vocab_range[0]
    size = adapter.compute_dtype.itemsize
    if device.type == "cuda":
        free = torch.cuda.mem_get_info(device)[0] if available_bytes is None else available_bytes
    else:
        free = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()

    # Free memory already excludes the model and optimizer. Reserve half for
    # allocator variation, persistent schedules and workspaces outside the trunk.
    budget = free // 2
    if adapter.capabilities.head_dtype != adapter.compute_dtype:
        budget -= width * vocab * size
    # Torch keeps full FP32 logits and reductions. Tiled providers keep partials.
    dense = "torch" in (scoring.conditional.name, scoring.greedy.name)
    budget -= min(events, cfg.max_predictor_states) * (width * size + (12 if dense else 1) * vocab)
    # Live residuals, Q/K/V, gated MLP and scratch. Layers reuse these buffers.
    linear = size * (8 * width + (heads + 2 * kv_heads) * dim + 3 * intermediate)
    if cfg.attention_backend == "torch":
        # The portable reference materializes scores over the flattened layout.
        quadratic = 12 * heads + 2
        tokens = (isqrt(linear**2 + 4 * quadratic * max(0, budget)) - linear) // (2 * quadratic)
    else:
        linear += native_width * (12 * heads if adapter.capabilities.attn_impl == "eager" else 4)
        tokens = max(0, budget) // linear
    return tokens


def _local_limits(adapter, cfg, scoring, rows, ctx, available_bytes):
    """Check cropped input widths and collect explicit per-task limits."""
    config = getattr(adapter.model, "config", None)
    width = adapter.lm_head.weight.shape[1]
    heads = getattr(config, "num_attention_heads", getattr(config, "n_heads", 1))
    kv_heads = getattr(config, "num_key_value_heads", getattr(config, "n_kv_heads", heads))
    dim = getattr(config, "head_dim", None) or getattr(config, "d_head", None) or width // heads
    intermediate = getattr(config, "intermediate_size", getattr(config, "d_ffn", 4 * width))
    if cfg.device_mesh.tp_size > 1:
        heads, kv_heads, intermediate = adapter._local_geometry(heads, kv_heads, dim, intermediate)
    groups = defaultdict(list)
    for row in rows:
        groups[row.question_id].append(_crop_row(row, ctx))
    limits = {} if isinstance(cfg.batch_size, dict) else None
    expanded = cfg.max_rows
    if adapter.device.type != "cuda":
        expanded = min(expanded or MAX_ROWS_PER_FORWARD, MAX_ROWS_PER_FORWARD)
    required = native_width = events = 0
    for qid, members in groups.items():
        events += sum(r.score_end - r.score_start for r in members)
        collapse = _can_collapse(members)
        routed = cfg.routing == "by_question_type" and (members[0].kind == "lm" or collapse)
        if collapse and (cfg.strategy == "combined" or routed) and (not expanded or len(members) <= expanded):
            longest = members[0].score_start
        elif cfg.strategy.startswith("packed") and not routed:
            omit = cfg.strategy == "packed-multi" and cfg.omit_suffix
            _, physical, _, longest = _packed_cost(members, cfg.share_prefix, omit)
            if cfg.strategy == "packed-multi" and cfg.share_prefix:
                # The multi-root planner keeps a shared question indivisible.
                longest = physical
        else:
            longest = max(r.length for r in members)
        required = max(required, longest)
        if cfg.attention_backend == "native" or routed:
            native_width = max(native_width, longest)
        if limits is not None:
            task = members[0].task
            limit = cfg.batch_size.get(task, cfg.batch_size.get("default"))
            if limit is None:
                raise ValueError(f"missing batch_size for task {task!r}")
            limits[qid] = limit

    capacity = _device_budget(adapter, cfg, scoring, native_width, events,
                              width, intermediate, heads, kv_heads, dim, available_bytes)
    return capacity, required, limits


def batch_limits(adapter, cfg, scoring, rows, ctx, *, available_bytes=None):
    mesh = cfg.device_mesh
    with mesh.check(tp_only=True):
        capacity, required, limits = _local_limits(adapter, cfg, scoring, rows, ctx, available_bytes)
    if mesh.tp is not None:
        # All TP peers must fit the same plan.
        bound = torch.tensor(capacity, device=adapter.device)
        torch.distributed.all_reduce(bound, op=torch.distributed.ReduceOp.MIN, group=mesh.tp)
        capacity = bound.item()
    if not rows:
        return 1, None, 1
    if capacity < required:
        raise ValueError(f"estimated free workspace fits {capacity} positions, need at least {required}")
    tokens = min(capacity, cfg.max_batch_tokens or capacity)
    if cfg.strategy == "packed" or (cfg.strategy == "packed-multi" and adapter.device.type != "cuda"):
        tokens = min(tokens, ctx)
    return (max(limits.values()) if limits else cfg.batch_size), limits, tokens
