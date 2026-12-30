"""Size and plan model inputs for CORE evaluation."""
from math import isqrt

import torch

from .layout import (
    MAX_LOGICAL_CONTEXT, MAX_ROWS_PER_FORWARD, _by_question, _can_collapse, _chunks,
    _crop_row, _packed_cost, _plan_multi_prefix, _plan_prompt_only, plan_ordinary, plan_packed,
)


def _question_kind(rows, ctx=None):
    if rows[0].kind == "lm":
        return "lm"
    if ctx is not None:
        rows = [_crop_row(r, ctx) for r in rows]
    return "prompt" if _can_collapse(rows) else "conditional"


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


def batch_limits(adapter, cfg, scoring, rows, ctx, *, available_bytes=None):
    """Bound the requested batch by cropped inputs and workspace on every TP peer."""
    mesh = cfg.device_mesh
    with mesh.check(tp_only=True):
        geometry = adapter.geometry()
        width, intermediate = geometry.width, geometry.intermediate
        heads, kv_heads = geometry.heads, geometry.kv_heads
        # Round up for memory estimates only. FA4 requires a known head dimension.
        dim = geometry.head_dim or (width + heads - 1) // heads
        if mesh.tp_size > 1:
            heads, kv_heads, intermediate = adapter._local_geometry(heads, kv_heads, dim, intermediate)
        limits = {} if isinstance(cfg.batch_size, dict) else None
        expanded = cfg.expanded_limit
        required = native_width = events = 0
        for qid, members in _by_question(_crop_row(row, ctx) for row in rows).items():
            events += sum(r.score_end - r.score_start for r in members)
            kind = _question_kind(members)
            routed = cfg.routing == "by_question_type" and kind != "conditional"
            if kind == "prompt" and (cfg.strategy == "combined" or routed) and (not expanded or len(members) <= expanded):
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
    if cfg.pack_within_context:
        tokens = min(tokens, ctx)
    return (max(limits.values()) if limits else cfg.batch_size), limits, tokens


def _plan_batches(rows, cfg, ctx, sizing, *, pad_token_id, adapter_max_rows=None):
    """Plan every layout from the same configuration and sizing result."""
    inputs, limits, tokens = sizing
    cuda = torch.device(cfg.device).type == "cuda"
    if not cuda:
        inputs = min(inputs, MAX_ROWS_PER_FORWARD)
    # Packed inputs count roots, while the row bound counts expanded options.
    if cfg.strategy in ("packed", "packed-multi"):
        max_rows = max(1, len(rows)) if cuda else MAX_ROWS_PER_FORWARD
    else:
        max_rows = inputs if adapter_max_rows is None else min(inputs, adapter_max_rows)
    if cfg.max_rows is not None:
        max_rows = min(max_rows, cfg.max_rows)

    def chunks():
        grouped = cfg.routing == "by_question_type"
        size = cfg.max_questions_per_forward
        if not grouped and size is None:
            yield cfg.strategy, rows
            return
        pools = {}
        for members in _by_question(rows).values():
            kind = _question_kind(members, ctx) if grouped else "conditional"
            pools.setdefault(kind, []).append(members)
        for kind, questions in pools.items():
            strategy = cfg.strategy if kind == "conditional" else "combined"
            for chunk in _chunks(questions, size or len(questions)):
                yield strategy, [r for group in chunk for r in group]

    batches = []
    width = ctx if tokens is None else tokens
    ordinary = dict(max_rows=min(max_rows, inputs or max_rows), max_context=ctx, pad_token_id=pad_token_id,
                    max_tokens=max(1024, ctx) if tokens is None else tokens,
                    max_physical_tokens=tokens, _input_limits=limits)
    for strategy, part in chunks():
        if strategy == "packed-multi":
            current = _plan_multi_prefix(part, max_rows=max_rows, max_context=ctx, max_width=width,
                                         max_inputs=inputs, input_limits=limits, share=cfg.share_prefix,
                                         omit_suffix=cfg.omit_suffix)
        elif strategy == "packed":
            current = plan_packed(part, max_rows=max_rows, max_context=ctx, max_width=width,
                                  _max_inputs=inputs, _input_limits=limits)
        elif strategy == "combined":
            current = _plan_prompt_only(part, **ordinary, expanded_limit=cfg.expanded_limit)
        else:
            current = plan_ordinary(part, **ordinary)
        batches.extend(current)
    return batches
