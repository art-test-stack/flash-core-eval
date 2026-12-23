"""Output-only controls. Replay the same hidden matrix and native head for every method."""
from dataclasses import replace

import torch

from flash_core_eval.scoring import get_scoring_backend


@torch.no_grad()
def replay(hidden, head, pairs, *, operation, method, tile=(16, 32, 4), **tuning):
    """Return one callable bound to one immutable snapshot for isolated measurements.

    Candidates return logits, normalized events return NLL, greedy returns vocabulary IDs.
    Gather and reduction are included except for explicitly preselected rows.
    """
    states, tokens = pairs.T
    if operation not in ("candidate", "normalized", "greedy"):
        raise ValueError("unknown projection operation")
    if tuning and method != "tiled":
        raise ValueError("tile options require tiled scoring")
    if method == "dense":
        def dense():
            logits = head.project(hidden)
            if operation == "greedy":
                return logits.argmax(-1)
            if operation == "candidate":
                return logits[states, tokens]
            return -logits.log_softmax(-1)[states, tokens]
        return dense
    if method in ("gather", "reuse") and operation == "candidate":
        ids, inverse = tokens.unique(return_inverse=True)
        if method == "gather":
            return lambda: head.project(hidden, rows=ids)[states, inverse]
        if head.native_projection:
            raise ValueError("cannot cache adapted native projections")
        local = replace(head, weight=head.weight[ids], valid_vocab=len(ids),
                        bias=head.bias[ids] if head.bias is not None else None)
        return lambda: local.project(hidden)[states, inverse]
    if method == "cuda":
        backend = get_scoring_backend("cuda", device=hidden.device)
        if operation == "greedy":
            return lambda: backend.lm_argmax(hidden, head)
        candidate = operation == "candidate"
        return lambda: (-1 if candidate else 1) * backend.event_scores(
            hidden, head, pairs, mode="rank" if candidate else "exact")
    if method == "fused" and operation == "normalized":
        from flash_core_eval._tiled import fused_logit_nll
        logits = head.project(hidden)
        return lambda: fused_logit_nll(logits, pairs)
    if method == "tiled" and operation != "candidate":
        from flash_core_eval._tiled import prepare_targets, _reduce
        plan = (prepare_targets(pairs, len(hidden), head.vocab_size, tile_owned=tuning.get("tile_targets", False))
                if operation == "normalized" else None)
        return lambda: _reduce(hidden, head, pairs if plan else None, tile=tile,
                               target_plan=plan, **tuning)
    raise ValueError("unsupported operation and method")


def equal_length_margins(first_logits, remaining_nll, first_states):
    """Only equal-length alternatives sharing one predictor can cancel its common LSE."""
    if (remaining_nll.ndim != 2 or first_logits.shape != first_states.shape
            or first_logits.shape != (len(remaining_nll),) or not len(first_logits)
            or not torch.all(first_states == first_states[0])):
        raise ValueError("expected equal lengths and a common first predictor")
    proxy = (remaining_nll.sum(1) - first_logits) / (1 + remaining_nll.shape[1])
    return proxy - proxy[0]
