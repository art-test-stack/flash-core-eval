"""Nanochat stock evaluation and fixed-token replay on an in-memory HF model."""
from functools import cache
from hashlib import sha256
from pathlib import Path

import torch

from flash_core_eval.data import get_bos_token_id

REVISION = "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd"


@cache
def source():
    from nanochat import core_eval

    digest = sha256(Path(core_eval.__file__).read_bytes()).hexdigest()
    if digest != "9303997ff17fa48ad5e5730f33b7e79a687cc2a1fdad928666bb63dc3514c51d":
        raise ValueError(f"expected Nanochat core_eval.py at {REVISION}")
    return core_eval


class Logits:
    def __init__(self, adapter, context):
        self.model = adapter.model
        self.max_seq_len = min(context, adapter.capabilities.max_context)
        self.vocab = adapter.vocab_size

    def __call__(self, ids):
        if ids.size(1) > self.max_seq_len or (ids.device.type != "cuda" and ids.size(0) > 4):
            raise ValueError("Nanochat input exceeds local limits")
        return self.model(ids, use_cache=False).logits[..., :self.vocab].float().contiguous()


def stock(adapter, items, task_meta, *, context=258, cap=None):
    """Run upstream sampling, rendering and scoring for one eligible task."""
    import random

    if adapter.device.type != "cuda" and context > 258:
        raise ValueError("local context exceeds 258")
    data = list(items)
    random.Random(1337).shuffle(data)
    if cap is not None and cap != -1:
        if cap <= task_meta["num_fewshot"]:
            raise ValueError("not enough questions for demonstrations")
        data = data[:cap]
    with adapter.eval_mode():
        return source().evaluate_task(Logits(adapter, context), adapter.tokenizer, data,
                                      adapter.device, task_meta)


def prepare(adapter, groups, context, max_rows, *, audit=False):
    """Keep only fixed inputs. Nanochat computes CE and argmax on each call."""
    upstream = source()
    model = Logits(adapter, context)
    bos = get_bos_token_id(adapter.tokenizer)
    batches = []
    for group in groups:
        for i in range(0, len(group), max_rows):
            rows = group[i:i + max_rows]
            ids = upstream.stack_sequences([r.token_ids for r in rows], bos)
            batches.append((rows, ids.to(adapter.device)))

    def run():
        results, means, greedy = [], [], []
        for rows, ids in batches:
            losses, predictions = upstream.forward_model(model, ids)
            for i, row in enumerate(rows):
                span = slice(row.score_start - 1, row.score_end - 1)
                means.append(losses[i, span].mean())
                if row.kind == "lm":
                    greedy.append(predictions[i, span])
                results.append((row, losses[i, span] if audit else None, ids.size(1), i == 0))
        tokens = iter(torch.cat(greedy).cpu().split([len(t) for t in greedy]) if greedy else ())
        for (row, nll, width, first), value in zip(results, torch.stack(means).tolist(), strict=True):
            yield row, nll, next(tokens) if row.kind == "lm" else None, width, first, None, value

    return run
