"""Run provider scoring against the same live weights and pretokenized splits."""
from collections import defaultdict
from time import perf_counter
from types import SimpleNamespace

import torch

from flash_core_eval.data import get_bos_token_id, get_pad_token_id
from flash_core_eval.layout import MAX_ROWS_PER_FORWARD
from flash_core_eval.model import HFBackend
from ..measure import sync
from ..metrics import summarize
from . import harness, lighteval, nanochat


class ReplayModel(torch.nn.Module):
    """Expose native logits without letting providers tie weights or change the model config."""

    def __init__(self, adapter, fp32):
        super().__init__()
        from transformers import PretrainedConfig

        self.native = adapter.model
        self.adapter = adapter
        self.device = adapter.device
        self.config = PretrainedConfig(vocab_size=adapter.vocab_size, tie_word_embeddings=False)
        self.config.use_cache = False
        self.tokenizer = SimpleNamespace(vocab_size=adapter.vocab_size, chat_template=None,
                                         bos_token_id=get_bos_token_id(adapter.tokenizer),
                                         pad_token_id=get_pad_token_id(adapter.tokenizer))
        self.fp32 = fp32
        self.shapes = []
        self.probes = []
        self.probing = False

    def tie_weights(self):
        pass

    def forward(self, ids):
        if self.device.type != "cuda" and len(ids) > MAX_ROWS_PER_FORWARD:
            raise ValueError("external forward exceeds local row limit")
        if not self.probing:
            self.shapes.append(tuple(ids.shape))
        if isinstance(self.adapter.backend, HFBackend):
            logits = self.native(ids, use_cache=False).logits
        elif self.adapter.capabilities.attn_layout == "THD" and hasattr(self.native, "_get_attention_metadata"):
            # TorchTitan flattens tokens. Restart positions and attention at each row.
            positions = torch.arange(ids.size(1), device=ids.device).repeat(ids.size(0))
            metadata = self.native._get_attention_metadata(positions)
            logits = self.native(ids.flatten(), positions=positions, attention_metadata=metadata)
            logits = logits.unflatten(0, ids.shape)
        else:
            logits = self.native(ids)
        if logits.shape != (*ids.shape, self.adapter.vocab_size):
            raise ValueError("provider logits differ from the prepared vocabulary or sequence")
        return SimpleNamespace(logits=logits.float() if self.fp32 else logits)

    def probe(self, width, start, detect, *args):
        self.probing = True
        try:
            sync(self.device)
            begin = perf_counter()
            selected = detect(*args)
            sync(self.device)
            self.probes.append(dict(width=width, start=start, selected=selected, seconds=perf_counter()-begin))
            return selected
        finally:
            self.probing = False


def prepare(adapter, data, engine, batch_size, context, softmax_dtype):
    groups = defaultdict(list)
    for row in data.rows():
        groups[row.question_id].append(row)
    model = ReplayModel(adapter, engine == "nanochat")
    if engine == "nanochat":
        score = nanochat.prepare(model, groups)
    else:
        requests = [(list(r.token_ids[:r.score_start]), list(r.token_ids[r.score_start:r.score_end]))
                    for rows in groups.values() for r in rows]
        provider = {"harness": harness, "lighteval": lighteval}[engine]
        dtype = None if softmax_dtype == "native" else softmax_dtype
        score = provider.bind(model, context, batch_size, requests, dtype)

    def evaluate():
        model.shapes.clear()
        model.probes.clear()
        row = summarize(groups, data.task_table, score())
        row["input_shapes"] = list(model.shapes)
        if model.probes:
            row["probe"] = dict(history=list(model.probes))
            row["probe_seconds"] = sum(p["seconds"] for p in model.probes)
        return row

    return evaluate
