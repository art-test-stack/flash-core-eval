"""LightEval native loglikelihood on exact, already encoded causal splits."""
from copy import deepcopy
from contextlib import nullcontext
import os
from tempfile import TemporaryDirectory

import torch

from benchmarks.external import timed_probe

SOURCE = ("lighteval.models.transformers.transformers_model", "171e810b1b4ee811b5f96c754c2dc1096af8920ce42bc6216a030f73b0d034ff")
REVISION = "b97a6533bec22c4184b88526366fdf5d73d502c9"
OMIT_LAST = False


def bind(adapter, context, max_rows, requests, observe, probe, softmax_dtype):
    from flash_core_eval.data import get_pad_token_id
    # The pinned module unconditionally changes the trainer's environment on import.
    previous = os.environ.get("TOKENIZERS_PARALLELISM")
    try:
        from lighteval.models.transformers.transformers_model import TransformersModel, TransformersModelConfig
        from lighteval.tasks.requests import Doc
    finally:
        if previous is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = previous

    # One document per likelihood split, including separate schema contexts.
    # The native sorter sees token lengths. No placeholder text reaches the model.
    docs = [Doc(query="x"*len(prefix), choices=["x"*len(target)], gold_index=0)
            for prefix, target in requests]
    splits = {id(doc.choices): request for doc, request in zip(docs, requests)}
    pad = get_pad_token_id(adapter.tokenizer)

    probing = False
    idle = nullcontext()

    class FixedTokens(TransformersModel):
        @property
        def disable_tqdm(self):
            return True

        def _create_auto_tokenizer(self):
            tokenizer = deepcopy(adapter.tokenizer)
            tokenizer.pad_token_id = pad
            return tokenizer

        def tok_encode_pair(self, context, continuations, **kwargs):
            prefix, target = splits[id(continuations)]
            return [prefix], [target]

        def _get_batch_size(self, max_input_length, override_bs, starting_batch_size):
            nonlocal probing
            if override_bs is not None:
                return super()._get_batch_size(max_input_length, override_bs, starting_batch_size)
            probe["default_start"] = probe["start"] = starting_batch_size
            probing = True
            try:
                tracing = torch.autograd._profiler_enabled()
                with timed_probe(probe, adapter.device, max_input_length), (
                    torch.profiler.record_function("lighteval.probe") if tracing else idle
                ):
                    probe["selected"] = super()._get_batch_size(max_input_length, None, starting_batch_size)
                return probe["selected"]
            finally:
                probing = False

    class LocalConfig(TransformersModelConfig):
        def get_model_sha(self):
            return getattr(adapter.model.config, "_commit_hash", None) or "local"

    config = LocalConfig(model_name="core-replay", device=str(adapter.device),
                         batch_size=None if max_rows == "auto" else max_rows,
                         max_length=context, override_chat_template=False, add_special_tokens=False)
    with TemporaryDirectory() as cache:
        config.cache_dir = cache
        backend = FixedTokens.from_model(adapter.model, config)
    # Upstream applies log_softmax in the dtype returned by its model.
    from types import SimpleNamespace
    class Logits:
        def __call__(self, ids):
            if observe and probing:
                observe(ids, None, pad)
            tracing = probing and torch.autograd._profiler_enabled()
            with torch.profiler.record_function("lighteval.model") if tracing else idle:
                logits = adapter.model(ids, use_cache=False).logits
            if softmax_dtype is not None:
                with torch.profiler.record_function("lighteval.fp32") if tracing else idle:
                    logits = logits.float()
            if observe and not probing:
                observe(ids, logits, pad)
            return SimpleNamespace(logits=logits)

    backend.model = Logits()

    def score():
        return [(r.logprobs[0], r.argmax_logits_eq_gold[0]) for r in backend._loglikelihood_tokens(docs)]

    return score
