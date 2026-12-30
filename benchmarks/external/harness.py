"""Fixed token requests for the causal Hugging Face LM Evaluation Harness backend."""
from copy import deepcopy

import torch

from benchmarks.external import timed_probe

SOURCE = ("lm_eval.models.huggingface", "1132eeb22468404ad03c4634f6528df712133630ee15e32270852d795fd7acc8")
REVISION = "2b2c5eab4806f2f54d4131289a6eadb01eb50d69"
OMIT_LAST = True


def bind(adapter, context, max_rows, requests, observe, probe, softmax_dtype):
    from lm_eval.models.huggingface import HFLM

    model = adapter.model
    if model.config.tie_word_embeddings and model.get_input_embeddings().weight is not model.lm_head.weight:
        raise ValueError("Harness initialization would tie distinct parameters")

    class Replay(HFLM):
        probing = False

        def _create_tokenizer(self, *args, **kwargs):
            if getattr(adapter, "fixed_token_ids", False):
                self.tokenizer = deepcopy(adapter.tokenizer)
                return
            super()._create_tokenizer(*args, **kwargs)

        def _detect_batch_size(self, requests, pos=0):
            _, prefix, target = requests[pos]
            width = len(prefix) + len(target) - 1
            probe["start"] = self.max_batch_size
            self.probing = True
            try:
                with timed_probe(probe, adapter.device, width):
                    probe["selected"] = super()._detect_batch_size(requests, pos)
                return probe["selected"]
            finally:
                self.probing = False

        def _model_call(self, inps, **kwargs):
            if observe and self.probing:
                observe(inps, None, 0)
            logits = super()._model_call(inps, **kwargs)
            if observe and not self.probing:
                observe(inps, logits, 0)
            return logits

    # HFLM opens its own autocast context even when the caller already set one.
    dtype = adapter.compute_dtype if torch.is_autocast_enabled(adapter.device.type) else None
    backend = Replay(pretrained=model, tokenizer=deepcopy(adapter.tokenizer), backend="causal",
                     max_length=context, batch_size=max_rows, logits_cache=True,
                     softmax_dtype=softmax_dtype, mixed_precision_dtype=dtype)
    if probe:
        probe["default_start"] = backend.max_batch_size
    inputs = [(None, prefix, target) for prefix, target in requests]

    def score():
        # HFLM inherits this setting from the resident model, including probes.
        original = model.config.use_cache
        try:
            model.config.use_cache = False
            return backend._loglikelihood_tokens(inputs, disable_tqdm=True)
        finally:
            model.config.use_cache = original

    return score
