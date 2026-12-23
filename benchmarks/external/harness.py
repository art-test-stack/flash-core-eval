"""Fixed token requests for the causal Hugging Face LM Evaluation Harness backend."""
from copy import deepcopy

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

        def _detect_batch_size(self, *args, **kwargs):
            self.probing = True
            try:
                probe["selected"] = super()._detect_batch_size(*args, **kwargs)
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

    backend = Replay(pretrained=model, tokenizer=deepcopy(adapter.tokenizer), backend="causal",
                     max_length=context, batch_size=max_rows, logits_cache=True, softmax_dtype=softmax_dtype)
    if max_rows == "auto":
        probe["default_start"] = backend.max_batch_size
        backend.max_batch_size = probe["start"] = min(backend.max_batch_size, probe["bound"])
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
