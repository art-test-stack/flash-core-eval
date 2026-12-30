"""LM Evaluation Harness on fixed causal token requests."""


def bind(model, context, batch_size, requests, softmax_dtype):
    import torch
    from lm_eval.models.huggingface import HFLM

    class Replay(HFLM):
        def _create_tokenizer(self, *args, **kwargs):
            self.tokenizer = model.tokenizer

        def _detect_batch_size(self, requests, pos=0):
            _, prefix, target = requests[pos]
            return model.probe(len(prefix) + len(target) - 1, self.max_batch_size,
                               super()._detect_batch_size, requests, pos)

    # HFLM reuses logits for identical predictors. It cannot combine unequal scored spans.
    inputs, starts = [], {}
    for prefix, target in requests:
        key = tuple(prefix + target[:-1])
        if starts.setdefault(key, len(prefix)) != len(prefix):
            raise ValueError("Harness grouped unequal continuation lengths")
        inputs.append((None, prefix, target))

    dtype = model.adapter.compute_dtype if torch.is_autocast_enabled(model.device.type) else None
    backend = Replay(pretrained=model, backend="causal", max_length=context, batch_size=batch_size,
                     softmax_dtype=softmax_dtype, mixed_precision_dtype=dtype, logits_cache=True)

    def score():
        answers = backend._loglikelihood_tokens(inputs, disable_tqdm=True)
        for (_, _, target), (logprob, match) in zip(inputs, answers, strict=True):
            yield -logprob / len(target), match, None

    return score
