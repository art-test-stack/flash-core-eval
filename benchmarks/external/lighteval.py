"""LightEval loglikelihood on prepared causal splits, with native sorting and sizing."""
import os
from tempfile import TemporaryDirectory


def bind(model, context, batch_size, requests, softmax_dtype):
    # LightEval sets this variable on import.
    previous = os.environ.get("TOKENIZERS_PARALLELISM")
    try:
        from lighteval.models.transformers.transformers_model import TransformersModel, TransformersModelConfig
        from lighteval.tasks.requests import Doc
    finally:
        if previous is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = previous

    # LightEval sorts by text length. Preserve the token lengths without re-tokenizing.
    docs = [Doc(query="x"*len(prefix), choices=["x"*len(target)], gold_index=0)
            for prefix, target in requests]
    splits = {id(doc.choices): request for doc, request in zip(docs, requests)}

    class FixedTokens(TransformersModel):
        disable_tqdm = True

        def _create_auto_tokenizer(self):
            return model.tokenizer

        def tok_encode_pair(self, context, continuations, **kwargs):
            prefix, target = splits[id(continuations)]
            return [prefix], [target]

        def _get_batch_size(self, max_input_length, override_bs, starting_batch_size):
            detect = super()._get_batch_size
            if override_bs is not None:
                return detect(max_input_length, override_bs, starting_batch_size)
            return model.probe(max_input_length, starting_batch_size, detect,
                               max_input_length, None, starting_batch_size)

    class LocalConfig(TransformersModelConfig):
        def get_model_sha(self):
            return "local"

    model.fp32 = softmax_dtype is not None  # LightEval normalizes in the model output dtype.
    config = LocalConfig(model_name="core-replay", device=str(model.device),
                         batch_size=None if batch_size == "auto" else batch_size,
                         max_length=context, override_chat_template=False, add_special_tokens=False)
    with TemporaryDirectory() as cache:
        config.cache_dir = cache
        backend = FixedTokens.from_model(model, config)

    def score():
        answers = backend._loglikelihood_tokens(docs)
        for (_, target), answer in zip(requests, answers, strict=True):
            yield -answer.logprobs[0] / len(target), answer.argmax_logits_eq_gold[0], None

    return score
