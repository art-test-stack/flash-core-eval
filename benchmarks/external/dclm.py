"""DCLM fixed HF batches with the pinned LLM Foundry 0.9.0 ICL metrics."""
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from flash_core_eval.data import get_pad_token_id

SOURCE = ("llmfoundry.eval.metrics.nlp", "10971ac6b0f4aac58f87b8f8c0ef182bbfead01e0c12fa81e5ada4af3cb48033")
REVISION = "361714bdd60bb9b7f4b2d8354cebbf0dec0c329e"
FOUNDRY = "e2d68f62e4b00bd4e25358e9829b27045e9b77e3"


def prepare(adapter, groups, context, max_rows, *, audit=False):
    from llmfoundry.eval.metrics.nlp import InContextLearningLMAccuracy, InContextLearningMultipleChoiceAccuracy

    pad = get_pad_token_id(adapter.tokenizer)
    metrics = {True: InContextLearningLMAccuracy(), False: InContextLearningMultipleChoiceAccuracy()}
    batches = []
    for rows in groups:
        if len(rows) > max_rows:
            raise ValueError("DCLM needs a complete choice group within the batch limit")
        ids = pad_sequence([torch.tensor(r.token_ids) for r in rows], batch_first=True, padding_value=pad)
        spans = [torch.arange(r.score_start, r.score_end) for r in rows]
        batches.append((rows, ids, spans))

    def run():
        for metric in metrics.values():
            metric.reset()
            metric.to(adapter.device)
        for rows, ids, spans in batches:
            lm = rows[0].kind == "lm"
            ids = ids.to(adapter.device)
            positions = [s.to(adapter.device) for s in spans]
            batch = dict(input_ids=ids, continuation_indices=positions,
                         choice_groupings=[(0, len(rows))], gold_indices=[rows[0].gold])
            logits = adapter.model(ids, use_cache=False).logits[..., :adapter.vocab_size].float()
            labels = ids.roll(-1, dims=1)
            result = metrics[lm].update(batch, logits, labels)
            decision = bool(result["result"][0]) if lm else result["selected_choice_idx"][0]
            for i, (row, pos) in enumerate(zip(rows, positions)):
                if not audit:
                    yield row, None, None, ids.size(1), i == 0, decision, None
                    continue
                selected = logits[i, pos - 1]
                losses = F.cross_entropy(selected, labels[i, pos - 1], reduction="none")
                if not lm and not torch.exp(losses.mean()).isfinite():
                    raise ValueError("DCLM perplexity overflow")
                yield row, losses, selected.argmax(-1), ids.size(1), i == 0, decision, float(losses.mean())

    return run
