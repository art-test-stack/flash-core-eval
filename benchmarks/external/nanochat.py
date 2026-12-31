"""One upstream nanochat forward per question, with all its options together."""
import torch


def prepare(model, groups):
    from nanochat.core_eval import forward_model, stack_sequences

    batches = []
    for rows in groups.values():
        ids = stack_sequences([r.token_ids for r in rows], model.tokenizer.bos_token_id)
        batches.append((rows, ids.to(model.device)))

    def logits(ids):
        return model(ids).logits.contiguous()

    def score():
        means, greedy, lengths = [], [], []
        for rows, ids in batches:
            losses, predictions = forward_model(logits, ids)
            for i, row in enumerate(rows):
                span = slice(row.score_start - 1, row.score_end - 1)
                means.append(losses[i, span].mean())
                lm = row.kind == "lm"
                lengths.append(row.score_end - row.score_start if lm else 0)
                if lm:
                    greedy.append(predictions[i, span])
        # Transfer scores once per pass so no question forces a device synchronization.
        tokens = iter(torch.cat(greedy).cpu().split([len(t) for t in greedy]) if greedy else ())
        for value, length in zip(torch.stack(means).tolist(), lengths, strict=True):
            yield value, None, next(tokens).tolist() if length else None

    return score
