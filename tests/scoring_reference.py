"""Small selected-head and question references shared by model and kernel tests."""
from types import SimpleNamespace
from typing import NamedTuple

import torch

from flash_core_eval.scoring import ScoringError, TorchScoringBackend, _as_pairs, _option_indices, _option_means


def forward_selected(adapter, input_ids, *, select, upcast=False, **kwargs):
    hidden = adapter.forward_hidden(input_ids, **kwargs).hidden
    rows, cols = select.to(hidden.device).unbind(1)
    if ((rows < 0) | (rows >= hidden.size(0)) | (cols < 0) | (cols >= hidden.size(1))).any():
        raise ValueError("select indices out of range")
    selected = hidden[rows, cols]
    return SimpleNamespace(hidden=selected, logits=adapter.head(selected, upcast=upcast))


RESULT_NLL = "nll"
RESULT_RANKING_PROXY = "ranking_proxy"


class OptionEvents(NamedTuple):
    option: int
    events: torch.Tensor


class QuestionSpec(NamedTuple):
    question_id: str
    options: tuple[OptionEvents, ...]


class ScoringResult(NamedTuple):
    kind: str
    question_ids: tuple[str, ...]
    option_scores: list[torch.Tensor]
    winners: torch.Tensor

    def winner_list(self):
        return self.winners.tolist()


def score_questions_backend(backend, hidden, head, questions, *, mode="exact"):
    """Reduce flat event scores to per-option means and first-position winners."""
    if mode not in ("exact", "rank"):
        raise ScoringError(f"unknown mode {mode!r}")
    events = [opt.events for q in questions for opt in q.options]
    lengths = [len(e) for e in events]
    pairs = torch.cat(events).to(hidden.device) if events else hidden.new_empty((0, 2), dtype=torch.long)
    pairs = _as_pairs(pairs, len(hidden), head)
    counts = [len(q.options) for q in questions]
    if mode == "rank":
        if any(n != 1 for n in lengths):
            raise ScoringError("rank mode requires single-token options")
        states = pairs[:, 0]
        groups = torch.tensor([i for i, n in enumerate(counts) for _ in range(n)], device=hidden.device)
        if ((groups[1:] == groups[:-1]) & (states[1:] != states[:-1])).any():
            raise ScoringError("options must share one predictor state")
    scores = backend.event_scores(hidden, head, pairs, mode=mode)
    means = _option_means(scores, _option_indices(lengths))
    options = list(means.split(counts))
    winners = [torch.where(s.isnan(), torch.inf, s).argmin() if len(s)
               else s.new_tensor(-1, dtype=torch.long) for s in options]
    return ScoringResult(
        RESULT_NLL if mode == "exact" else RESULT_RANKING_PROXY,
        tuple(q.question_id for q in questions), options,
        torch.stack(winners) if winners else pairs.new_empty(0),
    )


def score_questions(hidden, head, questions, *, mode="exact"):
    return score_questions_backend(TorchScoringBackend(), hidden, head, questions, mode=mode)
