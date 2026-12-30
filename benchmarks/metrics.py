"""CORE decisions and paired differences on the prepared questions."""
from collections import Counter
import math
from statistics import fmean

from flash_core_eval.results import _task_aggregate


def summarize(groups, table, answers):
    """Reduce provider outputs in input order. Each answer is (mean NLL, LM match, greedy IDs)."""
    decisions, predictions, correct = {}, {}, Counter()
    answers = iter(answers)
    for q, rows in groups.items():
        first = rows[0]
        if first.kind == "lm":
            value, matched, tokens = next(answers)
            if not math.isfinite(value) or (tokens is None and matched is None):
                raise ValueError(f"invalid language modeling result for {q}")
            winner = -1
            if tokens is not None:
                predictions[q] = tokens
                matched = tokens == list(first.token_ids[first.score_start:first.score_end])
        else:
            scores = [(next(answers)[0], r.option) for r in rows]
            if not all(math.isfinite(value) for value, _ in scores):
                raise ValueError(f"nonfinite option score for {q}")
            winner = min(scores, key=lambda score: score[0])[1]
            matched = winner == first.gold
        decisions[q] = (winner, bool(matched))
        correct[first.task] += matched
    if next(answers, None) is not None:
        raise ValueError("extra provider results")
    tasks = {t["task"]: vars(_task_aggregate(t["task"], t["type"], t["n_selected"], correct[t["task"]],
                                           float(t["random_baseline"]), t["N_t"], t["n_selected"])) for t in table}
    return dict(per_task=tasks, aggregate=fmean(t["c_t"] for t in tasks.values()),
                decisions=decisions, predictions=predictions)


def check(result, data):
    if (result["decisions"].keys() != set(data.question_ids)
            or not math.isfinite(result["aggregate"])
            or {k: t["n_evaluated"] for k, t in result["per_task"].items()}
            != {t["task"]: t["n_selected"] for t in data.task_table}):
        raise ValueError("incomplete or invalid CORE results")


def compare(reference, result):
    """Count changed winners even when both answers were incorrect."""
    winners, outcomes, tokens = {}, {}, {}
    for q, (winner, correct) in result["decisions"].items():
        before, matched = reference["decisions"][q]
        if winner != before:
            winners[q] = [before, winner]
        if before == -1 and matched != correct:
            outcomes[q] = [matched, correct]
        if q in result["predictions"]:
            pairs = zip(reference["predictions"][q], result["predictions"][q], strict=True)
            changes = [[i, a, b] for i, (a, b) in enumerate(pairs) if a != b]
            if changes:
                tokens[q] = changes
    delta = result["aggregate"] - reference["aggregate"]
    drift = dict(aggregate=dict(reference=reference["aggregate"], candidate=result["aggregate"],
                                signed_drift=delta, absolute_drift=abs(delta)),
                 winner_changes=winners, lm_outcome_changes=outcomes,
                 per_task={k: t["c_t"] - reference["per_task"][k]["c_t"] for k, t in result["per_task"].items()})
    if result["predictions"]:
        drift["greedy_changes"] = tokens
    return drift
