"""Untimed paired diagnostics for native CORE comparisons.

Input identity, audit consistency and aggregate arithmetic are checked here.
Attention visibility, parameter identity and actual hardware dispatch also
require the runner's independent structural and backend checks.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
import statistics

from flash_core_eval.data import CORE_TASKS
from flash_core_eval.sampling import weighted_core_alpha


@dataclass
class QuestionAudit:
    question_id: str
    task: str
    kind: str
    gold: int
    n_options: int
    winner: int
    correct: bool
    option_scores: list[float]
    score_spans: list[tuple[int, int]]
    token_ids: list[list[int]]
    cropped: list[bool]
    batch_rows: list[tuple[int, ...]]
    event_nlls: list[float]
    greedy_tokens: list[int]
    option_ids: list[int]
    score_kind: str = "nll"
    score_source: str = "observed"


@dataclass
class Evidence:
    """Comparison inputs. Production results are read, never rebuilt or combined."""
    per_task: dict
    config: str
    audit: list[QuestionAudit] | None
    decisions: dict
    predictions: dict
    skipped: list = field(default_factory=list)
    cropped: list = field(default_factory=list)
    selection: str = "stock"
    scoring: str = "exact"
    load: dict = field(default_factory=dict)

    @property
    def aggregate(self):
        return statistics.fmean(t.c_t for t in self.per_task.values()) if self.per_task else None

    @property
    def core(self):
        if (self.per_task.keys() == set(CORE_TASKS) and not self.skipped and not self.config.startswith("nested-")
                and all(t.n_evaluated == t.n_selected > 0 for t in self.per_task.values())):
            return self.aggregate

    @property
    def subset_score(self):
        return self.aggregate if self.core is None else None


def _distribution(values: list[float], material: float) -> dict:
    absolute = sorted(abs(value) for value in values)

    def quantile(p):
        if not absolute:
            return None
        offset = (len(absolute) - 1) * p
        lo, hi = math.floor(offset), math.ceil(offset)
        return absolute[lo] + (absolute[hi] - absolute[lo]) * (offset - lo)

    return {
        "n": len(values),
        "mean_signed": statistics.fmean(values) if values else None,
        "mean_absolute": statistics.fmean(absolute) if absolute else None,
        "median_absolute": quantile(0.5),
        "p90_absolute": quantile(0.9),
        "p95_absolute": quantile(0.95),
        "p99_absolute": quantile(0.99),
        "maximum_absolute": absolute[-1] if absolute else None,
        "material_threshold": material,
        "material_fraction": sum(v > material for v in absolute) / len(values) if values else None,
    }


def _nll_distribution(values: list[float], material: float) -> dict:
    relative, overflows = [], 0
    for delta in values:
        try:
            relative.append(math.expm1(-delta))
        except OverflowError:
            overflows += 1
    return {
        **_distribution(values, material),
        "relative_probability_change": {
            **_distribution(relative, 0.01),
            "formula": "exp(-(candidate_nll-reference_nll))-1",
            "unrepresentable_values": overflows,
            "scope": "finite representable changes; option means imply geometric mean token probability",
        },
    }


def _audit_index(result: Evidence, name: str, failures: list[str]) -> dict:
    records = result.audit
    if records is None:
        failures.append(f"{name}: audit unavailable")
        records = []
    index = {record.question_id: record for record in records}
    if len(index) != len(records):
        failures.append(f"{name}: duplicate audited question IDs")
    skipped = [(entry["question_id"], entry["task"]) for entry in result.skipped]
    if len({qid for qid, _ in skipped}) != len(skipped) or set(index) & {qid for qid, _ in skipped}:
        failures.append(f"{name}: duplicate or evaluated/skipped question overlap")
    correct = Counter(record.task for record in records if record.correct)
    totals = Counter(record.task for record in records)
    for qid, record in index.items():
        sizes = (len(record.option_ids), len(record.option_scores), len(record.token_ids),
                 len(record.score_spans), len(record.cropped), len(record.batch_rows))
        if any(size != record.n_options for size in sizes) or not record.n_options:
            failures.append(f"{name}: invalid option record lengths for {qid}")
            continue
        if len(set(record.option_ids)) != record.n_options:
            failures.append(f"{name}: duplicate option IDs for {qid}")
        finite = all(math.isfinite(value) for value in record.event_nlls + record.option_scores)
        if not finite:
            failures.append(f"{name}: nonfinite score for {qid}")
        spans_valid = all(len(span) == 2 and 1 <= span[0] < span[1] <= len(tokens)
                          for span, tokens in zip(record.score_spans, record.token_ids))
        if not spans_valid:
            failures.append(f"{name}: invalid scored span for {qid}")
            continue
        events = sum(end - start for start, end in record.score_spans)
        if record.score_kind == "nll":
            if len(record.event_nlls) != events:
                failures.append(f"{name}: token-NLL event count differs for {qid}")
        elif record.score_kind == "ranking_proxy":
            prefixes = [tokens[:start] for tokens, (start, _) in zip(record.token_ids, record.score_spans)]
            if (result.scoring not in ("rank", "auto") or record.kind not in ("mc", "schema")
                    or record.n_options < 2 or events != record.n_options or record.event_nlls
                    or any(prefix != prefixes[0] for prefix in prefixes[1:])):
                failures.append(f"{name}: invalid ranking proxy eligibility or label for {qid}")
        else:
            failures.append(f"{name}: unknown scoring label for {qid}")
        if record.kind == "lm":
            target = [token for tokens, (start, end) in zip(record.token_ids, record.score_spans)
                      for token in tokens[start:end]]
            if len(record.greedy_tokens) != events or record.winner != -1:
                failures.append(f"{name}: incomplete LM decision trace for {qid}")
            if record.correct != (record.greedy_tokens == target):
                failures.append(f"{name}: LM correctness disagrees with greedy trace for {qid}")
        elif finite:
            winner = min(zip(record.option_scores, record.option_ids))[1]
            if record.winner != winner or record.correct != (record.winner == record.gold):
                failures.append(f"{name}: winning option ID or correctness disagrees with scores for {qid}")
    if set(totals) - set(result.per_task):
        failures.append(f"{name}: audited tasks missing from aggregates")
    for task, aggregate in result.per_task.items():
        if (aggregate.n_evaluated, aggregate.n_correct) != (totals[task], correct[task]):
            failures.append(f"{name}: per-task counts disagree with audit for {task}")
        if aggregate.n_evaluated:
            accuracy = aggregate.n_correct / aggregate.n_evaluated
            centered = (accuracy - aggregate.b_t) / (1 - aggregate.b_t) if aggregate.b_t != 1 else math.nan
            if not (math.isclose(accuracy, aggregate.a_t, abs_tol=1e-12)
                    and math.isfinite(centered) and math.isclose(centered, aggregate.c_t, abs_tol=1e-12)):
                failures.append(f"{name}: per-task accuracy or centering is invalid for {task}")
    evaluated_tasks = [task for task in result.per_task.values() if task.n_evaluated]
    if evaluated_tasks and not math.isclose(result.aggregate, statistics.fmean(t.c_t for t in evaluated_tasks), abs_tol=1e-12):
        failures.append(f"{name}: CORE disagrees with per-task aggregation")
    return index


def _finite(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _score_pair(reference, candidate):
    before, after = _finite(reference), _finite(candidate)
    delta = after - before if before is not None and after is not None else None
    return {"reference": before, "candidate": after, "signed_drift": delta,
            "absolute_drift": abs(delta) if delta is not None else None}


def timed_drift(qualified, result):
    """Compare only what a checked timed call returned to its own detailed audit."""
    tasks = {}
    for name, actual in result.per_task.items():
        expected = qualified.per_task[name]
        tasks[name] = dict(evaluated=actual.n_evaluated, correct=actual.n_correct,
                           correct_delta=actual.n_correct - expected.n_correct,
                           accuracy_delta=actual.a_t - expected.a_t, centered_delta=actual.c_t - expected.c_t)
    report = dict(per_task=tasks, evaluated=sum(t.n_evaluated for t in result.per_task.values()),
                  score="core" if result.core is not None else "subset_score",
                  aggregate=_score_pair(qualified.aggregate, result.aggregate))
    if result.decisions is None:
        return report

    winners, outcomes, tokens = {}, {}, {}
    lm = token_count = 0
    for q, (winner, correct) in result.decisions.items():
        before, matched = qualified.decisions[q]
        if before != -1:
            if winner != before:
                winners[q] = [before, winner]
            continue
        lm += 1
        if matched != correct:
            outcomes[q] = [matched, correct]
        if q in result.predictions:
            predicted = result.predictions[q]
            token_count += len(predicted)
            changes = [[i, a, b] for i, (a, b) in enumerate(zip(qualified.predictions[q], predicted, strict=True))
                       if a != b]
            if changes:
                tokens[q] = changes
    report.update(option_questions=len(result.decisions) - lm, winner_changes=winners,
                  lm_questions=lm, lm_outcome_changes=outcomes)
    if token_count:
        report.update(greedy_tokens=token_count, greedy_changes=tokens)
    return report


def compare(reference: Evidence, candidate: Evidence, *, material_nll: float = 1e-3,
            uniform_sample: bool = False, matched=None) -> dict:
    """Measure candidate minus independent reference on identical selected inputs.

    Numerical differences do not become failures. The material-NLL threshold
    only describes the affected fraction. No population confidence interval is
    inferred from repeating one fixed sample or from marginal estimator SEs.
    """
    if not math.isfinite(material_nll) or material_nll < 0:
        raise ValueError("material_nll must be finite and nonnegative")
    failures = []
    base = _audit_index(reference, "reference", failures)
    other = _audit_index(candidate, "candidate", failures)
    if (reference.config, reference.selection) != (candidate.config, candidate.selection):
        failures.append("evaluation protocols differ")
    if {r.score_kind for r in base.values()} - {"nll"}:
        failures.append("native reference must contain exact NLLs")
    if set(base) != set(other):
        failures.append("evaluated question ID sets differ")
    if Counter((s["question_id"], s["task"]) for s in reference.skipped) != Counter(
            (s["question_id"], s["task"]) for s in candidate.skipped):
        failures.append("skipped question ID/task sets differ")
    if set(reference.per_task) != set(candidate.per_task):
        failures.append("per-task population metadata differs")
    per_task = {}
    for task in sorted(reference.per_task.keys() & candidate.per_task.keys()):
        a, b = reference.per_task[task], candidate.per_task[task]
        if (a.kind, a.b_t, a.N_t, a.n_selected) != (b.kind, b.b_t, b.N_t, b.n_selected):
            failures.append(f"task type, baseline or population changed for {task}")
        per_task[task] = {"accuracy": _score_pair(a.a_t, b.a_t), "centered_core": _score_pair(a.c_t, b.c_t),
                          "evaluated": [a.n_evaluated, b.n_evaluated], "population": a.N_t}
    token_deltas, option_deltas, margin_deltas = [], [], []
    changed, material_questions, flips = [], [], []
    lm_questions = lm_disagreements = lm_tokens = lm_token_disagreements = lm_outcomes = 0
    transitions = dict(correct_to_incorrect=0, incorrect_to_correct=0, wrong_to_wrong=0)
    exact_questions = proxy_questions = comparison_questions = winner_questions = 0
    paired_correct = defaultdict(list)
    for qid in sorted(base.keys() & other.keys()):
        a, b = base[qid], other[qid]
        if (a.task, a.kind, a.gold, a.option_ids, a.token_ids, a.score_spans, a.cropped) != (
                b.task, b.kind, b.gold, b.option_ids, b.token_ids, b.score_spans, b.cropped):
            failures.append(f"ordered question/option/token/span/gold identity changed for {qid}")
            continue
        if not all(math.isfinite(v) for v in a.option_scores + b.option_scores + a.event_nlls + b.event_nlls):
            continue
        if len(a.option_scores) != len(b.option_scores) or not a.option_scores:
            continue
        comparison_questions += 1
        paired_correct[a.task].append(int(b.correct) - int(a.correct))
        if a.kind == "lm":
            lm_questions += 1
            lm_outcomes += a.correct != b.correct
            lm_disagreements += a.greedy_tokens != b.greedy_tokens
            lm_tokens += len(a.greedy_tokens)
            if len(a.greedy_tokens) != len(b.greedy_tokens):
                failures.append(f"LM trace lengths differ for {qid}")
            else:
                lm_token_disagreements += sum(x != y for x, y in zip(a.greedy_tokens, b.greedy_tokens))
        else:
            winner_questions += 1
            if a.winner != b.winner:
                sorted_a, sorted_b = sorted(a.option_scores), sorted(b.option_scores)
                excess = a.option_scores[a.option_ids.index(b.winner)] - sorted_a[0] if b.winner in a.option_ids else None
                flips.append({"question_id": qid, "task": a.task, "reference_winner_id": a.winner,
                              "excess_reference_nll": excess,
                              "candidate_winner_id": b.winner,
                              "reference_margin": sorted_a[1] - sorted_a[0] if len(sorted_a) > 1 else None,
                              "candidate_margin": sorted_b[1] - sorted_b[0] if len(sorted_b) > 1 else None,
                              "candidate_score_kind": b.score_kind})
        if a.correct != b.correct:
            changed.append(qid)
            transitions["correct_to_incorrect" if a.correct else "incorrect_to_correct"] += 1
        elif not a.correct and a.winner != b.winner:
            transitions["wrong_to_wrong"] += 1
        if a.score_kind != "nll":
            continue
        # CPU BF16 replay supplies a loss control only. Its winners need not
        # match the independent reference, whose decisions remain authoritative.
        scores, events = a.option_scores, a.event_nlls
        if matched is not None:
            native = matched[qid]
            scores, events = native["scores"], native["events"]
            if (native["option_ids"] != a.option_ids or native["token_ids"] != a.token_ids
                    or native["score_spans"] != a.score_spans
                    or native["positions"] != [list(range(len(t))) for t in a.token_ids]
                    or len(scores) != a.n_options or len(events) != len(a.event_nlls)
                    or not all(map(math.isfinite, scores + events))):
                raise ValueError("invalid shape-matched reference")
        if b.score_kind == "ranking_proxy":
            proxy_questions += 1
            margin_deltas.extend((y - b.option_scores[0]) - (x - scores[0])
                                 for x, y in zip(scores, b.option_scores))
        elif b.score_kind == "nll" and len(a.event_nlls) == len(b.event_nlls):
            exact_questions += 1
            deltas = [y - x for x, y in zip(events, b.event_nlls)]
            token_deltas.extend(deltas)
            option_deltas.extend(y - x for x, y in zip(scores, b.option_scores))
            if any(abs(v) > material_nll for v in deltas):
                material_questions.append(qid)
    population = {}
    for name, result in (("reference", reference), ("candidate", candidate)):
        try:
            population[name] = _finite(weighted_core_alpha(result.per_task, 1.0)[0])
        except ValueError:
            population[name] = None
    interval = None
    uncertainty_reason = "no verified uniform-without-replacement design with complete paired observations"
    if uniform_sample and not failures and not reference.skipped and not candidate.skipped:
        variances = []
        for task, aggregate in reference.per_task.items():
            items = paired_correct.get(task, [])
            n, task_population = len(items), aggregate.N_t
            if n == task_population and n > 0:
                variances.append(0.0)
            elif 2 <= n < task_population and (variance := statistics.variance(items)) > 0:
                variances.append((1 - n / task_population) * variance / (n * (1 - aggregate.b_t)**2))
            else:
                uncertainty_reason = "at least one noncensus task has insufficient observations or zero empirical variance"
        if variances and len(variances) == len(reference.per_task):
            drift = candidate.aggregate - reference.aggregate
            half = 1.96 * math.sqrt(sum(variances)) / len(variances)
            interval = {"low": drift - half, "high": drift + half,
                        "method": "paired task-stratified normal approximation with finite population correction"}
            uncertainty_reason = None
    return {
        "structural_failures": failures,
        "score_sources": {name: dict(Counter(a.score_source for a in index.values()))
                          for name, index in (("reference", base), ("candidate", other))},
        "numerical_scope": "paired observations on these selected questions; candidate minus reference",
        "core": _score_pair(reference.aggregate, candidate.aggregate),
        "population_weighted_core": _score_pair(population["reference"], population["candidate"]),
        "per_task": per_task,
        "coverage": {"reference_evaluated": len(base), "candidate_evaluated": len(other),
                     "reference_skipped": len(reference.skipped), "candidate_skipped": len(candidate.skipped),
                     "paired_questions": comparison_questions, "exact_nll_questions": exact_questions,
                     "ranking_proxy_questions": proxy_questions},
        "winner_flips": {"n": len(flips), "questions": winner_questions,
                         "rate": len(flips) / winner_questions if winner_questions else None, "records": flips},
        "decisions": {"questions": comparison_questions, "changed": sum(transitions.values()), **transitions},
        "lm_disagreement": {"questions": lm_questions, "outcomes": lm_outcomes, "sequences": lm_disagreements,
                            "sequence_fraction": lm_disagreements / lm_questions if lm_questions else None,
                            "tokens": lm_tokens, "token_disagreements": lm_token_disagreements,
                            "token_fraction": lm_token_disagreements / lm_tokens if lm_tokens else None},
        "correctness_changed_question_ids": changed,
        "token_nll": _nll_distribution(token_deltas, material_nll),
        "option_nll": _nll_distribution(option_deltas, material_nll),
        "ranking_proxy_additive_invariant_margins": _distribution(margin_deltas, material_nll),
        "material_token_change_questions": {"n": len(material_questions), "ids": material_questions,
            "fraction_of_exact_questions": len(material_questions) / exact_questions if exact_questions else None},
        "uncertainty": {"paired_core_interval": interval, "reason": uncertainty_reason,
            "per_task_observed_accuracy_difference": {task: statistics.fmean(v) for task, v in paired_correct.items()}},
    }


def linear_work(config, counts, tp, *, full_head, sharded=False):
    """Count each valid head row once per shard or once per replica worker."""
    if getattr(config, "model_type", None) != "llama":
        return None
    d, q, k = config.hidden_size, config.num_attention_heads, config.num_key_value_heads
    dim = getattr(config, "head_dim", None) or d // q
    trunk = config.num_hidden_layers * d * (2 * (q + k) * dim + 3 * config.intermediate_size)
    copies = 1 if sharded else tp
    # The archived estimate excludes automatic probes and candidate projections.
    work = dict(probe=2 * counts.get("probe_positions", 0) * (trunk + copies * d * config.vocab_size),
                candidate=2 * copies * d * counts["candidate_dots"])
    for mode, key in (("physical", "physical_tokens"), ("unpadded", "unique_tokens")):
        positions = counts[key]
        full = positions if full_head else counts["full_vocab_states"]
        work[mode] = 2 * (positions * trunk + copies * full * d * config.vocab_size) + work["candidate"] + work["probe"]
    return work


def rates(work, seconds, gpus, peak_tflops):
    if work is None:
        return {}
    result = {}
    extra = work["candidate"] + work["probe"]
    for mode in ("physical", "unpadded"):
        achieved = work[mode] / (seconds * 1e12)
        result[mode + "_tflops"] = achieved
        result[mode + "_mfu"] = achieved / (gpus * peak_tflops) if peak_tflops else None
        if extra:
            historical = (work[mode] - extra) / (seconds * 1e12)
            result["historical_" + mode + "_mfu"] = historical / (gpus * peak_tflops) if peak_tflops else None
    return result
