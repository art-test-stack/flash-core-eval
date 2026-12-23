"""Independent hand-calculated numerical and structural research diagnostics."""

from copy import deepcopy
import json
import math
from types import SimpleNamespace

import pytest

from benchmarks.metrics import Evidence, QuestionAudit, compare
from flash_core_eval.results import TaskAggregate


def result(scores=(1.0, 1.5), *, proxy=False, lm=False, qid="q"):
    record = QuestionAudit(
        question_id=qid, task="task", kind="lm" if lm else "mc", gold=7,
        n_options=1 if lm else 2, winner=-1 if lm else min(zip(scores, (7, 3)))[1],
        correct=True if lm else min(zip(scores, (7, 3)))[1] == 7,
        option_scores=list(scores[:1] if lm else scores),
        score_spans=[(2, 3)] * (1 if lm else 2),
        token_ids=[[1, 2, 4]] if lm else [[1, 2, 4], [1, 2, 5]],
        cropped=[False] * (1 if lm else 2), batch_rows=[(0, i) for i in range(1 if lm else 2)],
        event_nlls=[] if proxy else list(scores[:1] if lm else scores),
        greedy_tokens=[4] if lm else [], option_ids=[0] if lm else [7, 3],
        score_kind="ranking_proxy" if proxy else "nll")
    n_correct = int(record.correct)
    aggregate = TaskAggregate("task", record.kind, 1, n_correct, float(n_correct), 0.0, float(n_correct), 4, 1)
    tasks = {"task": aggregate}
    return Evidence(tasks, "full", [record], {qid: (record.winner, record.correct)},
                    {qid: record.greedy_tokens} if lm else {}, scoring="rank" if proxy else "exact")


def test_exact_drift_reports_pairs_and_probability_without_a_numerical_gate():
    reference, candidate = result(), result((1.1, 1.3))
    report = compare(reference, candidate, material_nll=0.15)
    assert report["structural_failures"] == []
    assert report["token_nll"]["mean_signed"] == pytest.approx(-0.05)
    assert report["token_nll"]["mean_absolute"] == pytest.approx(0.15)
    assert report["token_nll"]["p90_absolute"] == pytest.approx(0.19)
    assert report["token_nll"]["material_fraction"] == 0.5
    assert report["material_token_change_questions"]["fraction_of_exact_questions"] == 1
    probability = report["token_nll"]["relative_probability_change"]
    assert probability["mean_signed"] == pytest.approx((math.expm1(-0.1) + math.expm1(0.2)) / 2)
    assert report["core"]["absolute_drift"] == 0
    json.dumps(report, allow_nan=False)


def test_proxy_compares_invariant_margins_and_winner_ids_only():
    reference, candidate = result(), result((-99.0, -98.5), proxy=True)
    report = compare(reference, candidate)
    assert report["structural_failures"] == []
    assert report["token_nll"]["n"] == report["option_nll"]["n"] == 0
    assert report["ranking_proxy_additive_invariant_margins"]["maximum_absolute"] == 0
    assert report["coverage"]["ranking_proxy_questions"] == 1
    candidate = result((1.5, 1.0))
    report = compare(reference, candidate)
    assert report["structural_failures"] == []
    assert report["winner_flips"]["records"][0]["candidate_winner_id"] == 3
    assert report["winner_flips"]["records"][0]["reference_margin"] == 0.5
    assert report["winner_flips"]["records"][0]["excess_reference_nll"] == 0.5
    assert report["decisions"] == dict(questions=1, changed=1, correct_to_incorrect=1,
                                       incorrect_to_correct=0, wrong_to_wrong=0)
    assert report["core"]["signed_drift"] == -1


def test_auto_accepts_only_executed_single_predictor_proxies():
    candidate = result(proxy=True)
    candidate.scoring = "auto"
    assert not compare(result(), candidate)["structural_failures"]
    candidate.audit[0].token_ids[1][1] += 1
    assert any("eligibility" in error for error in compare(result(), candidate)["structural_failures"])
    candidate.audit[0].token_ids[1][1] -= 1
    candidate.scoring = "exact"
    assert compare(result(), candidate)["structural_failures"]


def test_wrong_to_wrong_counts_changed_winner_without_accuracy_change():
    a, b = result((2., 1.)), result((1., 2.))
    for r in (a, b):
        r.audit[0].gold = 9
        r.audit[0].option_ids.append(9)
        r.audit[0].option_scores.append(3.)
        r.audit[0].event_nlls.append(3.)
        r.audit[0].score_spans.append((2, 3))
        r.audit[0].token_ids.append([1, 2, 6])
        r.audit[0].cropped.append(False)
        r.audit[0].batch_rows.append((0, 2))
        r.audit[0].n_options = 3
        r.audit[0].correct = False
        r.per_task["task"].n_correct = 0
        r.per_task["task"].a_t = r.per_task["task"].c_t = 0.
    report = compare(a, b)
    assert not report["structural_failures"] and not report["correctness_changed_question_ids"]
    assert report["decisions"]["changed"] == report["decisions"]["wrong_to_wrong"] == 1


def test_structural_faults_and_nonfinite_are_reported():
    reference = result()
    for mutate in (
        lambda x: x.audit.append(deepcopy(x.audit[0])),
        lambda x: x.audit[0].token_ids[0].__setitem__(0, 9),
        lambda x: setattr(x.audit[0], "gold", 3),
        lambda x: x.audit[0].option_scores.__setitem__(0, math.nan),
        lambda x: setattr(x.per_task["task"], "n_correct", 0),
        lambda x: setattr(x.audit[0], "score_kind", "unknown"),
        lambda x: x.skipped.append({"question_id": "q", "task": "task"}),
        lambda x: setattr(x, "audit", None),
        lambda x: x.audit[0].event_nlls.pop(),
    ):
        candidate = deepcopy(reference)
        mutate(candidate)
        report = compare(reference, candidate)
        assert report["structural_failures"]
        json.dumps(report, allow_nan=False)


def test_lm_decisions_and_empty_ranks_have_explicit_denominators():
    reference, candidate = result(lm=True), result(lm=True)
    candidate.audit[0].greedy_tokens = [5]
    candidate.audit[0].correct = False
    candidate.per_task["task"].n_correct = 0
    candidate.per_task["task"].a_t = candidate.per_task["task"].c_t = 0.0
    report = compare(reference, candidate)
    assert report["structural_failures"] == []
    assert report["lm_disagreement"]["token_fraction"] == 1
    assert report["lm_disagreement"]["outcomes"] == report["lm_disagreement"]["questions"] == 1
    assert compare(candidate, reference)["decisions"]["incorrect_to_correct"] == 1
    assert report["winner_flips"]["rate"] is None
    empty = result()
    empty.audit = []
    empty.per_task = {}
    report = compare(empty, empty)
    assert report["structural_failures"] == []
    assert report["coverage"]["paired_questions"] == 0
    json.dumps(report, allow_nan=False)


def test_ties_keep_option_ids_and_probability_overflow_is_explicit():
    report = compare(result((1.0, 1.0)), result((1.0, 1.0)))
    assert report["structural_failures"] == []
    wrong = result((1.0, 1.0))
    wrong.audit[0].winner = 7
    assert compare(result((1.0, 1.0)), wrong)["structural_failures"]
    report = compare(result((1200.0, 1201.0)), result((0.0, 1.0)))
    probability = report["token_nll"]["relative_probability_change"]
    assert probability["unrepresentable_values"] == 2
    assert probability["mean_signed"] is None
    json.dumps(report, allow_nan=False)


def test_verified_uniform_sampling_reports_paired_interval():
    reference, candidate = result(), result()
    reference.audit.extend(result(qid="q2").audit)
    candidate.audit.extend(result((1.5, 1.0), qid="q2").audit)
    for record in (reference, candidate):
        stats = record.per_task["task"]
        stats.n_selected = stats.n_evaluated = 2
        stats.n_correct = sum(q.correct for q in record.audit)
        stats.a_t = stats.c_t = stats.n_correct / 2
    measured = compare(reference, candidate, uniform_sample=True)
    assert measured["structural_failures"] == []
    assert measured["population_weighted_core"]["absolute_drift"] == 0.5
    interval = measured["uncertainty"]["paired_core_interval"]
    assert interval["low"] == pytest.approx(-0.5 - 1.96 * math.sqrt(0.125))
    assert interval["high"] == pytest.approx(-0.5 + 1.96 * math.sqrt(0.125))
    assert compare(reference, reference, uniform_sample=True)["uncertainty"]["paired_core_interval"] is None


def test_critical_rank_timing_and_memory_boundaries(monkeypatch):
    from benchmarks import run

    events = []
    times = iter((1., 3.))
    monkeypatch.setattr(run, "perf_counter", lambda: events.append("clock") or next(times))
    monkeypatch.setattr(run, "_sync", lambda d: events.append("sync"))
    for name, value in (("memory_allocated", 3), ("reset_peak_memory_stats", None),
                        ("max_memory_allocated", 7), ("max_memory_reserved", 9)):
        monkeypatch.setattr(run.torch.cuda, name, lambda d, key=name, n=value: events.append(key) or n)
    ranks = SimpleNamespace(barrier=lambda: events.append("barrier"),
                            maximum=lambda t, d: events.append(("max", t)) or 5.,
                            all_values=lambda m: events.append("gather") or [m, dict(m, allocated=8)])
    result, elapsed, memory = run._measure(run.torch.device("cuda"), ranks,
                                           lambda: events.append("evaluate") or 42, memory=True)
    assert (result, elapsed) == (42, 5.)
    assert memory[0] == dict(allocated=7, reserved=9, increase=4) and memory[1]["allocated"] == 8
    assert events == ["sync", "barrier", "memory_allocated", "reset_peak_memory_stats",
                      "clock", "evaluate", "sync", "clock", "max_memory_allocated",
                      "max_memory_reserved", ("max", 2.), "gather"]


def test_distributed_linear_estimate_and_tp_agreement(monkeypatch):
    from benchmarks.metrics import linear_work, rates
    from benchmarks.placement import Placement

    mesh = Placement(tp=2, dp=2)
    ranks = [(10, 8, 3, 0)] * 2 + [(7, 6, 2, 4)] * 2
    monkeypatch.setattr(Placement, "all_values", lambda self, v: ranks)
    counts = dict(zip(("physical_tokens", "unique_tokens", "full_vocab_states", "candidate_dots"),
                      map(sum, zip(*mesh.replicas(ranks[0])))))
    cfg = SimpleNamespace(model_type="llama", hidden_size=8, num_attention_heads=2,
                          num_key_value_heads=1, num_hidden_layers=2, intermediate_size=16, vocab_size=32)
    work = linear_work(cfg, counts, mesh.tp, full_head=False)
    assert work == dict(physical=2*(17*1152 + 2*5*256) + 128, unpadded=2*(14*1152 + 2*5*256) + 128,
                        candidate=2*2*8*4, probe=0)
    partitioned = linear_work(cfg, counts, mesh.tp, full_head=False, sharded=True)
    assert partitioned["candidate"] == 2*8*4
    assert partitioned["physical"] == 2*(17*1152 + 5*256) + 64
    for mode in ("physical", "unpadded"):
        value = work[mode] / 2e12
        assert rates(work, 2, 4, None)[mode+"_tflops"] == value
        assert rates(work, 2, 4, None)[mode+"_mfu"] is None
        estimate = rates(work, 2, 4, 989.5)
        assert estimate[mode+"_mfu"] == value / (4*989.5)
        assert estimate["historical_"+mode+"_mfu"] == (work[mode]-128) / 2e12 / (4*989.5)
    counts.update(probe_positions=6, candidate_dots=0)
    replay = linear_work(cfg, counts, mesh.tp, full_head=True)
    assert replay["probe"] == 12 * (1152 + 2*256)
    assert replay["unpadded"] == (28 + 12) * (1152 + 2*256)
    ranks[-1] = ranks[0]
    with pytest.raises(ValueError, match="TP ranks disagree"):
        mesh.replicas(ranks[0])


def test_public_constructor_receives_mesh_and_batch_limit(monkeypatch):
    from unittest.mock import Mock
    from benchmarks import run

    constructor = Mock()
    monkeypatch.setattr(run, "BenchmarkEvaluator", constructor)
    adapter, dataset, mesh = object(), object(), object()
    public = dict(batch_size=96, scoring="auto", max_seq_len=4096, seed=7)
    run._resolve(public, dataset, {}, device_mesh=mesh)(adapter, dataset)
    constructor.assert_called_once_with(adapter, device_mesh=mesh, batch_size=96, max_seq_len=4096, seed=7)
    constructor.return_value.prepare_eval.assert_called_once_with(dataset)


def test_grouped_baseline_checks_actual_forward_membership():
    from types import SimpleNamespace
    from benchmarks.run import grouped_questions

    row = SimpleNamespace(option_ids=[0, 1], batch_rows=[(0, 0), (0, 1)])
    evidence = SimpleNamespace(audit=[row])
    assert grouped_questions(evidence)
    row.batch_rows = [(0, 0), (1, 0)]
    assert not grouped_questions(evidence)
    row.batch_rows = [(0, 0, 0), (1, 0, 0)]
    assert not grouped_questions(evidence)


def test_controlled_sizing_reuses_limits_and_rechecks_capacity(monkeypatch):
    from types import SimpleNamespace
    from benchmarks.run import BenchmarkEvaluator
    from flash_core_eval import batching

    evaluator = BenchmarkEvaluator.__new__(BenchmarkEvaluator)
    with pytest.raises(RuntimeError, match="requires sizing state"):
        evaluator.setup_batching([], 258)
    evaluator.device = SimpleNamespace(type="cpu")
    evaluator.adapter = evaluator.config = evaluator.scoring = None
    evaluator._benchmark_sizing = {}
    values = iter([(4, {"q": 4}, 128), (4, {"q": 4}, 256), (4, {"q": 4}, 112), (4, {"q": 4}, 64)])
    monkeypatch.setattr(batching, "batch_limits", lambda *a, **k: next(values))
    assert evaluator.setup_batching([], 258) == (4, {"q": 4}, 128)
    evaluator._benchmark_sizing["peak_positions"] = 96
    assert evaluator.setup_batching([], 258) == (4, {"q": 4}, 128)
    assert evaluator.setup_batching([], 258) == (4, {"q": 4}, 112)
    with pytest.raises(MemoryError, match="no longer fits"):
        evaluator.setup_batching([], 258)


@pytest.mark.parametrize("lm", [False, True])
def test_distributed_evidence_retains_replica_ownership(lm):
    from benchmarks.observe import audit
    from dataclasses import replace

    first, second = result(lm=lm, qid="a"), result(lm=lm, qid="b")
    reference = replace(first, audit=first.audit + second.audit,
                        decisions=first.decisions | second.decisions,
                        predictions=first.predictions | second.predictions)
    shards = []
    for evidence in (first, second):
        a = evidence.audit[0]
        shards.append({"samples": {(a.question_id, option): (0, row, "lm" if lm else "exact", 1., [1.])
                                   for row, option in enumerate(a.option_ids)}})
    observed = audit(reference, reference, shards, "exact")
    assert observed.audit[0].batch_rows[0] == (0, 0, 0)
    assert observed.audit[1].batch_rows[0] == (1, 0, 0)
    assert [a.question_id for a in observed.audit] == ["a", "b"]


@pytest.mark.parametrize("details", [False, True])
def test_profiler_calls_the_measured_reporting_mode(details):
    from functools import partial
    from unittest.mock import Mock
    from benchmarks import run
    from benchmarks.profile import profile

    evaluate = Mock()
    plan = SimpleNamespace(_plan=SimpleNamespace(forwards=[]), evaluate=evaluate,
                           _benchmark_return_details=details)
    profile(plan, run.torch.device("cpu"), partial(run._run, plan))
    evaluate.assert_called_once_with(return_details=details)


def test_public_context_and_external_replay_share_model_and_laptop_bounds(monkeypatch):
    from unittest.mock import Mock
    from benchmarks import run

    adapter = SimpleNamespace(device=run.torch.device("cuda"), capabilities=SimpleNamespace(max_context=8192))
    public = dict(batch_size=96, scoring="auto")
    dataset = object()
    constructor = Mock()
    monkeypatch.setattr(run, "BenchmarkEvaluator", constructor)
    run._resolve(public, dataset, {})(adapter, dataset)
    constructor.assert_called_once_with(adapter, batch_size=96)

    replay = Mock()
    monkeypatch.setattr(run.external, "prepare", replay)
    for cell, expected in (({}, 8192), ({"max_seq_len": 4096}, 4096)):
        run._resolve(dict(cell, engine="nanochat"), dataset, {})(adapter, dataset)
        assert replay.call_args.kwargs["context"] == run._context(cell, adapter) == expected
    adapter.device = run.torch.device("cpu")
    assert run._context(public, adapter) == 258
    with pytest.raises(ValueError, match="laptop"):
        run._context({"max_seq_len": 4096}, adapter)


def test_timed_lm_changes_distinguish_match_flags_and_available_greedy_ids():
    from benchmarks.metrics import timed_drift

    before, after = result(lm=True), result(lm=True)
    after.decisions["q"] = (-1, False)
    after.predictions["q"] = [5]
    drift = timed_drift(before, after)
    assert drift["lm_outcome_changes"] == {"q": [True, False]}
    assert drift["greedy_changes"] == {"q": [[0, 4, 5]]}
    after.predictions.clear()
    assert "greedy_changes" not in timed_drift(before, after)


def test_matched_reporting_controls_require_equal_execution_geometry():
    from pathlib import Path
    from benchmarks import run

    baseline, *cells = run.expand(Path(run.__file__).parent / "configs/outputs.toml")
    assert baseline["engine"] == "nanochat" and baseline["attn_implementation"] == "sdpa"
    assert all(c["max_seq_len"] == 4096 for c in cells)
    assert [run._outputs(c) for c in cells] == ["aggregate", run._outputs(baseline)] * 2
    assert run._outputs({"engine": "harness"}) != run._outputs(baseline)
    rows = [_reporting_cell(i, c) for i, c in enumerate(cells)]
    rows[2]["audit_geometry_sha256"] = ("changed",)
    run._compare_outputs(rows)
    assert rows[1]["reused"]["materialization"] == dict(aggregate_cell=0, median_extra_s=1)
    assert "materialization" not in rows[3]["reused"]
    assert rows[3]["materialization_unavailable"] == "different execution geometry"


def _reporting_cell(i, options):
    from benchmarks.metrics import timed_drift

    actual = result()
    if not options.get("return_details"):
        actual.decisions = None
    observations = [dict(timed_drift(result(), actual), stage=stage, geometry_matches_audit=True,
                         aggregate_matches_audit=True)
                    for stage in ("first", "measured 0 reused", "measured 1 reused", "measured 2 reused")]
    return dict(cell=i, options=dict(options, lifecycle="reused"), workload="fixed",
                geometry_sha256=("fixed",), audit_geometry_sha256=("fixed",),
                reporting_agreement=True, timed_observations=observations, drift={"qualified": False},
                repeats=3, warmups=0, reused=dict(samples_s=[2, 4, 7] if options.get("return_details") else [1, 4, 5]))


@pytest.mark.parametrize("mutate,issue", [
    (lambda pair: pair.pop(0), "missing aggregate control"),
    (lambda pair: pair.append(_reporting_cell(3, {})), "ambiguous aggregate control"),
    (lambda pair: pair[1].pop("reporting_agreement"), "missing untimed reporting comparison"),
    (lambda pair: pair[0].update(reporting_agreement=False), "untimed aggregate and detailed results disagree"),
    (lambda pair: pair[1]["timed_observations"].pop(), "missing or misaligned timed observations"),
    (lambda pair: pair[0]["reused"]["samples_s"].pop(), "incomplete timing samples"),
    (lambda pair: pair[1]["timed_observations"][0].pop("per_task"), "first missing aggregate evidence"),
    (lambda pair: pair[1]["timed_observations"][-1].update(aggregate_matches_audit=False),
     "measured 2 reused aggregates disagree with audit"),
])
def test_reporting_mismatch_preserves_timings_and_method_drift(mutate, issue):
    from benchmarks.run import _compare_outputs

    detailed = _reporting_cell(2, dict(return_details=True))
    pair = [_reporting_cell(1, {}), detailed]
    mutate(pair)
    before = deepcopy(pair)
    _compare_outputs(pair)
    assert issue in detailed.pop("materialization_unavailable")
    assert pair == before


def test_individually_stable_cells_can_disagree_despite_equal_overall_scores():
    from benchmarks.run import _compare_outputs

    control, detailed = _reporting_cell(1, {}), _reporting_cell(2, dict(return_details=True))
    for cell, correct in ((control, 1), (detailed, 0)):
        for row in cell["timed_observations"]:
            row["evaluated"] = 2
            row["aggregate"].update(reference=0.5, candidate=0.5)
            row["per_task"] = {name: dict(row["per_task"]["task"], correct=n)
                               for name, n in (("a", correct), ("b", 1 - correct))}
    _compare_outputs([control, detailed])
    assert "materialization" not in detailed["reused"]
    assert "aggregates differ from aggregate control" in detailed["materialization_unavailable"]


def test_release_comparison_cli():
    from benchmarks import run

    args, _, sample = run._parse_args(["--questions", "506"])
    assert (args.model, args.device, args.repeats) == ("Nanbeige/Nanbeige4-3B-Base", "cuda", 4)
    assert [c.get("engine", "flash") for c in sample] == ["nanochat", "harness", "lighteval", "flash"]
    assert all(c["questions"] == 506 and c["seed"] == 7 and "per_task" not in c for c in sample)
    assert sample[-1]["scoring"] == "auto"
    full, _, comparison = run._parse_args(["--full", "--model", "org/model"])
    assert full.model == "org/model"
    assert comparison == [dict(c, questions="all") for c in sample]

    local = [str(args.config), "--checkpoint", "model", "--artifact", "data"]
    for invalid in (["--questions", "0"], ["--questions", "1", "--full"],
                    ["--full", "--artifact", "data"], local):
        with pytest.raises(SystemExit):
            run._parse_args(invalid)
    for name in ("manifest", "policy", "exclusions"):
        local.extend([f"--{name}-sha256", "a" * 64])
    replay, _, cells = run._parse_args(local)
    assert replay.model is None and (replay.device, replay.repeats) == ("cpu", 3)
    assert cells[-1]["scoring"] == "rank"
    assert all(c["per_task"] == 23 and "questions" not in c for c in cells)
