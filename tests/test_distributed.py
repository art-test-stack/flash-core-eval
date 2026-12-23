"""Simulate caller-owned groups inside one process without starting distributed jobs."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from dataclasses import fields
from threading import Barrier, local
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from test_evaluator import (
    artifact, big_prepared, isolate_prepared_cache, model, prepared, stock_reference, strat_artifact, tok,
)
from flash_core_eval import FlashCoreEval, ModelAdapter
from flash_core_eval.results import EvaluatorError
from flash_core_eval.scoring import NativeHead, _BatchScorer, token_nll, lm_argmax


class Group:
    def __init__(self, ranks):
        self.ranks = tuple(ranks)
        self.wait = Barrier(len(self.ranks), timeout=12)
        self.inputs = {}
        self.calls = []

    def exchange(self, rank, op, data):
        assert rank in self.ranks
        self.inputs[rank] = op, data
        leader = self.wait.wait() == 0
        assert all(self.inputs[r][0] == op for r in self.ranks)
        result = [self.inputs[r][1] for r in self.ranks]
        if leader:
            self.calls.append(op)
        self.wait.wait()
        return result


@pytest.fixture
def simulate(monkeypatch):
    from contextlib import nullcontext
    import flash_core_eval.model as modeling
    # Each simulated process has a private model. A shared lock would block TP peers.
    monkeypatch.setattr(modeling, "_inference_lock", nullcontext())
    worker = local()

    def gather(out, value, group):
        out[:] = group.exchange(worker.rank, "object", deepcopy(value))

    def gather_tensors(out, value, group):
        out[:] = group.exchange(worker.rank, ("tensor", value.shape), value.clone())

    def reduce(tensor, op=dist.ReduceOp.SUM, group=None):
        assert tensor.dtype in (torch.int64, torch.float32)
        data = torch.stack(group.exchange(worker.rank, (op, tensor.shape), tensor.clone()))
        fn = {dist.ReduceOp.SUM: torch.sum, dist.ReduceOp.MAX: torch.amax, dist.ReduceOp.MIN: torch.amin}[op]
        tensor.copy_(fn(data, dim=0))

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: worker.rank if group is None else group.ranks.index(worker.rank))
    monkeypatch.setattr(dist, "get_world_size", lambda group: len(group.ranks))
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: group.ranks)
    monkeypatch.setattr(dist, "all_gather_object", gather)
    monkeypatch.setattr(dist, "all_gather", gather_tensors)
    monkeypatch.setattr(dist, "all_reduce", reduce)

    def run(tp, dp, fn):
        ranks = [7, 2, 13, 5, 23, 8, 11, 40][:tp*dp]
        # Process-group ordering need not match across rows or columns.
        rows = [Group(ranks[i:i+tp][::(-1 if i // tp % 2 else 1)]) for i in range(0, len(ranks), tp)]
        cols = [Group(ranks[i::tp][::(-1 if i % 2 else 1)]) for i in range(tp)]

        def call(i):
            worker.rank = ranks[i]
            groups = {"tp": rows[i//tp], "dp": cols[i%tp]}
            return fn(i, groups)

        with ThreadPoolExecutor(len(ranks)) as pool:
            return list(pool.map(call, range(len(ranks))))
    return run


@pytest.mark.parametrize("tp,dp", [(1, 1), (1, 2), (1, 4), (2, 1), (4, 1), (2, 2), (2, 4)])
def test_mesh_replay(simulate, big_prepared, model, tok, tp, dp):
    reference = FlashCoreEval(model, tok, batch_size=4, seed=7).prepare_eval(big_prepared, alpha=.5).evaluate(return_details=True)
    stock, _, score, _ = stock_reference(model, tok, big_prepared)
    assert score == reference.subset_score
    assert reference.decisions == {q: (out[4], out[3]) for q, out in stock.items()}

    def check(i, groups):
        axes = {k: group for k, group in groups.items() if len(group.ranks) > 1}
        mesh = SimpleNamespace(mesh_dim_names=tuple(axes), get_group=axes.get) if axes else None
        source = copy(big_prepared)
        seen = []

        def rows(ids):
            seen.extend(ids)
            return big_prepared.rows(ids)

        source.rows = rows
        live = deepcopy(model).train()
        monitor = FlashCoreEval(live, tok, batch_size=4, seed=7, device_mesh=mesh).prepare_eval(source, alpha=.5)
        plan = monitor._plan
        full = monitor.evaluate(return_details=True)
        compact = monitor.evaluate(return_details=False)
        assert monitor._plan is plan and live.training
        assert compact._reporting_rank == full._reporting_rank == (i == 0)
        assert compact.decisions is compact.predictions is compact.skipped is compact.cropped is None
        assert full.counts == compact.counts == reference.counts
        assert {f.name for f in fields(full.counts)} == {
            "questions_correct", "questions_evaluated", "questions_skipped", "cropped_rows"}
        assert full.per_task == compact.per_task == reference.per_task
        assert full.weighted == compact.weighted == reference.weighted
        assert full.subset_score == compact.subset_score == reference.subset_score
        assert list(full.decisions.items()) == list(reference.decisions.items())
        assert list(full.predictions.items()) == list(reference.predictions.items())
        if dp > 1:
            stats, evidence, replay = groups["dp"].calls[-3:]
            assert stats == replay == (dist.ReduceOp.SUM, (3 + len(full.per_task),))
            assert evidence == (dist.ReduceOp.SUM, (18 + sum(map(len, full.predictions.values())),))
        with torch.no_grad():
            live.lm_head.weight.zero_()
        assert monitor.evaluate(return_details=True).predictions != full.predictions
        assert seen == list(reference.decisions)[i // tp::dp]
        return [(step.input_ids.tolist(), step.positions.tolist()) for step in plan.forwards]

    geometry = simulate(tp, dp, check)
    assert all(g == geometry[i // tp * tp] for i, g in enumerate(geometry))


def test_empty_replicas(simulate, prepared, model, tok):
    reference = FlashCoreEval(model, tok, batch_size=4).prepare_eval(prepared, max_seq_len=4).evaluate(return_details=True)

    def check(i, groups):
        monitor = FlashCoreEval(deepcopy(model), tok, batch_size=4, device_mesh=groups).prepare_eval(prepared, max_seq_len=4)
        full = monitor.evaluate(return_details=True)
        compact = monitor.evaluate(return_details=False)
        assert full.counts == compact.counts == reference.counts
        assert full.per_task == compact.per_task == reference.per_task
        assert full.decisions == reference.decisions and full.predictions == reference.predictions
        assert full.skipped == reference.skipped and len(full.cropped) == len(reference.cropped)
        return bool(monitor._plan.forwards)

    assert not all(simulate(1, 6, check))


def test_weighted_strata(simulate, strat_artifact, model, tok):
    options = dict(ranks="hand", stratified_cap=4, alpha=.5)
    reference = FlashCoreEval(model, tok, batch_size=4).prepare_eval(strat_artifact, **options).evaluate(return_details=True)
    models = [deepcopy(model) for _ in range(2)]

    def check(i, groups):
        plan = FlashCoreEval(models[i], tok, batch_size=4, device_mesh={"dp": groups["dp"]}).prepare_eval(strat_artifact, **options)
        for compact in (True, False):
            result = plan.evaluate(return_details=not compact)
            assert result.stratified.per_task == reference.stratified.per_task
            assert result.stratified.c_alpha == reference.stratified.c_alpha
            assert result.stratified.n_selected == reference.stratified.n_selected
            if not compact:
                assert list(result.decisions.items()) == list(reference.decisions.items())
                assert result.predictions == reference.predictions
            assert result.weighted == reference.weighted and result.per_task == reference.per_task

    simulate(1, 2, check)


def test_coordinated_failures(simulate, prepared, model, tok, monkeypatch):
    models = [deepcopy(model) for _ in range(4)]
    update = _BatchScorer.update

    def fail_one(scorer, *args):
        if dist.get_rank() == 7 and models[0].fail:
            raise EvaluatorError("scoring failure")
        update(scorer, *args)

    monkeypatch.setattr(_BatchScorer, "update", fail_one)

    def check(i, groups):
        if i == 0:
            models[i]._device_mesh = SimpleNamespace(mesh_dim_names=("tp",), get_group=lambda _: groups["dp"])
        with pytest.raises(EvaluatorError, match="TP groups differ|peer evaluation failed"):
            FlashCoreEval(models[i], tok, batch_size=4, device_mesh=groups)
        if i == 0:
            del models[i]._device_mesh
        monitor = FlashCoreEval(models[i], tok, batch_size=4, device_mesh=groups)
        with pytest.raises(EvaluatorError, match="batch_size|peer evaluation failed"):
            monitor.prepare_eval(prepared, batch_size=0 if i == 0 else 1)
        with pytest.raises(EvaluatorError, match="workload|peer evaluation failed"):
            monitor.prepare_eval(prepared, seed=i)
        with pytest.raises(EvaluatorError, match="TP execution layout|peer evaluation failed"):
            monitor._prepare_eval(prepared, strategy="ordinary", attention_backend="native" if i else "torch")
        monitor.prepare_eval(prepared, batch_size=1)
        if i == 0:
            models[i].config.vocab_size += 1
        with pytest.raises(EvaluatorError, match="capabilities changed|peer evaluation failed"):
            monitor.evaluate(return_details=True)
        if i == 0:
            models[i].config.vocab_size -= 1
        calls = []
        hook = models[i].model.register_forward_pre_hook(lambda *_: calls.append(1))
        models[i].fail = True
        with pytest.raises(EvaluatorError, match="scoring failure|peer evaluation failed"):
            monitor.evaluate(return_details=False)
        hook.remove()
        assert len(calls) == len(monitor._plan.forwards)
        if i == 0:
            assert len(calls) > 1
        models[i].fail = False
        with pytest.raises(EvaluatorError, match="return_details"):
            monitor.evaluate(return_details=i == 0)
        if i == 0:
            with torch.no_grad():
                models[i].lm_head.weight.fill_(torch.nan)
        with pytest.raises(EvaluatorError, match="nonfinite"):
            monitor.evaluate(return_details=True)

    simulate(2, 2, check)


def test_complete_core_and_singleton_axes(simulate, model, tok):
    from flash_core_eval.data import CORE_TASKS, PreparedData, PreparedDataset

    data = PreparedData()
    for task in CORE_TASKS:
        data.token_ids.extend([1, 2, 3])
        data.row_offsets.append(len(data.token_ids))
        data.question_ids.append(task)
        data.options.append(0)
        data.tasks.append(task)
        data.kinds.append("lm")
        data.score_start.append(2)
        data.score_end.append(3)
        data.gold.append(-1)
        data.cropped.append(0)
    ds = PreparedDataset(data)
    ds.task_table = [dict(task=t, type="lm", n_selected=1, N_t=1, random_baseline=0) for t in CORE_TASKS]
    reference = FlashCoreEval(model, tok, batch_size=4).prepare_eval(ds).evaluate(return_details=True)
    assert reference.core is not None

    def check(i, groups):
        mesh = SimpleNamespace(mesh_dim_names=("dp", "tp"), get_group=groups.get)
        for placement in (groups, mesh):
            monitor = FlashCoreEval(deepcopy(model), tok, batch_size=4, device_mesh=placement).prepare_eval(ds)
            result = monitor.evaluate(return_details=False)
            assert result.core == reference.core and result.per_task == reference.per_task
            assert result.counts.questions_evaluated == len(CORE_TASKS)
            if len(groups["dp"].ranks) > 1:
                assert groups["dp"].calls[-1] == (dist.ReduceOp.SUM, (3 + len(CORE_TASKS),))
            else:
                assert not groups["dp"].calls

    simulate(1, 1, check)
    simulate(1, 4, check)


def test_ordinary_ddp_ignores_unrelated_mesh(model, tok, prepared):
    reference = FlashCoreEval(model, tok, batch_size=4).prepare_eval(prepared).evaluate(return_details=True)
    model._device_mesh = SimpleNamespace(mesh_dim_names=("dp",))
    wrapper = torch.nn.parallel.DistributedDataParallel.__new__(torch.nn.parallel.DistributedDataParallel)
    torch.nn.Module.__init__(wrapper)
    wrapper.module = model
    monitor = FlashCoreEval(wrapper, tok, batch_size=4).prepare_eval(prepared)
    assert monitor.adapter.model is model
    assert monitor.evaluate(return_details=True).decisions == reference.decisions


def test_missing_attention_on_one_rank_replans_for_all(simulate, prepared, model, tok, monkeypatch):
    import flash_core_eval.evaluator as evaluator

    def choose(monitor):
        if monitor.config.device_mesh.rank == 0:
            raise evaluator.UnsupportedBackendError("missing kernel")
        return {"attention_backend": "torch", "strategy": "packed"}

    monkeypatch.setattr(evaluator, "_automatic_attention", choose)

    def prepare(i, groups):
        monitor = FlashCoreEval(deepcopy(model), tok, batch_size=4, device_mesh=groups)
        return monitor.prepare_eval(prepared)._plan.attention.name

    with pytest.warns(RuntimeWarning, match="portable attention"):
        assert simulate(2, 2, prepare) == ["native"] * 4


def test_preparation_agreement(simulate, big_prepared, model, tok):
    def check(i, groups):
        axis = groups["tp"] if len(groups["tp"].ranks) > 1 else groups["dp"]
        with pytest.raises(EvaluatorError, match="rectangle"):
            FlashCoreEval(model, tok, batch_size=4, device_mesh={"tp": axis, "dp": axis})
        monitor = FlashCoreEval(deepcopy(model), tok, batch_size=4, device_mesh=groups)
        with pytest.raises(EvaluatorError, match="workload|peer evaluation failed"):
            monitor._prepare_eval(big_prepared, strategy="ordinary", attention_backend="native" if i else "torch")
        source = copy(big_prepared)
        source.token_ids = big_prepared.token_ids.clone()
        if i == 0:
            source.token_ids.numpy()[-1] += 1
        with pytest.raises(EvaluatorError, match="workload|peer evaluation failed"):
            monitor.prepare_eval(source)
        if len(groups["tp"].ranks) > 1:
            with pytest.raises(EvaluatorError, match="layout|peer evaluation failed"):
                monitor.prepare_eval(big_prepared, batch_size=1 if i == 0 else 4)
        else:
            options = {"batch_size": 1} if i == 0 else {}
            monitor.prepare_eval(big_prepared, **options)

    simulate(1, 2, check)
    simulate(2, 1, check)


def test_detectable_tp_requires_explicit_mesh(simulate, model, tok):
    def check(i, groups):
        live = deepcopy(model)
        live._tp_size = 2
        with pytest.raises(EvaluatorError, match="explicit evaluator TP"):
            FlashCoreEval(live, tok, batch_size=4)
        live.tp_group = groups["tp"]
        FlashCoreEval(live, tok, batch_size=4, device_mesh=groups)
        for owned in (groups, SimpleNamespace(mesh_dim_names=("tp",), get_group=groups.get)):
            live = deepcopy(model)
            live._device_mesh = owned
            with pytest.raises(EvaluatorError, match="explicit evaluator TP"):
                FlashCoreEval(live, tok, batch_size=4)
            with pytest.raises(EvaluatorError, match="explicit evaluator TP|peer evaluation failed"):
                FlashCoreEval(live, tok, batch_size=4, device_mesh={"dp": groups["dp"]})
            monitor = FlashCoreEval(live, tok, batch_size=4, device_mesh={"tp": groups["tp"]})
            assert monitor.config.device_mesh.tp is groups["tp"]
    simulate(2, 1, check)


@pytest.mark.parametrize("mode,dp", [("auto", 1), ("exact", 2)])
def test_vocabulary_shards(simulate, big_prepared, model, tok, mode, dp, monkeypatch):
    from flash_core_eval import data
    reference = FlashCoreEval(model, tok, batch_size=4).prepare_eval(big_prepared, scoring=mode).evaluate(return_details=True)
    vocab = model.config.vocab_size
    full = copy(big_prepared)
    full.config = "full"
    monkeypatch.setattr(data, "stock_artifact", lambda tasks, cap: full)

    def check(i, groups):
        live = deepcopy(model)
        start, stop = (0, 70) if i % 2 == 0 else (70, vocab)
        weight = live.lm_head.weight.detach()[start:stop].clone()
        padding = torch.full_like(weight[:1], torch.nan)
        live.lm_head.weight = torch.nn.Parameter(torch.cat((weight, padding)))
        adapter = ModelAdapter(live, tok, vocab_range=(start, stop))
        monitor = FlashCoreEval(adapter, batch_size=4, device_mesh=groups).prepare_eval(
            big_prepared, scoring=mode, max_predictor_states=2)
        plan = monitor._plan
        result = monitor.evaluate(return_details=True)
        assert result.decisions == reference.decisions
        assert result.predictions == reference.predictions
        assert result.per_task == reference.per_task
        assert monitor.evaluate().counts == result.counts
        if mode == "auto":
            assert any(p.mode == "rank" for step in plan.forwards for p in step.plan.passes)
        else:
            assert monitor.evaluate_full(return_details=True).decisions == result.decisions
            assert monitor._plan is plan
        with torch.no_grad():
            live.lm_head.weight[:-1].zero_()
        tied = monitor.evaluate(return_details=True)
        assert all(t == 0 for tokens in tied.predictions.values() for t in tokens)
        live.lm_head.weight = torch.nn.Parameter(weight)
        assert monitor.evaluate(return_details=True).predictions == reference.predictions

    simulate(2, dp, check)


def test_sharded_scores_and_recoverable_failure(simulate, model, tok, prepared, monkeypatch):
    weights = torch.tensor([[2., 1.], [1., 0.], [1., -2.], [1., 1.], [2., 1.]])
    bias = torch.tensor([1., 0., 0., -1., 1.])
    states = torch.tensor([[1., 1.], [-1., -1.]])
    pairs = torch.tensor([[0, 0], [1, 2], [0, 4]])
    logits = 2 * torch.tanh(torch.nn.functional.linear(states, weights, bias) / 2)
    expected = -logits.log_softmax(-1)[pairs[:, 0], pairs[:, 1]]
    original = NativeHead._linear

    def fail_one(head, hidden, rows):
        if head.valid_vocab == 128 and dist.get_rank() == 7:
            raise EvaluatorError("projection failed")
        return original(head, hidden, rows)

    monkeypatch.setattr(NativeHead, "_linear", fail_one)

    def check(i, groups):
        start, stop = (0, 2) if i == 0 else (2, 5)
        mesh = FlashCoreEval(model, tok, batch_size=4, device_mesh=groups).config.device_mesh
        head = NativeHead(weight=weights[start:stop], bias=bias[start:stop], valid_vocab=5,
                          softcap=2, vocab_range=(start, stop), reduce=mesh.reduce_score)
        torch.testing.assert_close(token_nll(states, head, pairs), expected)
        assert torch.equal(lm_argmax(states, head), logits.argmax(-1))
        from benchmarks.reference import diagnostic_scores
        nll, ids = diagnostic_scores(logits[pairs[:, 0], start:stop], pairs[:, 1], head, groups["tp"], greedy=True)
        torch.testing.assert_close(nll, expected)
        assert torch.equal(ids, logits.argmax(-1)[pairs[:, 0]])
        adapter = ModelAdapter(deepcopy(model), tok, vocab_range=(64*i, 64*i+64))
        monitor = FlashCoreEval(adapter, batch_size=4, device_mesh=groups).prepare_eval(prepared)
        with pytest.raises(EvaluatorError, match="projection failed|peer evaluation failed"):
            monitor.evaluate()

    simulate(2, 1, check)


def test_invalid_vocab_ownership(simulate, model, tok, prepared):
    with pytest.raises(EvaluatorError, match="explicit TP"):
        FlashCoreEval(ModelAdapter(model, tok, vocab_range=(0, 70)), batch_size=4)

    def check(i, groups):
        for other in (None, (69, 128), (71, 128), (70, 127), (70, 129), (70.5, 128)):
            adapter = ModelAdapter(model, tok, vocab_range=other if i else (0, 70))
            with pytest.raises(ValueError, match="ownership|vocabulary|layout|peer evaluation failed"):
                FlashCoreEval(adapter, batch_size=4, device_mesh=groups).prepare_eval(prepared)
        adapter = ModelAdapter(model, tok, vocab_range=(64*i, 64*i+64))
        monitor = FlashCoreEval(adapter, batch_size=4, device_mesh=groups)
        with pytest.raises(EvaluatorError, match="layout"):
            monitor.prepare_eval(prepared, max_predictor_states=2+i)
        with pytest.raises(EvaluatorError, match="Torch scoring"):
            monitor.prepare_eval(prepared, scoring_backend="cuda", strict=False)

    simulate(2, 1, check)


def test_shared_experiment_cache_lifetime(simulate, tmp_path, monkeypatch):
    from pathlib import Path
    from benchmarks.placement import Placement

    workers = Group((0, 1))
    monkeypatch.setattr(Placement, "all_values", lambda p, x: workers.exchange(p.rank, "gather", x))
    monkeypatch.setattr(Placement, "barrier", lambda p: workers.exchange(p.rank, "barrier", None))

    def check(i, groups):
        placement = Placement(dp=2, rank=i)
        with placement.cache_directory(tmp_path) as cache:
            path = Path(cache)
            if i == 0:
                (path / "warm").write_text("reused")
            placement.barrier()
            assert (path / "warm").read_text() == "reused"
        return path

    a, b = simulate(1, 2, check)
    assert a == b and not a.exists()


def test_benchmark_sharded_head_diagnostics(simulate, model, tok, prepared, monkeypatch):
    from benchmarks import placement, run

    # The simulator replicates the tiny CPU trunk and partitions the actual output head.
    workers = Group((0, 1))
    monkeypatch.setattr(placement, "validate_shards", lambda *args: None)
    monkeypatch.setattr(placement.Placement, "all_values", lambda p, x: workers.exchange(p.rank, "gather", x))
    monkeypatch.setattr(placement.Placement, "barrier", lambda p: workers.exchange(p.rank, "barrier", None))
    monkeypatch.setattr(placement.Placement, "maximum", lambda p, t, d: max(p.all_values(t)))
    model.bfloat16()
    cell = dict(strategy="ordinary", attention_backend="native", lifecycle="reused")

    def check(i, groups):
        mesh = placement.Placement(tp=2, rank=i, mesh=groups)
        live = deepcopy(model)
        adapter = ModelAdapter(live, tok, vocab_range=mesh.partition_head(live))
        result, = run.benchmark(adapter, None, prepared, [cell], placement=mesh, repeats=1, warmups=0)
        assert result["vocabulary_head"] == "sharded"
        assert result["drift"]["shape_matched"]
        return result["audit"]

    first, second = simulate(2, 1, check)
    assert first == second
