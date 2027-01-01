"""Small prepared comparisons, without downloading a checkpoint or CORE."""
from collections import Counter
from copy import deepcopy
import json

import pytest
import torch

from benchmarks import metrics, run, workload
from flash_core_eval import ModelAdapter, load_prepared
from test_data import TINY_TASKS, artifact, make_artifact, prepared, tiny_rows, tok
from test_evaluator import model


def test_cli(monkeypatch, model, tok, prepared, capsys):
    args = run._parse_args(["--questions", "506"])
    assert (args.model, args.device, args.repeats) == ("Nanbeige/Nanbeige4-3B-Base", "cuda", 4)
    assert args.evaluators == {"nanochat": None, "harness": 8, "lighteval": 8, "flash": 96}
    assert (args.project, args.attention) == ("head", "standard")
    for flag, value in (("--model", "org/model"), ("--checkpoint", "local")):
        with pytest.raises(SystemExit):
            run._parse_args(["--full", flag, value])
        with pytest.raises(SystemExit):
            run._parse_args(["--full", flag, value, "--project", "head"])
        for mode in ("native", "standard"):
            args = run._parse_args(["--full", flag, value, "--project", "head", "--attention", mode])
            assert (args.questions, args.project, args.attention) == ("all", "head", mode)
    for invalid in (["--questions", "0"], ["--questions", "1", "--full"], ["--full", "--artifact", "data"]):
        with pytest.raises(SystemExit):
            run._parse_args(invalid)
    monkeypatch.setattr(run, "_load", lambda args: (ModelAdapter(model, tok, attention="standard", project="head"), "tiny"))
    monkeypatch.setattr(run, "stock_artifact", lambda *args: ("unused", "full"))
    monkeypatch.setattr(run, "load_prepared", lambda *a, **k: prepared)
    for size, n in [(["--questions", "3"], 3), (["--full"], 4)]:
        run.main(size + ["--checkpoint", "local", "--project", "head", "--attention", "standard", "--engine", "flash", "--repeats", "1"])
        row = json.loads(capsys.readouterr().out)
        assert row["questions"] == n and row["population"] == 4
        assert row["fresh"]["seconds"] > 0 and row["reused"]["seconds"] > 0
        assert row["scoring"] == "auto" and row["residency"] == "device"


def test_workload(prepared):
    sample = workload.select(prepared, 3)
    assert set(sample.tasks) == set(prepared.tasks)
    assert set(sample.rows()) <= set(prepared.rows())
    with pytest.raises(ValueError, match="insufficient"):
        workload.select(prepared, 5)


@pytest.mark.parametrize("choices", [["Q0? ", "Q0? AB"], ["Q0? A", "Q0? " + "B" * 64]])
def test_intact_crops_and_whole_question_exclusions(tmp_path, model, tok, choices):
    rows = tiny_rows()
    rows[0].update(choices=choices, gold=0)
    rows[-1].update(prompt="P" * 80, full="P" * 80 + " ans")
    root = make_artifact(tmp_path / "data", "cap16", 16, rows, TINY_TASKS)
    data = load_prepared(root, "cap16", tokenizer=tok, max_context=64, cache_dir=tmp_path)
    source = data.content_digest()
    result, = run.benchmark(ModelAdapter(model, tok, attention="standard", project="head"), data, {"flash": 4}, repeats=1)
    assert data.content_digest() == result["source_workload"] == source != result["workload"]
    assert result["excluded_question_ids"] == ["mcq/0"]
    assert result["cropped_rows"] == [["lmq/0", 0]]
    assert set(result["decisions"]) == {"mcq/1", "schemaq/0", "lmq/0"}
    assert len(result["predictions"]["lmq/0"]) == len(" ans")
    with pytest.raises(ValueError, match="preparation context"):
        workload.scorable(data, 128)


def test_resume_sweep(tmp_path, prepared, model, tok, monkeypatch):
    adapter = ModelAdapter(model, tok, attention="standard", project="head")
    path = tmp_path / "results.jsonl"
    options = dict(checkpoint="tiny", evidence=path, warmups=0, repeats=1)
    original = run._prepare
    calls = []

    def prepare(*args):
        calls.append(args[3])
        if calls == [1, 2]:
            raise torch.cuda.OutOfMemoryError("injected")
        return original(*args)

    monkeypatch.setattr(run, "_prepare", prepare)
    results = run.benchmark(adapter, prepared, {"flash": [1, 2, 4]}, **options)
    assert [r["status"] for r in results] == ["complete", "oom", "complete"]
    resumed = run.benchmark(adapter, prepared, {"flash": [1, 2, 4]}, **options)
    assert calls == [1, 2, 4, 2] and all(r["status"] == "complete" for r in resumed)
    with pytest.raises(ValueError, match="checkpoint"):
        run.benchmark(adapter, prepared, {"flash": 1}, **(options | dict(checkpoint="other")))
    native = ModelAdapter(model, tok, project="head", attention="native")
    with pytest.raises(ValueError, match="measurement setup"):
        run.benchmark(native, prepared, {"flash": 1}, **options)
    prepared.token_ids[1] += 1
    with pytest.raises(ValueError, match="workload"):
        run.benchmark(adapter, prepared, {"flash": 1}, **options)


def test_drift_counts_wrong_to_wrong_and_lm_tokens():
    row = dict(aggregate=0.25, per_task={"t": {"c_t": .25}},
               decisions={"q": (1, False), "lm": (-1, False)}, predictions={"lm": [2, 3]})
    other = deepcopy(row)
    other["decisions"]["q"] = (2, False)
    other["predictions"]["lm"][0] = 4
    drift = metrics.compare(row, other)
    assert drift["aggregate"]["signed_drift"] == 0
    assert drift["winner_changes"] == {"q": [1, 2]}
    assert drift["greedy_changes"] == {"lm": [[0, 2, 4]]}


def test_four_evaluators(prepared, model, tok, monkeypatch, tmp_path):
    pytest.importorskip("nanochat.core_eval")
    harness = pytest.importorskip("lm_eval.models.huggingface")
    with torch.no_grad():  # LightEval changes grad mode on import.
        light = pytest.importorskip("lighteval.models.transformers.transformers_model")
    # Keep native probes within the CPU test budget.
    for provider in (harness, light):
        def bounded(*, starting_batch_size, detect=provider.find_executable_batch_size):
            return detect(starting_batch_size=4)

        monkeypatch.setattr(provider, "find_executable_batch_size", bounded)
    model.train()
    flags = [p.requires_grad for p in model.parameters()]
    config = {"flash": 4, "nanochat": None, "harness": [2, "auto:4"], "lighteval": [4, "auto"]}
    adapter = ModelAdapter(model, tok, attention="standard", project="head")
    options = dict(repeats=1, checkpoint="tiny", evidence=tmp_path / "results.jsonl")
    rows = run.benchmark(adapter, prepared, config, **options)
    assert len(rows) == 6 and rows[0]["engine"] == "nanochat"
    assert [n for n, _ in rows[0]["input_shapes"]] == list(Counter(prepared.question_ids).values())
    for row in rows[1:]:
        assert row["decisions"] == rows[0]["decisions"]
        assert row["drift"]["aggregate"]["signed_drift"] == 0
        assert row["reused"]["speedup_vs_nanochat"] > 0
        if isinstance(row["batch_size"], str):
            assert 0 < row["probe_seconds"] < row["seconds"]
            assert row["probe"]["history"] and row["seconds_without_probes"] > 0
        else:
            assert "probe" not in row
    extra, = run.benchmark(adapter, prepared, {"flash": 2}, **options)
    assert extra["reference_engine"] == "nanochat" and extra["drift"] == rows[1]["drift"]
    assert model.training and flags == [p.requires_grad for p in model.parameters()]
    assert torch.is_grad_enabled()
