"""Evaluator integration against independent stock and native forwards.

Real CPU models obey the laptop limits in AGENTS.md. ``stock_reference`` pins
nanochat @ 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd, including mean conditional
NLL, LM all-token greedy matching and task centering. Acceptance coverage is
specified in TODO.md E1/E2/I1/R2; prepared GPU commands live in benchmarks/README.md.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))

_gptlab_src = os.environ.get("CORE_EVAL_GPTLAB_SRC")
if _gptlab_src:
    sys.path.insert(0, _gptlab_src)

from flash_core_eval.attention import (  # noqa: E402
    UnsupportedBackendError,
    get_attention_backend,
    shared_prefix_attn,
)
from flash_core_eval import data as D  # noqa: E402
from flash_core_eval.data import load_prepared  # noqa: E402
from flash_core_eval.evaluator import (  # noqa: E402
    EvaluatorError,
    FlashCoreEval,
)
from flash_core_eval.layout import pack_shared_prefix, plan_packed  # noqa: E402
from flash_core_eval.model import ModelAdapter, ModelGeometry, UnsupportedModelError, normalize_window  # noqa: E402
import flash_core_eval.evaluator as evaluator_mod  # noqa: E402
from test_data import (  # noqa: E402
    TINY_TASKS,
    TinyTokenizer,
    artifact,
    make_artifact,
    make_rank_sidecar,
    prepared,
    tiny_rows,
    tok,
    tok_ids,
)


transformers = pytest.importorskip("transformers", reason="bench extra: transformers not installed")


# --------------------------------------------------------------------------- #
# fixtures                                                                    #
# --------------------------------------------------------------------------- #


def _plan(model, tokenizer, dataset, *, device, batch_size=4, scoring="exact", **options):
    evaluator = FlashCoreEval(model, tokenizer, batch_size=batch_size, device=device)
    return evaluator._prepare_eval(dataset, scoring=scoring, **options)._plan


def evaluate(model, tokenizer, dataset, *, return_details=False, strategy="ordinary", **options):
    """Run a fresh reference evaluation with explicit ordinary-row defaults."""
    plan = _plan(model, tokenizer, dataset, strategy=strategy, **options)
    return plan.evaluate(return_details=return_details)


def make_model(vocab=128, max_pos=64, seed=1234, **kw):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    base = dict(
        vocab_size=vocab, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=max_pos,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attention_bias=False, tie_word_embeddings=False,
    )
    base.update(kw)
    cfg = LlamaConfig(**base)
    return LlamaForCausalLM(cfg).to("cpu").eval()


@pytest.fixture(autouse=True)
def isolate_prepared_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FCE_CACHE_DIR", str(tmp_path / "prepared-cache"))


@pytest.fixture()
def model():
    return make_model()


def big_rows():
    """5 mc + 2 schema + 2 lm questions — mixed fixture (9 questions)."""
    rows = []
    for i in range(5):
        rows.append(dict(task="mcq", question_id=f"mcq/{i}", source_index=i, type="mc",
                         prompt=f"Q{i}? ", choices=[f"Q{i}? A", f"Q{i}? B", f"Q{i}? C"],
                         gold=i % 3, full="", demo_ids=[], delimiter=" "))
    for i in range(2):
        rows.append(dict(task="schemaq", question_id=f"schemaq/{i}", source_index=i, type="schema",
                         prompt="", choices=[f"ctx{i} one cont", f"ctx{i} two cont"],
                         gold=i % 2, full="", demo_ids=[], delimiter=" "))
    for i in range(2):
        rows.append(dict(task="lmq", question_id=f"lmq/{i}", source_index=i, type="lm",
                         prompt=f"ctx{i}", choices=[], gold=-1, full=f"ctx{i} ans",
                         demo_ids=[], delimiter=" "))
    return rows


BIG_TASKS = [
    dict(task="mcq", type="mc", dataset_uri="mcq.jsonl", N_t=5, n_selected=5, random_baseline=1 / 3),
    dict(task="schemaq", type="schema", dataset_uri="schemaq.jsonl", N_t=2, n_selected=2, random_baseline=0.5),
    dict(task="lmq", type="lm", dataset_uri="lmq.jsonl", N_t=2, n_selected=2, random_baseline=0.0),
]


@pytest.fixture()
def big_prepared(tmp_path, tok):
    art = make_artifact(tmp_path / "big", "cap16", 16, big_rows(), BIG_TASKS)
    return load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache2")


# --------------------------------------------------------------------------- #
# independent stock reference (pinned nanochat @ 92d63d4, one question/batch) #
# --------------------------------------------------------------------------- #


def stock_reference(model, tok, ds):
    """Pinned-stock scoring: nanochat core_eval.py evaluate_example per question
    (stack_sequences with BOS pad, full model forward, CE losses, argmin mean
    loss with first-tie / LM all-argmax-match) + base_eval.py evaluate_core
    aggregation (a_t, c_t = (a_t - b_t)/(1 - b_t), CORE = mean_t(c_t))."""
    bos = int(tok.get_bos_token_id())
    by_q: dict[str, list] = {}
    for i in range(ds.n_rows):
        r = ds.row(i)
        by_q.setdefault(r.question_id, []).append(r)
    table = {str(t["task"]): t for t in ds.task_table}
    outcomes = {}
    per_token = {}
    for qid, rws in by_q.items():
        toks = [list(r.token_ids) for r in rws]
        W = max(len(t) for t in toks)
        input_ids = torch.full((len(toks), W), bos, dtype=torch.long)
        for i, t in enumerate(toks):
            input_ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids=input_ids).logits  # stock forward_model: full forward
        target = torch.roll(input_ids, shifts=-1, dims=1)
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none"
        ).view(len(toks), W)
        losses[:, -1] = float("nan")
        preds = logits.argmax(dim=-1)
        kind = rws[0].kind
        gold = rws[0].gold
        task = rws[0].task
        opt_nlls = []
        if kind == "lm":
            s, e = rws[0].score_start, rws[0].score_end
            ok = bool(torch.all(preds[0, s - 1 : e - 1] == input_ids[0, s:e]).item())
            opt_nlls = [float(losses[0, t - 1].item()) for t in range(s, e)]
            per_token[qid] = opt_nlls
            outcomes[qid] = (task, kind, gold, ok, -1, [sum(opt_nlls) / len(opt_nlls)] if opt_nlls else [])
        else:
            mean_losses = []
            flat = []
            for i, r in enumerate(rws):
                s, e = r.score_start, r.score_end
                ml = float(losses[i, s - 1 : e - 1].mean().item())
                mean_losses.append(ml)
                opt_nlls.append([float(losses[i, t - 1].item()) for t in range(s, e)])
                flat.extend(opt_nlls[-1])
            per_token[qid] = flat
            pred = mean_losses.index(min(mean_losses))  # first option wins an exact tie
            outcomes[qid] = (task, kind, gold, pred == gold, pred, mean_losses)
    per_task = {}
    for qid, (task, kind, gold, ok, winner, means) in outcomes.items():
        per_task.setdefault(task, []).append(ok)
    core = 0.0
    agg = {}
    for task, oks in per_task.items():
        a = sum(float(o) for o in oks) / len(oks)
        b = float(table[task]["random_baseline"])  # fraction in the manifest
        c = (a - b) / (1.0 - b)
        agg[task] = (a, b, c, len(oks))
        core += c
    core /= len(agg)
    return outcomes, agg, core, per_token


# --------------------------------------------------------------------------- #
# 1. stock parity (pinned nanochat math) on identical tiny real model        #
# --------------------------------------------------------------------------- #


def test_gptlab_explicit_native_tokenizer_preserves_wrapped_bos(tmp_path, monkeypatch):
    Tokenizer = pytest.importorskip("gpt_lab.tokenizer.tokenizer").Tokenizer
    from types import SimpleNamespace
    from test_model import make_gptlab_model

    config = SimpleNamespace(name="local-byte", pat_str=r"(?s).", vocab_size=257,
                             special_tokens=SimpleNamespace(bos="<BOS>"))
    tokenizer = Tokenizer({bytes([i]): i for i in range(256)}, ["<BOS>"], config)
    model, _ = make_gptlab_model(vocab_size=257)
    with torch.no_grad():
        model.lm_head.weight.normal_(0, 0.06)
        for block in model.blocks:
            block.attention.o_proj.weight.normal_(0, 0.10)
    import benchmarks.gptlab as gptlab_glue
    adapter = gptlab_glue.gptlab_adapter(model, tokenizer)
    rows = tiny_rows()
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, TINY_TASKS)
    equivalent = Tokenizer({bytes([i]): i for i in range(256)}, ["<BOS>"], config)
    import copy
    results = []
    fingerprints = []
    for i, supplied in enumerate((None, tokenizer, copy.copy(tokenizer), equivalent, adapter.tokenizer)):
        monkeypatch.setenv("FCE_CACHE_DIR", str(tmp_path / f"cache-{i}"))
        actual = adapter.tokenizer if supplied is None else supplied
        ds = load_prepared(art, "cap16", tokenizer=actual, max_context=32)
        with monkeypatch.context() as guard:
            guard.setattr(D, "iter_rendered_rows", lambda *_: pytest.fail("warm cache miss"))
            ready = load_prepared(art, "cap16", tokenizer=actual, max_context=32)
            result = evaluate(adapter, supplied, (art, "cap16"), return_details=True, device="cpu")
        assert ds.source == ready.source and ds.rows() == ready.rows()
        fingerprints.append(Path(ds.source).stem)
        for row in ds.rows():
            assert row.token_ids[0] == 256 and row.token_ids.count(256) == 1
        for prepared in (ds, ready):
            from_prepared = evaluate(adapter, supplied, prepared, return_details=True, device="cpu")
            assert from_prepared == result
        results.append(result)
    assert fingerprints[1] == fingerprints[2] == fingerprints[3]
    assert all(result == results[0] for result in results)


@pytest.mark.parametrize("eos,pad", [(None, None), ("<eos>", "<pad>"), ("<eos>", "<eos>")])
def test_real_hf_special_content_padding_and_crop(tmp_path, monkeypatch, eos, pad):
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {"<bos>": 0, "<eos>": 1, "<pad>": 2, "ctx": 3, "ans": 4, "[UNK]": 5}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend,
        bos_token="<bos>", eos_token=eos, pad_token=pad, unk_token="[UNK]")
    rows = [dict(task="lm", question_id=f"lm/{i}", source_index=i, type="lm",
        prompt=prompt, full=prompt + "<eos> <pad>", choices=[], gold=-1,
        demo_ids=[], delimiter=" ") for i, prompt in enumerate(("ctx ctx ctx ctx ", "ctx "))]
    art = make_artifact(tmp_path / "art", "full", None, rows,
                        [dict(task="lm", type="lm", dataset_uri="lm.jsonl", random_baseline=0.0, N_t=2, n_selected=2)])
    ds = load_prepared(art, "full", tokenizer=tokenizer, max_context=6, cache_dir=tmp_path / "cache")
    model = make_model(vocab=6, max_pos=8)
    native_greedy = {}
    for row in ds.rows():
        ids = torch.tensor([row.token_ids])
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0]
        start, end = row.score_start, row.score_end
        assert list(row.token_ids[start:end]) == [1, 2]
        native_greedy[row.question_id] = logits[start-1:end-1].argmax(-1).tolist()
    batches = []
    original = evaluator_mod.plan_ordinary
    def capture(*args, **kwargs):
        planned = original(*args, **kwargs)
        batches.extend(planned)
        return planned
    monkeypatch.setattr(evaluator_mod, "plan_ordinary", capture)
    results = []
    for strategy in ("ordinary", "packed"):
        result = evaluate(model, tokenizer, (art, "full"), return_details=True, device="cpu", strategy=strategy,
                          max_seq_len=6)
        assert result.predictions == native_greedy
        assert result.decisions == {q: (-1, tokens == [1, 2]) for q, tokens in native_greedy.items()}
        assert [row["question_id"] for row in result.cropped] == ["lm/0"]
        results.append(result)
    assert results[0].subset_score == results[1].subset_score
    padding = [batch.input_ids[~batch.attention_mask.bool()] for batch in batches]
    padding = torch.cat(padding)
    assert padding.numel() > 0 and torch.all(padding == D.get_pad_token_id(tokenizer))
    if eos is None:
        import copy
        changed = copy.deepcopy(tokenizer)
        changed.bos_token = "<eos>"
        cache = tmp_path / "preloaded"
        cold = load_prepared(art, "full", tokenizer=tokenizer, max_context=6, cache_dir=cache)
        with monkeypatch.context() as guard:
            guard.setattr(D, "iter_rendered_rows", lambda *_: pytest.fail("warm cache miss"))
            warm = load_prepared(art, "full", tokenizer=tokenizer, max_context=6, cache_dir=cache)
        for prepared in (cold, warm):
            handle = model.model.register_forward_pre_hook(lambda *_: pytest.fail("conflict reached forward"))
            try:
                for strict in (True, False):
                    with pytest.raises(EvaluatorError, match="BOS"):
                        evaluate(model, changed, prepared, device="cpu", max_seq_len=6, strict=strict)
                    with pytest.raises(EvaluatorError, match="prepar.*context"):
                        evaluate(model, tokenizer, prepared, device="cpu", max_seq_len=8, strict=strict)
            finally:
                handle.remove()
            # The requested context widens, but the model's effective context does not.
            small_model = make_model(vocab=6, max_pos=6)
            assert evaluate(small_model, tokenizer, prepared, return_details=True, device="cpu", max_seq_len=8).counts.questions_evaluated == 2
        uncropped = load_prepared(art, "full", tokenizer=tokenizer, max_context=7,
                                  cache_dir=tmp_path / "uncropped")
        assert not uncropped.cropped.any()
        for context in (6, 8):
            result = evaluate(model, tokenizer, uncropped, return_details=True, device="cpu", max_seq_len=context)
            source = evaluate(model, tokenizer, (art, "full"), return_details=True, device="cpu", max_seq_len=context)
            assert result.subset_score == source.subset_score and result.counts.questions_evaluated == 2
        direct = D.read_prepared(next(cache.glob("*.corebin")), task_types={"lm": "lm"})
        direct.config, direct.task_table = prepared.config, prepared.task_table
        assert evaluate(model, changed, direct, return_details=True, device="cpu", max_seq_len=8).counts.questions_evaluated == 2


@pytest.mark.parametrize("strategy,max_rows,n_choices,eligible", [
    ("packed", 4, 2, True), ("ordinary", 4, 2, False),
    ("packed", 1, 2, False), ("packed", 4, 1, False),
])
def test_rank_only_for_complete_shared_single_token_choices(tmp_path, model, tok, strategy, max_rows, n_choices, eligible):
    rows = tiny_rows()
    rows[0]["choices"] = rows[0]["choices"][:n_choices]
    rows[0]["gold"] = min(rows[0]["gold"], n_choices - 1)
    rows[2]["choices"] = ["ax", "bx"]  # single token, distinct predictor states
    rows.insert(1, rows.pop())  # keep LM beside the rank-eligible question
    tasks = [dict(t) for t in TINY_TASKS]
    tasks[0]["random_baseline"] = 0.5
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    if n_choices == 1:
        # A supplied one-choice prepared row can still declare a scored token.
        length = ds.row(0).length
        ds.score_start[0], ds.score_end[0] = length - 1, length
    reference, _, core, _ = stock_reference(model, tok, ds)
    exact = evaluate(model, tok, ds, return_details=True, device="cpu", strategy=strategy,
                     max_rows=max_rows, attention_backend="torch")
    plan = _plan(model, tok, ds, device="cpu", strategy=strategy, max_rows=max_rows,
                 attention_backend="torch", scoring="rank")
    rank = plan.evaluate(return_details=True)
    assert rank.subset_score == exact.subset_score == core
    assert rank.decisions == exact.decisions == {q: (r[4], r[3]) for q, r in reference.items()}
    assert rank.predictions == exact.predictions
    assert any(step.mode == "rank" for f in plan.forwards for step in f.plan.passes) == eligible


def test_native_prompt_only_preserves_virtual_options(tmp_path, model, tok):
    rows = tiny_rows()
    rows[0]["choices"] = rows[0]["choices"][:2]
    rows[0]["gold"] = 1
    rows[2]["choices"] = ["ax", "bx"]  # different prefixes must stay ordinary
    tasks = [dict(t) for t in TINY_TASKS]
    tasks[0]["random_baseline"] = 0.5
    artifact = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    # Force exact scores to tie and deliberately permute the eligible option IDs.
    with torch.no_grad():
        model.lm_head.weight.zero_()
    ds.options[:2] = [1, 0]
    common = dict(device="cpu", attention_backend="native", max_rows=1, max_seq_len=64)
    ordinary = evaluate(model, tok, ds, return_details=True, **common)
    exact = evaluate(model, tok, ds, return_details=True, strategy="combined", **common)
    rank = evaluate(model, tok, ds, return_details=True, strategy="combined", scoring="rank", **common)
    for result in (exact, rank):
        assert result.decisions == ordinary.decisions
        assert result.decisions["mcq/0"][0] == 0
        assert result.per_task == ordinary.per_task

    options = dict(common, strategy="combined", scoring="rank")
    lm = make_artifact(tmp_path / "lm", "cap16", 16, rows[-1:], tasks[-1:])
    ds_lm = load_prepared(lm, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    with torch.no_grad():
        model.lm_head.weight[0, 0] = torch.nan
    with pytest.raises(EvaluatorError, match="nonfinite scored values"):
        evaluate(model, tok, ds_lm, **options)


def test_mixed_batch_reuses_exact_projection_for_greedy(prepared, model, tok, monkeypatch):
    from flash_core_eval.scoring import NativeHead

    lm_row = next(r for r in prepared.rows() if r.kind == "lm")
    with torch.no_grad():
        logits = model(torch.tensor([lm_row.token_ids])).logits
    expected = logits.argmax(-1)[0, lm_row.score_start - 1:lm_row.score_end - 1].tolist()
    calls = []
    project = NativeHead.project

    def recording_project(self, hidden, rows=None):
        calls.append(hidden.shape[0])
        return project(self, hidden, rows)

    monkeypatch.setattr(NativeHead, "project", recording_project)
    result = evaluate(model, tok, prepared, return_details=True, device="cpu", strategy="ordinary", max_rows=4)
    events = sum(r.score_end - r.score_start for r in prepared.rows())
    assert sum(calls) == events
    assert result.predictions[lm_row.question_id] == expected
    assert result.decisions[lm_row.question_id][1] == (expected == list(lm_row.token_ids[lm_row.score_start:lm_row.score_end]))


@pytest.mark.parametrize("strategy", ["ordinary", "packed"])
def test_gptlab_bf16_native_tie_uses_activation_precision(tmp_path, tok, monkeypatch, strategy):
    from test_model import make_gptlab_model

    model, _ = make_gptlab_model(n_kv_heads=1, softcap=12.0)
    model._enforce_precision(torch.bfloat16)
    prompt = "Q0? "
    targets = [tok._id("-"), tok._id("X")]
    ids = torch.tensor([tok_ids(prompt)])
    hidden = []
    hook = model.lm_head.register_forward_pre_hook(lambda module, args: hidden.append(args[0].detach()))
    with torch.no_grad():
        model(ids)
    hook.remove()
    state = hidden[0][0, -1]
    coord = int(state.abs().argmax())
    sign = float(state[coord].sign())
    with torch.no_grad():
        model.lm_head.weight[targets, :] = 0
        model.lm_head.weight[targets[0], coord] = sign
        model.lm_head.weight[targets[1], coord] = 1.003 * sign
        native_logits = model(ids).logits[0, -1]
    assert next(model.parameters()).dtype == model.lm_head.weight.dtype == torch.float32
    assert state.dtype == torch.bfloat16
    assert native_logits[targets[0]] == native_logits[targets[1]]
    rows = [dict(task="mcq", question_id="mcq/0", source_index=0, type="mc", prompt=prompt,
                 choices=[prompt + "-", prompt + "X"], gold=0, full="", demo_ids=[], delimiter=" ")]
    tasks = [dict(task="mcq", type="mc", dataset_uri="mcq.jsonl", N_t=1,
                  n_selected=1, random_baseline=0.5)]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    dtypes = []
    native_backend = evaluator_mod.get_attention_backend

    def recording_backend(*args, **kwargs):
        dtypes.append(kwargs["dtype"])
        return native_backend(*args, **kwargs)

    monkeypatch.setattr(evaluator_mod, "get_attention_backend", recording_backend)
    import benchmarks.gptlab as gptlab_glue
    result = evaluate(gptlab_glue.gptlab_adapter(model, tok), None, ds, return_details=True, device="cpu",
                      strategy=strategy, attention_backend="torch")
    assert list(result.decisions.values()) == [(0, True)]
    assert dtypes == [torch.bfloat16, torch.bfloat16]  # constructor and explicit Torch preparation


@pytest.mark.parametrize("strategy", ["ordinary", "packed"])
def test_source_preparation_respects_model_capacity(tmp_path, tok, strategy):
    model = make_model(max_pos=3)
    rows = [
        dict(task="lmq", question_id=f"lmq/{i}", source_index=i, type="lm",
             prompt=p, choices=[], gold=-1, full=p + a, demo_ids=[], delimiter=" ")
        for i, (p, a) in enumerate((("ctx", "abcd"), ("a", "b")))
    ]
    tasks = [dict(task="lmq", type="lm", dataset_uri="lm.jsonl", N_t=2,
                  n_selected=2, random_baseline=0.0)]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    narrow = load_prepared(art, "cap16", tokenizer=tok, max_context=3,
                           cache_dir=tmp_path / "narrow")
    wide = load_prepared(art, "cap16", tokenizer=tok, max_context=64,
                         cache_dir=tmp_path / "wide")
    results = [evaluate(model, tok, source, return_details=True, device="cpu", strategy=strategy,
                        max_seq_len=64)
               for source in ((art, "cap16"), narrow, wide)]
    row = narrow.row(1)
    ids = torch.tensor([row.token_ids])
    with torch.no_grad():
        predictions = model(ids).logits.argmax(-1)
    correct = bool((predictions[0, row.score_start - 1:row.score_end - 1]
                    == ids[0, row.score_start:row.score_end]).all())
    for result in results:
        assert result.counts.questions_evaluated == result.counts.questions_skipped == 1
        assert [s["question_id"] for s in result.skipped] == ["lmq/0"]
        assert result.decisions == {row.question_id: (-1, correct)}
        assert result.subset_score == float(correct)


@pytest.mark.parametrize("strategy", ["ordinary", "packed"])
def test_real_hf_tokenizer_source_evaluation(tmp_path, strategy):
    import tokenizers

    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "[BOS]": 1, "A": 2, "B": 3}, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="[BOS]", unk_token="[UNK]")
    rows = [dict(task="lmq", question_id="lmq/0", source_index=0, type="lm",
                 prompt="A", choices=[], gold=-1, full="A B", demo_ids=[], delimiter=" ")]
    tasks = [dict(task="lmq", type="lm", dataset_uri="lm.jsonl", N_t=1,
                  n_selected=1, random_baseline=0.0)]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    model = make_model(vocab=4)
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 3]])).logits
    result = evaluate(model, tok, (art, "cap16"), return_details=True, device="cpu", strategy=strategy)
    assert result.predictions == {"lmq/0": [int(logits[0, 1].argmax())]}
    assert result.decisions["lmq/0"] == (-1, bool(logits[0, 1].argmax() == 3))


@pytest.mark.parametrize("strategy", ["ordinary", "packed"])
def test_multitoken_lm_requires_every_token(tmp_path, model, tok, strategy):
    prompt = "ctx"
    ids = torch.tensor([tok_ids(prompt)])
    with torch.no_grad():
        first = int(model(ids).logits[0, -1].argmax())
        ids = torch.cat([ids, torch.tensor([[first]])], dim=1)
        second = int(model(ids).logits[0, -1].argmax())
    assert 4 <= first < 128 and 4 <= second < 128
    correct = chr(first - 4) + chr(second - 4)
    wrong = chr(first - 4) + ("A" if second != tok._id("A") else "B")
    rows = [
        dict(task="lmq", question_id=f"lmq/{i}", source_index=i, type="lm",
             prompt=prompt, choices=[], gold=-1, full=prompt + answer,
             demo_ids=[], delimiter=" ")
        for i, answer in enumerate((wrong, correct))
    ]
    tasks = [dict(task="lmq", type="lm", dataset_uri="lm.jsonl", N_t=2,
                  n_selected=2, random_baseline=0.0)]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    outcomes, _, core, _ = stock_reference(model, tok, ds)
    assert not outcomes["lmq/0"][3] and outcomes["lmq/1"][3]
    result = evaluate(model, tok, ds, return_details=True, device="cpu", strategy=strategy,
                      attention_backend="torch")
    assert result.decisions == {q: (-1, outcome[3]) for q, outcome in outcomes.items()}
    assert result.subset_score == core == 0.5


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("strategy", ["ordinary", "packed"])
def test_nonfinite_scores_rejected(prepared, model, tok, strategy, value):
    with torch.no_grad():
        model.lm_head.weight[0].fill_(value)
    for return_details in (False, True):
        with pytest.raises(EvaluatorError, match="nonfinite"):
            evaluate(model, tok, prepared, device="cpu", strategy=strategy, return_details=return_details)


@pytest.mark.parametrize("scoring", ["exact", "rank"])
def test_scoring_rejects_target_in_padded_vocab(prepared, model, tok, scoring):
    from flash_core_eval.scoring import ScoringError

    model.config.vocab_size = 127  # embedding/head storage still has 128 rows
    prepared.token_ids[int(prepared.row_offsets[1]) - 1] = 127
    with pytest.raises(ScoringError, match="target.*trimmed valid vocab"):
        evaluate(model, tok, prepared, device="cpu", strategy="packed", scoring=scoring)


@pytest.mark.parametrize("strategy,backend", [
    ("ordinary", "native"), ("ordinary", "torch"), ("combined", "native"),
    ("packed", "torch"), ("packed-multi", "torch"),
])
@pytest.mark.parametrize("scoring", ["exact", "rank", "auto"])
def test_stock_parity_and_counts(prepared, model, tok, strategy, backend, scoring):
    from dataclasses import replace

    opts = dict(device="cpu", strategy=strategy, attention_backend=backend, scoring=scoring)
    outcomes, agg, core, _ = stock_reference(model, tok, prepared)
    plan = _plan(model, tok, prepared, **opts)
    result = plan.evaluate(return_details=True)
    assert result.decisions == {q: (r[4], r[3]) for q, r in outcomes.items()}
    assert result.counts.questions_correct == sum(r[3] for r in outcomes.values())
    assert result.core is None and result.subset_score == pytest.approx(core)
    for task, row in result.per_task.items():
        assert (row.a_t, row.b_t, row.c_t, row.n_evaluated) == pytest.approx(agg[task])
    counts = replace(result, decisions=None, predictions=None, skipped=None, cropped=None)
    assert plan.evaluate(return_details=False) == counts


def test_packed_missing_attention_fails_at_preparation(prepared, model, tok, monkeypatch):
    backend = get_attention_backend("torch", device="cpu")
    monkeypatch.setattr(backend, "op_for_batch", lambda **kwargs: None)
    monkeypatch.setattr(evaluator_mod, "get_attention_backend", lambda *args, **kwargs: backend)
    with pytest.raises(EvaluatorError, match="did not bind an attention operation"):
        FlashCoreEval(model, tok, batch_size=4).prepare_eval(prepared, strategy="packed")


def test_return_details_materializes_only_reduced_counts(prepared, model, tok, monkeypatch):
    plan = _plan(model, tok, prepared, device="cpu")
    transfers = []
    tolist = torch.Tensor.tolist

    def record(tensor):
        transfers.append(tensor.numel())
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, "tolist", record)
    result = plan.evaluate(return_details=False)
    assert transfers == [1 + len(result.per_task)]


def test_single_vs_cross_question_batching_identical(prepared, model, tok):
    reference = evaluate(model, tok, prepared, return_details=True, device="cpu", max_rows=1)
    for rows in (3, 4):
        assert evaluate(model, tok, prepared, return_details=True, device="cpu", max_rows=rows) == reference


def test_strict_rejects_missing_question_group(tmp_path, model, tok):
    rows = [r for r in big_rows() if r["question_id"] != "mcq/0"]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, BIG_TASKS)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    with pytest.raises(EvaluatorError, match="question.*count"):
        evaluate(model, tok, ds, device="cpu")


# --------------------------------------------------------------------------- #
# 4. bound enforcement, crops/skips reporting and coverage                  #
# --------------------------------------------------------------------------- #


def test_ordinary_long_context_planning():
    """Check both CPU plans without running a long-context forward."""
    from flash_core_eval.layout import Row

    rows = [Row("q", 0, "lm", range(1500), 1498, 1500)]
    limits = dict(strategy="ordinary", max_rows=1, max_context=4096, max_width=4096,
                  pad_token_id=0, scoring="exact")
    (direct,), _ = evaluator_mod._plan_batches(rows, **limits)
    (planned,), _ = evaluator_mod._prepare_batches(rows, batch_size=1, **limits)
    for batch in (direct, planned):
        assert not batch.row_meta[0].cropped
        assert batch.positions[0].tolist() == list(range(1500))
        assert batch.score_spans.tolist() == [[1498, 1500]]
        keys, targets, _ = evaluator_mod._score_mapping(batch)
        assert keys.tolist() == [1497, 1498]
        assert targets.tolist() == [1498, 1499]


def test_limits_rejected_never_silent(prepared, model, tok):
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", max_rows=0)
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", max_seq_len=259)
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", strategy="flash")
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", scoring="invalid")
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", attention_backend="flash")
    # packed needs a C5 segments-aware op: native attention over a contiguous
    # packed buffer would leak across sibling branches -> rejected clearly
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", strategy="packed", attention_backend="native")


def test_fa4_backend_names_route_through_the_attention_dispatch(prepared, model, tok):
    """I1 follow-up: the B1 runner arms packed-fa4-mask / packed-fa4-sparse use
    attention_backend="fa4-mask" / "fa4-sparse".  The evaluator allow-list and
    the dispatch (get_attention_backend) both ACCEPT the names now and are
    strict on this CPU host: UnsupportedBackendError with the ORIGINAL device
    error chained — exactly like the metal arm off-MPS (no silent fallback,
    never faked)."""
    for name in ("fa4-varlen-mask", "fa4-varlen-sparse"):
        with pytest.raises(EvaluatorError, match="packed-multi"):
            evaluate(model, tok, prepared, device="cpu", strategy="ordinary", attention_backend=name)
        with pytest.raises(UnsupportedBackendError, match="CUDA SM90"):
            _plan(model, tok, prepared, device="cpu", attention_backend=name, strict=False)
    for name in ("fa4-mask", "fa4-sparse"):
        with pytest.raises(UnsupportedBackendError, match="CUDA SM90") as ei:
            get_attention_backend(name, device=torch.device("cpu"),
                                  dtype=next(model.parameters()).dtype)
        assert ei.value.__cause__ is not None and isinstance(ei.value.__cause__, RuntimeError)
    # metal arm on the same CPU host, for comparison: also strict UnsupportedBackendError
    with pytest.raises(UnsupportedBackendError, match="MPS"):
        get_attention_backend("metal", device=torch.device("cpu"))
    # FlashCoreEval accepts the FA4 names and fails on unsupported hardware at dispatch.
    with pytest.raises(UnsupportedBackendError, match="CUDA SM90"):
        evaluate(model, tok, prepared, device="cpu", attention_backend="fa4-mask")
    with pytest.raises(UnsupportedBackendError, match="CUDA SM90"):
        evaluate(model, tok, prepared, device="cpu", strategy="packed", attention_backend="fa4-sparse")
    with pytest.raises(UnsupportedBackendError, match="MPS"):
        evaluate(model, tok, prepared, device="cpu", attention_backend="metal")


def test_max_rows_bound_and_forward_counts(prepared, model, tok):
    shapes = []
    handle = model.model.register_forward_pre_hook(
        lambda _, args, kwargs: shapes.append(kwargs["input_ids"].shape), with_kwargs=True)
    try:
        evaluate(model, tok, prepared, device="cpu", max_rows=2)
    finally:
        handle.remove()
    assert len(shapes) == 4 and sum(b for b, _ in shapes) == prepared.n_rows
    assert all(b <= 2 and width <= 258 for b, width in shapes)


def test_crop_recorded_and_unscorable_skipped(tmp_path, tok):
    rows = [
        # long lm row: prompt 20 chars, full 30 chars -> 31 tokens, span [21, 31)
        dict(task="lmq", question_id="lmq/0", source_index=0, type="lm",
             prompt="p" * 20, choices=[], gold=-1, full="p" * 20 + "a" * 10,
             demo_ids=[], delimiter=" "),
        # mc with long options sharing only BOS: span start 1; a prep crop to 8 empties it
        dict(task="mcq", question_id="mcq/0", source_index=0, type="mc",
             prompt="", choices=["A" * 10, "B" * 10], gold=0, full="",
             demo_ids=[], delimiter=" "),
        # identical choices -> empty span at preparation time
        dict(task="mcq", question_id="mcq/1", source_index=1, type="mc",
             prompt="same", choices=["same x", "same x"], gold=0, full="",
             demo_ids=[], delimiter=" "),
    ]
    tasks = [
        dict(task="lmq", type="lm", dataset_uri="lm.jsonl", N_t=1, n_selected=1, random_baseline=0.0),
        dict(task="mcq", type="mc", dataset_uri="mc.jsonl", N_t=2, n_selected=2, random_baseline=0.5),
    ]
    art = make_artifact(tmp_path / "art", "cap16", 16, rows, tasks)
    model = make_model()

    # preparation-level crop at max_context=8 (stock _crop_span): the first scored
    # token's predictor does not survive -> span stored EMPTY, cropped=1
    ds8 = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "c8", max_context=8)
    r8 = {r.question_id: r for r in ds8.rows()}
    assert r8["lmq/0"].cropped and r8["lmq/0"].score_start == r8["lmq/0"].score_end  # unscorable
    assert r8["mcq/0"].cropped and r8["mcq/0"].score_start == r8["mcq/0"].score_end
    assert not r8["mcq/1"].cropped and r8["mcq/1"].score_start == r8["mcq/1"].score_end
    res = evaluate(model, tok, ds8, return_details=True, device="cpu", max_seq_len=8, attention_backend="torch")
    # all three questions are explicitly skipped (never silently scored)
    assert {s["question_id"] for s in res.skipped} == {"lmq/0", "mcq/0", "mcq/1"}
    assert res.counts.questions_skipped == 3 and res.counts.questions_evaluated == 0
    assert math.isnan(res.subset_score)
    # crops are reported explicitly (prep-level crop flag carried through)
    assert {c["question_id"] for c in res.cropped} == {"lmq/0", "mcq/0"}
    assert res.counts.cropped_rows == 3  # lmq/0 row + both mcq/0 option rows

    # layout-level crop (model/eval context below the prepared 258): surviving-tail
    # span, hand-computed. 31-token row cropped to 16: shift 15 -> span [21-15, 31-15) = [6, 16)
    ds_full = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cF")
    res16 = evaluate(model, tok, ds_full, return_details=True, device="cpu", max_seq_len=16, attention_backend="torch")
    assert len(res16.predictions["lmq/0"]) == 10
    for ds, context, full in [(ds8, 8, res), (ds_full, 16, res16)]:
        counts = evaluate(model, tok, ds, device="cpu", max_seq_len=context, return_details=False)
        assert counts.counts == full.counts
        assert counts.decisions is counts.predictions is counts.skipped is counts.cropped is None
    assert any(c["question_id"] == "lmq/0" and c["original_length"] == 31 for c in res16.cropped)
    # mcq/1 (identical choices) is unscorable even without any crop
    assert {s["question_id"] for s in res16.skipped} == {"mcq/1"}
    assert res16.counts.questions_evaluated == 2
    assert res16.per_task["lmq"].n_evaluated == 1 and res16.per_task["mcq"].n_evaluated == 1

    # no crop at all: full spans preserved
    res_full = evaluate(model, tok, ds_full, return_details=True, device="cpu", max_seq_len=258, attention_backend="torch")
    assert len(res_full.predictions["lmq/0"]) == 10
    assert res_full.cropped == []


def test_state_restored_normal_and_exceptional(prepared, model, tok, monkeypatch):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    model.train()  # trainer mode
    model.model.layers[0].eval()
    states = [m.training for m in model.modules()]
    p0 = next(model.parameters()).detach().clone()
    res = evaluate(model, tok, prepared, return_details=True, device="cpu", attention_backend="torch")
    assert model.training is True  # restored after normal exit
    assert [m.training for m in model.modules()] == states
    assert not dict(ALL_ATTENTION_FUNCTIONS._local_mapping)  # attention override restored
    assert torch.equal(p0, next(model.parameters()).detach())  # no training-side effects
    assert res.counts.questions_evaluated > 0

    with pytest.raises(EvaluatorError):
        evaluate(model, tok, prepared, device="cpu", attention_backend="torch", scoring="invalid")
    assert model.training is True  # restored after exceptional exit
    assert not dict(ALL_ATTENTION_FUNCTIONS._local_mapping)

    # callable from a trainer with a ready adapter as `model`
    adapter = ModelAdapter(model, tok)
    res2 = evaluate(adapter, None, prepared, return_details=True, device="cpu", attention_backend="native")
    assert res2.counts.questions_evaluated == 4
    assert [m.training for m in model.modules()] == states

    def boom(*args, **kwargs):
        raise RuntimeError("batch failure")

    monkeypatch.setattr(adapter.backend, "trunk", boom)
    with pytest.raises(RuntimeError, match="batch failure"):
        evaluate(adapter, None, prepared, device="cpu")
    assert [m.training for m in model.modules()] == states


def test_device_mismatch_rejected_without_moving_model(prepared, model, tok, monkeypatch):
    def unexpected_move(*args, **kwargs):
        pytest.fail("evaluation moved the caller's model")

    monkeypatch.setattr(model, "to", unexpected_move)
    with pytest.raises(EvaluatorError, match="device"):
        evaluate(model, tok, prepared, device="meta")
    assert next(model.parameters()).device == torch.device("cpu")
    assert evaluate(model, tok, prepared, return_details=True, device="cpu:0").counts.questions_evaluated == 4


def test_cuda_shorthand_matches_existing_device_without_move(prepared, model, tok, monkeypatch):
    adapter = ModelAdapter(model, tok)
    monkeypatch.setattr(ModelAdapter, "device", property(lambda self: torch.device("cuda:1")))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))

    def unexpected_move(*args, **kwargs):
        pytest.fail("evaluation moved the caller's model")

    def reached_loader(*args, **kwargs):
        raise RuntimeError("device check accepted")

    monkeypatch.setattr(model, "to", unexpected_move)
    monkeypatch.setattr(evaluator_mod, "_load_dataset", reached_loader)
    with pytest.raises(RuntimeError, match="device check accepted"):
        evaluate(adapter, None, prepared, device="cuda")


# --------------------------------------------------------------------------- #
# 7. cap / config validation and source loading through the D2/D3 loader      #
# --------------------------------------------------------------------------- #


def test_cap_config_and_source_loading(artifact, tok, tmp_path):
    model = make_model()
    # (source, config) pair + matching cap
    r = evaluate(model, tok, (artifact, "cap16"), return_details=True, device="cpu", max_per_task=16, attention_backend="native")
    assert r.config == "cap16" and r.counts.questions_evaluated == 4
    # warm hit through the same loader: no parsing/tokenization
    r2 = evaluate(model, tok, (artifact, "cap16"), return_details=True, device="cpu", max_per_task=16, attention_backend="native")
    assert r2.subset_score == r.subset_score
    # bare source + cap auto-selects the stock config
    r3 = evaluate(model, tok, artifact, return_details=True, device="cpu", max_per_task=16, attention_backend="native")
    assert r3.config == "cap16" and r3.subset_score == r.subset_score
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "c3")
    with pytest.raises(EvaluatorError):
        evaluate(model, tok, ds, device="cpu", max_per_task=500)


@pytest.mark.parametrize("form", ["tuple", "artifact", "prepared"])
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("cap", [-1, 500])
def test_missing_render_or_incompatible_prepared_cap(artifact, tok, tmp_path, model, form, strict, cap):
    if form == "tuple":
        dataset = (artifact, "cap16")
    elif form == "artifact":
        dataset = D.resolve_artifact(artifact, "cap16")
    else:
        dataset = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    render = "full" if cap == -1 else f"cap{cap}"
    error = "cap.*incompatible" if form == "prepared" else f"--configs {render}"
    with pytest.raises(ValueError, match=error):
        evaluate(model, tok, dataset, device="cpu", max_per_task=cap, strict=strict)


# --------------------------------------------------------------------------- #
# 8. D3-style staged artifact (real D1 builder) end-to-end + stock parity     #
# --------------------------------------------------------------------------- #


def test_d3_staged_artifact_end_to_end_stock_parity(tmp_path, tok):
    from test_data import _d3_artifact

    art = _d3_artifact(tmp_path)  # real dataset/build.py staging, configs cap16/cap500/full
    ds = load_prepared(art, "full", tokenizer=tok, cache_dir=tmp_path / "cache")
    model = make_model(vocab=128, max_pos=258)
    res = evaluate(model, tok, ds, return_details=True, device="cpu", max_per_task=-1, attention_backend="native")
    outcomes, agg, core, _pt = stock_reference(model, tok, ds)
    assert list(res.per_task.keys()) == ["mc_task", "schema_task", "lm_task"]
    assert [res.per_task[t].b_t for t in res.per_task] == [0.25, 0.5, 0.0]
    assert [res.per_task[t].n_evaluated for t in res.per_task] == [20, 3, 4]  # full population
    capped = evaluate(model, tok, (art, "cap16"), return_details=True, device="cpu", max_per_task=16, attention_backend="native")
    assert [capped.per_task[t].n_evaluated for t in capped.per_task] == [16, 3, 4]
    for source in (art, (art, "full"), D.resolve_artifact(art, "full")):
        full = evaluate(model, tok, source, return_details=True, device="cpu", max_per_task=-1, attention_backend="native")
        assert full.counts.questions_evaluated == 27 and full.subset_score == res.subset_score
    assert res.decisions == {q: (o[4], o[3]) for q, o in outcomes.items()}
    for task, ta in res.per_task.items():
        a, b, c, n = agg[task]
        assert ta.n_evaluated == n and ta.a_t == pytest.approx(a, abs=1e-12)
        assert ta.c_t == pytest.approx(c, abs=1e-12)
    assert res.subset_score == pytest.approx(core, abs=1e-12)
    # cross-question batching identical on the staged artifact too
    r1 = evaluate(model, tok, ds, return_details=True, device="cpu", max_rows=1, attention_backend="torch")
    assert r1.subset_score == res.subset_score
    assert r1.decisions == res.decisions


# --------------------------------------------------------------------------- #
# 9. MPS tiny-model correctness (only if available; serialized)               #
# --------------------------------------------------------------------------- #


def test_mps_tiny_model_if_available(prepared, tok):
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available on this host")
    model_cpu = make_model()
    r_cpu = evaluate(model_cpu, tok, prepared, return_details=True, device="cpu", attention_backend="native")
    model_mps = make_model()
    model_mps.load_state_dict(model_cpu.state_dict())
    model_mps.to("mps")
    r_mps = evaluate(model_mps, tok, prepared, return_details=True, device="mps", attention_backend="native")
    assert r_mps.decisions == r_cpu.decisions and r_mps.predictions == r_cpu.predictions


# --------------------------------------------------------------------------- #
# E2 — packed strategy: window normalization (TODO §14 review finding)        #
# --------------------------------------------------------------------------- #


def test_normalize_window_contract():
    # C5 window is LEFT-only: None/int pass through, (left, 0) -> int(left),
    # left < 0 -> None, right != 0 -> UnsupportedModelError before forward
    assert normalize_window(None) is None
    assert normalize_window(4) == 4
    assert normalize_window((4, 0)) == 4
    assert normalize_window([-1, 0]) is None
    assert normalize_window((-1, -1)) is None
    with pytest.raises(UnsupportedModelError):
        normalize_window((4, 2))       # right != 0 rejected
    with pytest.raises(UnsupportedModelError):
        normalize_window((0, 1))
    with pytest.raises(UnsupportedModelError):
        normalize_window((4,))         # malformed
    with pytest.raises(UnsupportedModelError):
        normalize_window(True)
    with pytest.raises(UnsupportedModelError):
        normalize_window("8")


def test_hf_sliding_window_through_packed_path(prepared, tok, monkeypatch):
    """HF sliding_window (right==0) works through the packed path; the C5 op
    receives the normalized LEFT-only int window, never a native tuple."""
    model = make_model(sliding_window=8, layer_types=["sliding_attention", "full_attention"])
    seen_windows = []

    def recording_op(q, k, v, **kw):
        seen_windows.append(kw.get("window"))
        return shared_prefix_attn(q, k, v, **kw)

    monkeypatch.setattr("flash_core_eval.attention.shared_prefix_attn", recording_op)
    rp = evaluate(model, tok, prepared, return_details=True, device="cpu", strategy="packed", attention_backend="torch")
    # every window the op received is None or a plain positive int (C5), never a tuple
    assert seen_windows and all(
        w is None or (isinstance(w, int) and not isinstance(w, bool) and w >= 1) for w in seen_windows
    )
    assert 8 in seen_windows  # the sliding layer's window reached the op as int(8)

    r_ord = evaluate(model, tok, prepared, return_details=True, device="cpu", strategy="ordinary", attention_backend="torch")
    r_nat = evaluate(model, tok, prepared, return_details=True, device="cpu", strategy="ordinary", attention_backend="native",
                     max_rows=1)
    assert rp.decisions == r_ord.decisions == r_nat.decisions
    assert rp.predictions == r_ord.predictions == r_nat.predictions


def test_gptlab_window_sizes_through_packed_path(tmp_path, tok):
    """GPT-Lab window_sizes with right==0 work through the packed path; a
    right!=0 window is rejected with UnsupportedModelError before any forward."""
    from test_model import make_gptlab_model

    model, _ = make_gptlab_model(n_kv_heads=1, window_pattern="SS", window_size=4, softcap=12.0)
    with torch.no_grad():
        for block in model.blocks:
            block.attention.o_proj.weight.normal_(0, 0.1)
        model.lm_head.weight.normal_(0, 0.1)
    model.eval()
    assert model.window_sizes == [(4, 0), (-1, 0)]

    art = make_artifact(tmp_path / "art", "cap16", 16, gptlab_rows(), TINY_TASKS)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    import benchmarks.gptlab as gptlab_glue
    adapter = gptlab_glue.gptlab_adapter(model, tok)

    rp = evaluate(adapter, None, ds, return_details=True, device="cpu", strategy="packed", attention_backend="torch")
    # independent ordinary teacher-forced rows (native attention, 1 row/forward)
    ro = evaluate(adapter, None, ds, return_details=True, device="cpu", strategy="ordinary", attention_backend="native",
                  max_rows=1)
    multi = evaluate(adapter, None, ds, return_details=True, device="cpu", strategy="ordinary",
                     attention_backend="native", max_rows=4)
    assert rp.decisions == ro.decisions == multi.decisions
    assert rp.predictions == ro.predictions == multi.predictions

    model.window_sizes = [(4, 1), (-1, 0)]
    with pytest.raises(UnsupportedModelError, match="right=1"):
        gptlab_glue.gptlab_adapter(model, tok)
def test_packed_layout_positions_and_score_map(prepared, tok):
    """L1 plan_packed maps/positions proven independently of the metadata:
    branch-local positions reset after the shared prefix, the prefix is stored
    exactly once, and every score_map entry is the exact (predictor, target)."""
    rows = prepared.rows()
    batches = plan_packed(rows, max_rows=4, max_context=64, max_width=64)
    assert batches
    row_by_key = {(r.question_id, r.option): r for r in rows}
    for b in batches:
        T = b.physical_width
        seg = b.segments.tolist()
        # segments form an ordered partition of [0, T)
        assert seg[0][0] == 0 and seg[-1][1] == T
        assert all(seg[i][1] == seg[i + 1][0] for i in range(len(seg) - 1))
        pl = b.prefix_len
        if pl > 0:
            assert seg[0] == [0, pl, 0]  # root prefix segment first
        for r, m in enumerate(b.row_meta):
            row = row_by_key[(m.question_id, m.option)]
            s, e, spl = (int(x) for x in b.segments[m.segment])
            # branch-local positions: sharing branch continues at prefix_len,
            # independent rows restart at 0
            if spl > 0:
                assert s >= pl
                assert b.positions[s:e].tolist() == list(range(pl, pl + (e - s)))
                # row tokens = shared prefix (stored once) + own branch
                assert b.input_ids[:pl].tolist() == list(row.token_ids[:pl])
                assert b.input_ids[s:e].tolist() == list(row.token_ids[pl:])

                def mapping(j, s=s):
                    return j if j < pl else s + (j - pl)
            else:
                assert b.positions[s:e].tolist() == list(range(e - s))
                assert b.input_ids[s:e].tolist() == list(row.token_ids)

                def mapping(j, s=s):
                    return s + j
            # exact score map: (predictor of t, target t) in packed coordinates
            sm = b.score_map[r].tolist()
            assert sm == [[mapping(t - 1), mapping(t)] for t in range(row.score_start, row.score_end)]
            # targets are the actual scored tokens
            tgt = [int(b.input_ids[tg]) for _, tg in sm]
            assert tgt == list(row.token_ids[row.score_start:row.score_end])
    # the shared prompt tokens appear exactly once in the buffer
    for b in batches:
        if b.prefix_len > 0:
            group = [m for m in b.row_meta if int(b.segments[m.segment][2]) > 0]
            assert len(group) >= 2
            common = rows[0].token_ids  # recompute common prefix of the group rows
            pref = None
            for m in group:
                row = row_by_key[(m.question_id, m.option)]
                if pref is None:
                    pref = list(row.token_ids)
                else:
                    k = 0
                    while k < min(len(pref), len(row.token_ids)) and pref[k] == row.token_ids[k]:
                        k += 1
                    pref = pref[:k]
            assert b.prefix_len == len(pref)
            assert b.input_ids[: b.prefix_len].tolist() == pref
    print(f"packed layout: {len(batches)} batches, prefix lens {[b.prefix_len for b in batches]}, "
          f"physical widths {[b.physical_width for b in batches]}; positions/score maps verified")


def test_packed_perturbation_isolation(prepared, model, tok):
    """Perturbing a sibling branch or another question's row in the same packed
    buffer leaves every other segment's hidden states and selected states
    bit-identical (and the perturbed row's own branch states change)."""
    rows = prepared.rows()
    # 2 options of mcq/0 (shared prefix) + both options of mcq/1 (cross-question
    # rows in the same buffer; mcq/1 opt1's scored span enters its own branch)
    sel = [r for r in rows if r.question_id == "mcq/0"][:2] + [r for r in rows if r.question_id == "mcq/1"]
    assert len(sel) == 4
    b = pack_shared_prefix(sel, max_rows=4, max_context=64, max_width=64)
    assert b.prefix_len > 0 and b.n_rows == 4  # mcq/0 shares its prefix, mcq/1 rides along
    adapter = ModelAdapter(model, tok)

    def run(ids):
        out = adapter.forward_hidden(
            ids.unsqueeze(0).long(), positions=b.positions.unsqueeze(0).long(),
            segments=b.segments, attention_op=shared_prefix_attn,
        )
        return out.hidden[0]  # (T, D)

    def seg_hidden(h, r):
        s, e, _ = (int(x) for x in b.segments[b.row_meta[r].segment])
        return h[s:e]

    def sel_states(h):
        return {r: h[b.score_map[r][:, 0].long()] for r in range(b.n_rows) if b.score_map[r].shape[0]}

    h0 = run(b.input_ids)
    s0 = sel_states(h0)
    vocab = model.config.vocab_size

    def perturb(row_idx):
        ids = b.input_ids.clone()
        s = int(b.segments[b.row_meta[row_idx].segment][0])
        ids[s] = (int(ids[s]) + 7) % vocab
        return ids

    # sibling branch (row 1, same question) perturbed -> every other segment's
    # hidden states and selected states bit-identical; row 1's branch changes
    h1 = run(perturb(1))
    s1 = sel_states(h1)
    for r in (0, 2, 3):
        assert torch.equal(seg_hidden(h0, r), seg_hidden(h1, r)), f"sibling perturbation leaked into row {r} segment"
        assert torch.equal(s0[r], s1[r]), f"sibling perturbation leaked into row {r} selected states"
    assert not torch.equal(seg_hidden(h0, 1), seg_hidden(h1, 1))
    # the shared prefix segment is untouched by a branch perturbation
    assert torch.equal(h0[: b.prefix_len], h1[: b.prefix_len])

    # other question's row (row 3 = mcq/1 opt1, span enters its own branch)
    # perturbed -> all mcq/0 rows unchanged, row 3's own states change
    h2 = run(perturb(3))
    s2 = sel_states(h2)
    for r in (0, 1, 2):
        assert torch.equal(seg_hidden(h0, r), seg_hidden(h2, r)), f"cross-question perturbation leaked into row {r}"
        assert torch.equal(s0[r], s2[r]), f"cross-question perturbation leaked into row {r} selected"
    assert not torch.equal(seg_hidden(h0, 3), seg_hidden(h2, 3))
    assert not torch.equal(s0[3], s2[3])  # its scored predictor sits in its own branch

    # selected logits through the native head obey the same isolation
    logits0 = {r: adapter.head(s0[r]) for r in s0}
    logits2 = {r: adapter.head(s2[r]) for r in s2}
    for r in (0, 1, 2):
        assert torch.equal(logits0[r], logits2[r])
    assert not torch.equal(logits0[3], logits2[3])
    print(f"perturbation isolation: {b.n_rows} rows, prefix_len={b.prefix_len}, T={b.physical_width}; "
          f"sibling and cross-question perturbations fully isolated (bitwise)")


def test_packed_native_attention_restored_on_exception(prepared, model, tok, monkeypatch):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    model.train()
    p0 = next(model.parameters()).detach().clone()

    def boom(*a, **k):
        raise RuntimeError("injected packed failure")

    monkeypatch.setattr("flash_core_eval.attention.shared_prefix_attn", boom)
    with pytest.raises(RuntimeError, match="injected packed failure"):
        evaluate(model, tok, prepared, device="cpu", strategy="packed", attention_backend="torch")
    monkeypatch.undo()
    assert not dict(ALL_ATTENTION_FUNCTIONS._local_mapping)  # registry restored despite the throw
    assert model.training is True
    assert torch.equal(p0, next(model.parameters()).detach())
    # and the packed path still works afterwards with the real op
    r = evaluate(model, tok, prepared, return_details=True, device="cpu", strategy="packed", attention_backend="torch")
    assert r.counts.questions_evaluated == 4
    assert not dict(ALL_ATTENTION_FUNCTIONS._local_mapping)


def test_packed_gqa_nondefault_scale_softcap_hf(prepared, tok, monkeypatch):
    """GQA + a nondefault native attention scale + logits softcap through the
    packed path, vs independent native rows and the stock reference."""
    model = make_model(num_key_value_heads=1, logits_softcap=30.0)  # GQA + softcap
    for layer in model.model.layers:
        layer.self_attn.scaling = 0.5  # nondefault native scale (not 1/sqrt(16)=0.25)
    from unittest.mock import Mock
    op = Mock(wraps=shared_prefix_attn)
    monkeypatch.setattr("flash_core_eval.attention.shared_prefix_attn", op)
    rp = evaluate(model, tok, prepared, return_details=True, device="cpu", strategy="packed")
    assert op.called
    for call in op.call_args_list:
        assert call.kwargs["scale"] == 0.5
        assert call.args[0].shape[1] == 2 and call.args[1].shape[1] == 1

    r_ind = evaluate(model, tok, prepared, return_details=True, device="cpu", strategy="ordinary", attention_backend="native",
                     max_rows=1)
    outcomes, _, core, _ = stock_reference(model, tok, prepared)
    assert rp.decisions == r_ind.decisions == {q: (o[4], o[3]) for q, o in outcomes.items()}
    assert rp.subset_score == pytest.approx(core, abs=1e-12)


def test_packed_big_dataset_stock_core(big_prepared, model, tok):
    native = evaluate(model, tok, big_prepared, return_details=True, device="cpu", attention_backend="native", max_rows=1)
    packed = evaluate(model, tok, big_prepared, return_details=True, device="cpu", strategy="packed")
    assert packed == native


def test_packed_mps_tiny_model_if_available(prepared, tok):
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available on this host")
    model_cpu = make_model()
    r_cpu_o = evaluate(model_cpu, tok, prepared, return_details=True, device="cpu", strategy="ordinary", attention_backend="torch")
    r_cpu_p = evaluate(model_cpu, tok, prepared, return_details=True, device="cpu", strategy="packed", attention_backend="torch")
    model_mps = make_model()
    model_mps.load_state_dict(model_cpu.state_dict())
    model_mps.to("mps")
    r_mps = evaluate(model_mps, tok, prepared, return_details=True, device="mps", strategy="packed", attention_backend="torch")
    assert r_mps.decisions == r_cpu_p.decisions == r_cpu_o.decisions
    assert r_mps.predictions == r_cpu_p.predictions == r_cpu_o.predictions


def test_attention_backend_name_and_hardware_rejection(prepared, tok):
    """Unknown attention_backend names are rejected; packed+native rejected;
    metal on non-MPS hardware is rejected BEFORE any forward with no silent
    fallback (the actual used backend is never faked)."""
    model = make_model()
    adapter = ModelAdapter(model, tok)
    with pytest.raises(EvaluatorError, match="attention_backend"):
        evaluate(adapter, tok, prepared, device="cpu", attention_backend="fa4")
    with pytest.raises(EvaluatorError, match="packed"):
        evaluate(adapter, tok, prepared, device="cpu", strategy="packed", attention_backend="native")
    with pytest.raises(UnsupportedBackendError, match="MPS"):
        evaluate(adapter, tok, prepared, device="cpu", strategy="packed", attention_backend="metal")


def test_metal_packed_end_to_end_mps_if_available(prepared, tok, monkeypatch):
    """I1 acceptance: tiny end-to-end parity on MPS, strategy="packed",
    attention_backend="metal" vs "torch" (oracle) vs "native" independent rows
    on a tiny in-memory HF model + tiny staged artifact: identical winners/LM
    decisions and unchanged CORE."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available on this host")
    monkeypatch.setenv("CORE_EVAL_METAL_DEV_JIT", "1")  # dev shader compile (qualification loop)

    model_cpu = make_model()
    r_torch_cpu = evaluate(model_cpu, tok, prepared, return_details=True, device="cpu", strategy="packed",
                           attention_backend="torch")
    model_mps = make_model()
    model_mps.load_state_dict(model_cpu.state_dict())
    model_mps.to("mps")
    r_metal = evaluate(model_mps, tok, prepared, return_details=True, device="mps", strategy="packed",
                       attention_backend="metal")
    r_torch_mps = evaluate(model_mps, tok, prepared, return_details=True, device="mps", strategy="packed",
                           attention_backend="torch")
    r_native = evaluate(model_cpu, tok, prepared, return_details=True, device="cpu", strategy="ordinary",
                        attention_backend="native", max_rows=1)  # independent rows

    # Compare winners and greedy continuations across providers.
    assert r_metal.subset_score == r_torch_cpu.subset_score == r_torch_mps.subset_score == r_native.subset_score
    assert r_metal.decisions == r_torch_cpu.decisions == r_torch_mps.decisions == r_native.decisions
    assert r_metal.predictions == r_torch_cpu.predictions == r_torch_mps.predictions == r_native.predictions

    # unsupported compute dtype is rejected at backend resolution (no forward,
    # no fallback); MPS itself cannot hold a float64 model, so this is checked
    # at the dispatch boundary used by evaluate()
    with pytest.raises(UnsupportedBackendError, match="dtype"):
        get_attention_backend("metal", device="mps", dtype=torch.float64)


def test_metal_strict_load_error_surfaces_mps_if_available(prepared, tok, monkeypatch):
    """Strict metal backend surfaces the ORIGINAL load error (chained) when no
    shader toolchain is configured — no silent fallback to torch."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available on this host")
    for var in ("CORE_EVAL_METAL_DEV_JIT", "CORE_EVAL_METAL_METALLIB", "CORE_EVAL_LOCAL_KERNELS"):
        monkeypatch.delenv(var, raising=False)
    model_mps = make_model().to("mps")
    with pytest.raises(UnsupportedBackendError, match="load/exec probe") as ei:
        evaluate(model_mps, tok, prepared, device="mps", strategy="packed",
                 attention_backend="metal", allow_metal_jit=False)
    assert ei.value.__cause__ is not None
    assert "no Metal shader library" in str(ei.value.__cause__)


# --------------------------------------------------------------------------- #
# E2 GPT-Lab fixtures (uppercase-only text: token ids must stay < vocab 100)   #
# --------------------------------------------------------------------------- #


def gptlab_rows():
    """tiny_rows with uppercase/digit/punct-only text (TinyTokenizer ids < 100)."""
    rows = tiny_rows()
    rows[1].update(choices=["Q1? XX", "Q1? YY"], demo_ids=[])
    rows[2]["choices"] = ["CTX1 CONT", "CTX2 CONT"]
    rows[3].update(prompt="CTX", full="CTX ANS")
    return rows


def test_gptlab_packed_vs_native_rows(tmp_path, tok):
    """Real tiny GPT-Lab model (benchmarks/gptlab.py adapter, GQA + logits
    softcap) through the public packed evaluator vs independent ordinary
    teacher-forced native rows."""
    from test_model import make_gptlab_model

    model, _ = make_gptlab_model(n_kv_heads=1)
    art = make_artifact(tmp_path / "art", "cap16", 16, gptlab_rows(), TINY_TASKS)
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    import benchmarks.gptlab as gptlab_glue
    adapter = gptlab_glue.gptlab_adapter(model, tok)

    rp = evaluate(adapter, None, ds, return_details=True, device="cpu", strategy="packed", attention_backend="torch")
    ro = evaluate(adapter, None, ds, return_details=True, device="cpu", strategy="ordinary", attention_backend="native",
                  max_rows=1)
    assert rp.decisions == ro.decisions and rp.predictions == ro.predictions
    from benchmarks.run import benchmark
    record, = benchmark(adapter, None, ds, [dict(strategy="packed", attention_backend="torch")],
                        repeats=1, warmups=0)
    assert record["subset_score"] == ro.subset_score
    assert record["attention"]["calls"]["torch"] == record["forwards"] * model.config.n_layers
    # native flash_attn_func restored after the run
    for block in model.blocks:
        assert "flash_attn_func" in vars(block.attention.flash_attn)


# --------------------------------------------------------------------------- #
# R2 — opt-in stratified selection, estimators and uncertainty (TODO §12)     #
#                                                                             #
# Deterministic hand-specified strata fixture over a tiny "full" artifact:   #
#   mcq     N_t=6: stratum 0 = {mcq/0,mcq/2,mcq/3,mcq/5} (N=4, ranks 1,2,5,6) #
#                  stratum 1 = {mcq/1,mcq/4}           (N=2, ranks 3,4)       #
#   schemaq N_t=4: stratum 0 = {schemaq/0,schemaq/2}   (N=2, ranks 1,3)      #
#                  stratum 1 = {schemaq/1,schemaq/3}   (N=2, ranks 2,4)      #
#   lmq     N_t=4: stratum 0 = {lmq/0,lmq/1,lmq/2}      (N=3, ranks 1,2,3)    #
#                  stratum 1 = {lmq/3}                 (N=1, rank 4)        #
# cap=2 -> mcq stratum1 and lmq stratum1 NOT entered (too-small-cap limitation);#
# cap=4 -> mcq disproportionate (n_s0=2 of N=4, n_s1=2 of N=2=census),        #
#          schemaq+lmq census; aggregate variance estimable.                 #
# cap>=6 -> census everywhere: Var=0 and alpha=0 == stock full CORE.         #
# --------------------------------------------------------------------------- #

STRAT_RANK_ROWS = [
    dict(task="mcq", question_id="mcq/0", stratum=0, rank=1),
    dict(task="mcq", question_id="mcq/2", stratum=0, rank=2),
    dict(task="mcq", question_id="mcq/1", stratum=1, rank=3),
    dict(task="mcq", question_id="mcq/4", stratum=1, rank=4),
    dict(task="mcq", question_id="mcq/3", stratum=0, rank=5),
    dict(task="mcq", question_id="mcq/5", stratum=0, rank=6),
    dict(task="schemaq", question_id="schemaq/0", stratum=0, rank=1),
    dict(task="schemaq", question_id="schemaq/1", stratum=1, rank=2),
    dict(task="schemaq", question_id="schemaq/2", stratum=0, rank=3),
    dict(task="schemaq", question_id="schemaq/3", stratum=1, rank=4),
    dict(task="lmq", question_id="lmq/0", stratum=0, rank=1),
    dict(task="lmq", question_id="lmq/1", stratum=0, rank=2),
    dict(task="lmq", question_id="lmq/2", stratum=0, rank=3),
    dict(task="lmq", question_id="lmq/3", stratum=1, rank=4),
]


def strat_rows():
    rows = []
    for i in range(6):
        rows.append(dict(task="mcq", question_id=f"mcq/{i}", source_index=i, type="mc",
                         prompt=f"Q{i}? ", choices=[f"Q{i}? aa{i}", f"Q{i}? bb{i}"],
                         gold=i % 2, full="", demo_ids=[], delimiter=" "))
    for i in range(4):
        rows.append(dict(task="schemaq", question_id=f"schemaq/{i}", source_index=i, type="schema",
                         prompt="", choices=[f"ctx{i} one cont", f"ctx{i} two cont"],
                         gold=i % 2, full="", demo_ids=[], delimiter=" "))
    for i in range(4):
        rows.append(dict(task="lmq", question_id=f"lmq/{i}", source_index=i, type="lm",
                         prompt=f"ctx{i}", choices=[], gold=-1, full=f"ctx{i} ans",
                         demo_ids=[], delimiter=" "))
    return rows


STRAT_TASKS = [
    dict(task="mcq", type="mc", dataset_uri="mcq.jsonl", N_t=6, n_selected=6, random_baseline=0.5),
    dict(task="schemaq", type="schema", dataset_uri="s.jsonl", N_t=4, n_selected=4, random_baseline=0.5),
    dict(task="lmq", type="lm", dataset_uri="l.jsonl", N_t=4, n_selected=4, random_baseline=0.0),
]


@pytest.fixture()
def strat_artifact(tmp_path):
    art = make_artifact(tmp_path / "art", "full", None, strat_rows(), STRAT_TASKS)
    man = D.load_manifest(art, "full")
    make_rank_sidecar(art, "hand", STRAT_RANK_ROWS, manifest=man, seed=11)
    return art


def _hand_stratified(correct, cap, tasks=STRAT_TASKS, rank_rows=STRAT_RANK_ROWS):
    """Independent test-side recomputation of the R2 stratified report from the
    actual per-question correctness and the hand-specified sidecar (plain Python
    arithmetic — NOT via evaluator internals)."""
    rows = {r["question_id"]: r for r in rank_rows}
    out = {}
    for entry in tasks:
        task = entry["task"]
        N_t = int(entry["N_t"])
        b = float(entry["random_baseline"])
        members: dict[int, list[str]] = {}
        for q, r in rows.items():
            if q.startswith(task + "/"):
                members.setdefault(r["stratum"], []).append(q)
        lim = min(cap, N_t)
        sel = {q for q, r in rows.items() if q.startswith(task + "/") and r["rank"] <= lim}
        strata = {}
        a_hat = 0.0
        for h, mem in members.items():
            N_th = len(mem)
            s = [q for q in mem if q in sel]
            ev = [q for q in s if q in correct]
            n_cor = sum(1 for q in ev if correct[q])
            a_th = (n_cor / len(ev)) if ev else None
            strata[h] = dict(N_th=N_th, n_selected=len(s), n_evaluated=len(ev),
                             n_correct=n_cor, a_th=a_th)
            if ev:
                a_hat += (N_th / N_t) * a_th
        n_sel = sum(s["n_selected"] for s in strata.values())
        n_ev = sum(s["n_evaluated"] for s in strata.values())
        n_cor = sum(s["n_correct"] for s in strata.values())
        raw = (n_cor / n_ev) if n_ev else float("nan")
        missing = sorted(h for h, s in strata.items() if s["n_selected"] > 0 and s["n_evaluated"] == 0)
        uncovered = sorted(h for h, s in strata.items() if s["n_selected"] == 0)
        complete = bool(strata) and not missing and not uncovered
        coverage = sum(s["N_th"] for h, s in strata.items() if s["n_selected"] > 0) / N_t
        var = float("nan")
        if complete and (n_sel - n_ev) == 0:
            if any(strata[h]["n_evaluated"] != strata[h]["N_th"] and strata[h]["n_evaluated"] == 1
                   for h in strata):
                var = float("nan")  # singleton noncensus stratum
            else:
                var = 0.0
                for h, s in strata.items():
                    n = s["n_evaluated"]
                    if n == s["N_th"]:
                        continue  # census: zero
                    p = s["a_th"]
                    s2 = n * p * (1.0 - p) / (n - 1)  # binary sample variance
                    var += (s["N_th"] / N_t) ** 2 * (1.0 - n / s["N_th"]) * s2 / n
        c_t = ((a_hat - b) / (1.0 - b)) if n_ev else float("nan")
        out[task] = dict(N_t=N_t, b=b, strata=strata, n_selected=n_sel, n_evaluated=n_ev,
                         n_correct=n_cor, raw=raw, a_hat=a_hat, c_t=c_t, complete=complete,
                         missing=missing, uncovered=uncovered, var=var, coverage=coverage)
    return out


def _hand_c_alpha(hand, alpha):
    ev = [t for t, v in hand.items() if v["n_evaluated"] > 0]
    w = {t: (1.0 if alpha == 0 else float(hand[t]["N_t"]) ** alpha) for t in ev}
    s = sum(w.values())
    w = {t: x / s for t, x in w.items()}
    c = sum(w[t] * hand[t]["c_t"] for t in ev)
    var = None
    if all(hand[t]["var"] == hand[t]["var"] and hand[t]["complete"] for t in ev):
        var = sum((w[t] / (1.0 - hand[t]["b"])) ** 2 * hand[t]["var"] for t in ev)
    return c, w, var


def test_r2_stratified_selection_and_row_identity(strat_artifact, tok, model):
    r_stock = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu",
                       attention_backend="native")
    assert r_stock.selection == "stock" and r_stock.stratified is None and r_stock.weighted is None
    assert r_stock.counts.questions_evaluated == 14

    r2 = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu", attention_backend="native",
                  ranks="hand", stratified_cap=2)
    assert r2.selection == "stratified" and r2.stratified is not None

    # nested selection by stable question_id: cap 2 selects ranks <= min(2, N_t)
    exp_sel = {"mcq": {"mcq/0", "mcq/2"}, "schemaq": {"schemaq/0", "schemaq/1"},
               "lmq": {"lmq/0", "lmq/1"}}
    assert set(r2.decisions) == set.union(*exp_sel.values())
    assert r2.counts.questions_evaluated == 6
    r4 = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu", attention_backend="native",
                  ranks="hand", stratified_cap=4)
    assert r4.counts.questions_evaluated == 12

    assert r2.decisions.keys() <= r4.decisions.keys() <= r_stock.decisions.keys()
    for q, decision in r2.decisions.items():
        assert decision == r4.decisions[q] == r_stock.decisions[q]

    # protocol metadata tracked: sidecar name, fingerprint, cap, seed, counts
    sr = r2.stratified
    assert sr.protocol == "stratified" and sr.ranks_name == "hand" and sr.seed == 11 and sr.cap == 2
    assert sr.rank_content_sha256 == D.rank_content_hash(STRAT_RANK_ROWS)
    assert sr.rank_content_sha256.startswith("sha256:")
    assert sr.dataset_fingerprint == D.load_manifest(strat_artifact, "full")["fingerprint"]
    assert sr.n_selected == 6 and sr.n_population == 14  # actual sample / population counts
    assert "ranks/hand.json" in sr.ranks_path


def test_r2_hand_computed_strata_estimates(strat_artifact, tok, model):
    r_full = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu",
                      attention_backend="native")
    correct = {q: d[1] for q, d in r_full.decisions.items()}
    assert len(correct) == 14

    for cap in (2, 4):
        res = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu",
                       attention_backend="native", ranks="hand", stratified_cap=cap)
        hand = _hand_stratified(correct, cap)
        sr = res.stratified
        assert sr is not None and sr.cap == cap and sr.alpha == 0.0
        for task, exp in hand.items():
            tr = sr.per_task[task]
            assert tr.N_t == exp["N_t"] and tr.b_t == exp["b"]
            assert (tr.n_selected, tr.n_evaluated, tr.n_correct) == \
                   (exp["n_selected"], exp["n_evaluated"], exp["n_correct"])
            assert tr.raw_a_t == pytest.approx(exp["raw"])
            assert tr.a_hat_t == pytest.approx(exp["a_hat"])       # sum_h (N_th/N_t) a_hat_th
            assert tr.c_t == pytest.approx(exp["c_t"])             # (a_hat_t - b_t)/(1-b_t)
            assert tr.complete == exp["complete"]
            assert tr.missing_strata == exp["missing"] and tr.uncovered_strata == exp["uncovered"]
            assert tr.coverage == pytest.approx(exp["coverage"])
            got_strata = {s.stratum: s for s in tr.strata}
            for h, es in exp["strata"].items():
                gs = got_strata[h]
                assert (gs.N_th, gs.n_selected, gs.n_evaluated, gs.n_correct) == \
                       (es["N_th"], es["n_selected"], es["n_evaluated"], es["n_correct"])
                if es["a_th"] is None:
                    assert math.isnan(gs.a_hat_th)
                else:
                    assert gs.a_hat_th == pytest.approx(es["a_th"])
            if math.isnan(exp["var"]):
                assert math.isnan(tr.var_a)
            else:
                assert tr.var_a == pytest.approx(exp["var"])
        c0, w0, var0 = _hand_c_alpha(hand, 0.0)
        assert sr.c_alpha == pytest.approx(c0)          # equal-task default over stratified c_t
        assert sr.weights == pytest.approx(w0)
        if var0 is not None:
            assert sr.var == pytest.approx(var0)
            if var0 > 0:
                assert sr.estimable and sr.se == pytest.approx(math.sqrt(var0))
                z = 1.959963984540054
                assert sr.interval95 == pytest.approx((c0 - z * math.sqrt(var0), c0 + z * math.sqrt(var0)))
            else:
                assert not sr.estimable and math.isnan(sr.se) and sr.interval95 is None
        else:
            assert not sr.estimable and math.isnan(sr.var) and math.isnan(sr.se)
            assert sr.interval95 is None

    # cap=2: too-small cap for full stratum coverage is EXPOSED, not hidden
    res2 = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu",
                    attention_backend="native", ranks="hand", stratified_cap=2)
    sr2 = res2.stratified
    assert sr2.per_task["mcq"].uncovered_strata == [1] and not sr2.per_task["mcq"].complete
    assert sr2.per_task["lmq"].uncovered_strata == [1] and not sr2.per_task["lmq"].complete
    assert math.isnan(sr2.per_task["mcq"].var_a) and math.isnan(sr2.per_task["lmq"].var_a)
    # schemaq at cap=2: both strata covered by exactly ONE question (singleton, noncensus)
    sch = sr2.per_task["schemaq"]
    assert sch.complete and sch.n_selected == 2
    assert math.isnan(sch.var_a) and "singleton" in sch.var_reason
    # partial mcq estimate uses ONLY the covered stratum (no silent fill from stratum 1)
    hand2 = _hand_stratified(correct, 2)
    mcq = sr2.per_task["mcq"]
    s0 = {s.stratum: s for s in mcq.strata}[0]
    assert mcq.a_hat_t == pytest.approx((s0.N_th / mcq.N_t) * s0.a_hat_th)
    assert mcq.a_hat_t == pytest.approx(hand2["mcq"]["a_hat"])
    assert any("INCOMPLETE" in w for w in sr2.warnings)
    assert not sr2.estimable and sr2.interval95 is None  # no falsely-unbiased interval

    # cap=4: mcq allocation is DISPROPORTIONATE (n_s0=2 of N=4, n_s1=2 of N=2) and the
    # stratified estimator corrects it: a_hat = (4/6) a_s0 + (2/6) a_s1 != raw mean
    res4 = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu",
                    attention_backend="native", ranks="hand", stratified_cap=4)
    hand4 = _hand_stratified(correct, 4)
    mcq4 = res4.stratified.per_task["mcq"]
    st = {s.stratum: s for s in mcq4.strata}
    assert (st[0].N_th, st[0].n_selected) == (4, 2) and (st[1].N_th, st[1].n_selected) == (2, 2)
    assert mcq4.a_hat_t == pytest.approx((4 / 6) * st[0].a_hat_th + (2 / 6) * st[1].a_hat_th)
    assert mcq4.a_hat_t == pytest.approx(hand4["mcq"]["a_hat"])
    assert mcq4.raw_a_t == pytest.approx(hand4["mcq"]["raw"])
    print(f"R2 hand-computed: cap2 a_hat mcq={sr2.per_task['mcq'].a_hat_t:.4f} (partial, exposed), "
          f"cap4 a_hat={mcq4.a_hat_t:.4f} vs raw={mcq4.raw_a_t:.4f} (disproportionate corrected), "
          f"var_a cap4={mcq4.var_a:.6f}, aggregate estimable={res4.stratified.estimable}")


def test_r2_variance_se_interval_and_census_full_equivalence(strat_artifact, tok, model):
    r_full = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu",
                      attention_backend="native")
    correct = {q: d[1] for q, d in r_full.decisions.items()}

    # cap=4: preserve the FPC estimate, withholding a zero-width noncensus interval
    res4 = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu",
                    attention_backend="native", ranks="hand", stratified_cap=4)
    hand4 = _hand_stratified(correct, 4)
    c0, w0, var0 = _hand_c_alpha(hand4, 0.0)
    sr4 = res4.stratified
    assert var0 is not None and var0 >= 0
    assert sr4.var == pytest.approx(var0)
    if var0 > 0:
        assert sr4.estimable and sr4.se == pytest.approx(math.sqrt(var0))
        z = 1.959963984540054
        assert sr4.interval95 == pytest.approx((sr4.c_alpha - z * sr4.se, sr4.c_alpha + z * sr4.se))
        assert any("APPROXIMATE" in w and "estimation" in w for w in sr4.warnings)
    else:
        assert not sr4.estimable and math.isnan(sr4.se) and sr4.interval95 is None
        assert any("zero empirical variance" in w for w in sr4.warnings)
    # per-task: census strata contribute exactly zero (schemaq, lmq at cap=4 are census)
    assert res4.stratified.per_task["schemaq"].var_a == 0.0
    assert res4.stratified.per_task["lmq"].var_a == 0.0
    # mcq stratum 1 is census (n=2=N) -> zero; stratum 0 noncensus n=2 -> the only term
    mcq4 = res4.stratified.per_task["mcq"]
    st = {s.stratum: s for s in mcq4.strata}
    p0 = st[0].a_hat_th
    s2 = 2 * p0 * (1 - p0) / (2 - 1)
    exp_var = (4 / 6) ** 2 * (1 - 2 / 4) * s2 / 2 + (2 / 6) ** 2 * 0.0
    assert mcq4.var_a == pytest.approx(exp_var)

    # cap >= N_t: census everywhere -> Var == 0, SE == 0, degenerate interval, and
    # full-population alpha=0 == stock full CORE for the same inputs/demos
    res99 = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu",
                     attention_backend="native", ranks="hand", stratified_cap=99)
    sr99 = res99.stratified
    for task, tr in sr99.per_task.items():
        assert tr.complete and tr.var_a == 0.0 and tr.coverage == 1.0
        assert tr.a_hat_t == pytest.approx(tr.raw_a_t)  # census: stratified == raw exactly
    assert sr99.estimable and sr99.var == 0.0 and sr99.se == 0.0
    assert sr99.interval95 == (sr99.c_alpha, sr99.c_alpha)
    assert sr99.n_selected == sr99.n_population == 14
    assert res99.decisions == r_full.decisions
    assert res99.predictions == r_full.predictions
    assert res99.subset_score == r_full.subset_score
    assert sr99.c_alpha == pytest.approx(r_full.subset_score)          # alpha=0 full pop == stock CORE
    assert sr99.c_at_alpha(0.0) == pytest.approx(r_full.subset_score)   # recompute without inference
    print(f"R2 variance: cap4 var={sr4.var:.6f} se={sr4.se:.6f} interval={sr4.interval95}; "
          f"census cap99 var=0, C_0={sr99.c_alpha:.6f} == stock core {r_full.subset_score:.6f}")


def test_r2_skipped_question_breaks_variance(tmp_path, tok, model):
    """A selected but unscorable (cropped) question is reported as a skip and
    makes the fixed-n variance NOT estimable — no invalid uncertainty estimate."""
    rows = [
        dict(task="mcrop", question_id="mcrop/0", source_index=0, type="mc",
             prompt="same", choices=["same x", "same x"], gold=0, full="",
             demo_ids=[], delimiter=" "),
        dict(task="mcrop", question_id="mcrop/1", source_index=1, type="mc",
             prompt="Q? ", choices=["Q? a", "Q? b"], gold=0, full="",
             demo_ids=[], delimiter=" "),
    ]
    tasks = [dict(task="mcrop", type="mc", dataset_uri="r.jsonl", N_t=2, n_selected=2,
                  random_baseline=0.5)]
    art = make_artifact(tmp_path / "art", "full", None, rows, tasks)
    man = D.load_manifest(art, "full")
    make_rank_sidecar(art, "hand", [
        dict(task="mcrop", question_id="mcrop/0", stratum=0, rank=1),
        dict(task="mcrop", question_id="mcrop/1", stratum=0, rank=2),
    ], manifest=man)
    res = evaluate(model, tok, (art, "full"), return_details=True, device="cpu", attention_backend="native",
                   ranks="hand", stratified_cap=2)
    summary = evaluate(model, tok, (art, "full"), device="cpu", attention_backend="native",
                       ranks="hand", stratified_cap=2, return_details=False)
    assert summary.skipped is None and summary.counts == res.counts
    assert summary.stratified.per_task["mcrop"].n_skipped == 1
    assert not summary.stratified.estimable and math.isnan(summary.stratified.se)
    assert {s["question_id"] for s in res.skipped} == {"mcrop/0"}  # explicit skip reporting
    tr = res.stratified.per_task["mcrop"]
    assert tr.n_selected == 2 and tr.n_evaluated == 1 and tr.n_skipped == 1
    assert tr.complete  # the stratum IS covered; the skip is exposed via var_reason
    assert math.isnan(tr.var_a) and "skipped" in tr.var_reason
    assert not res.stratified.estimable and math.isnan(res.stratified.se)
    assert res.stratified.interval95 is None
    correct = {q: d[1] for q, d in res.decisions.items()}
    exp_a = 1.0 if correct["mcrop/1"] else 0.0
    assert tr.a_hat_t == pytest.approx(exp_a) and tr.raw_a_t == pytest.approx(exp_a)
    print(f"R2 skip: mcrop n_selected=2 n_evaluated=1 n_skipped=1, var not estimable "
          f"(reason={tr.var_reason!r}), a_hat={tr.a_hat_t:.1f}")


def test_r2_alpha_weights_0_1_intermediate_and_no_extra_forward(strat_artifact, tok, model):
    r_full = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu",
                      attention_backend="native")
    N = {t: ta.N_t for t, ta in r_full.per_task.items()}
    c = {t: ta.c_t for t, ta in r_full.per_task.items()}
    assert N == {"mcq": 6, "schemaq": 4, "lmq": 4}

    def hand(alpha):
        w = {t: (1.0 if alpha == 0 else float(N[t]) ** alpha) for t in N}
        s = sum(w.values())
        return sum(w[t] / s * c[t] for t in N), {t: w[t] / s for t in w}

    # alpha=0 == stock equal-task CORE; alpha=1 == population weights N_t/sum N_t;
    # intermediate alpha recomputable from the same results WITHOUT inference
    for alpha in (0.0, 0.25, 0.5, 1.0):
        exp_c, exp_w = hand(alpha)
        assert r_full.core_at_alpha(alpha) == pytest.approx(exp_c)
        assert sum(exp_w.values()) == pytest.approx(1.0)
    assert r_full.core_at_alpha(0.0) == pytest.approx(r_full.subset_score)
    _c1, w1 = hand(1.0)
    assert w1 == pytest.approx({"mcq": 6 / 14, "schemaq": 4 / 14, "lmq": 4 / 14})

    # opt-in alpha on evaluate: separately labeled weighted metric, stock core unchanged,
    # and aggregation added NO extra forward
    ra = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu",
                  attention_backend="native", alpha=1.0)
    assert ra.weighted is not None and ra.weighted["alpha"] == 1.0
    assert ra.weighted["C_alpha"] == pytest.approx(hand(1.0)[0])
    assert ra.weighted["weights"] == pytest.approx(w1)
    assert "alpha=1.0" in ra.weighted["label"] and "separately" in ra.weighted["label"]
    assert ra.subset_score == r_full.subset_score
    assert ra.core_at_alpha(0.5) == pytest.approx(hand(0.5)[0])  # recompute, no inference

    # weights use manifest N_t over the EVALUATED task set — never sample counts:
    # a cap=2 run evaluates only 6 questions but the alpha=1 weights are still N_t-based
    r2 = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu",
                  attention_backend="native", ranks="hand", stratified_cap=2, alpha=1.0)
    assert r2.counts.questions_evaluated == 6
    assert r2.weighted["weights"] == pytest.approx(w1)
    assert r2.stratified.c_at_alpha(1.0) == pytest.approx(
        sum(w1[t] * r2.stratified.per_task[t].c_t for t in w1))


def test_r2_validation_errors(strat_artifact, tok, model, tmp_path):
    with pytest.raises(EvaluatorError, match="stratified_cap"):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu", ranks="hand")
    with pytest.raises(EvaluatorError, match="stratified_cap"):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu", ranks="hand", stratified_cap=0)
    with pytest.raises(EvaluatorError, match="alpha"):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu", alpha=-0.5)
    # stratified selection requires the FULL population (cap=None, config full)
    art16 = make_artifact(tmp_path / "a16", "cap16", 16, strat_rows(), STRAT_TASKS)
    with pytest.raises(EvaluatorError, match="stratified"):
        evaluate(model, tok, (art16, "cap16"), device="cpu", max_per_task=16, ranks="hand", stratified_cap=2)
    # unknown sidecar name
    with pytest.raises(Exception):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu", ranks="nope", stratified_cap=2)
    # sidecar whose IDs do not cover the full prepared population -> strict coverage error
    bad = [dict(r) for r in STRAT_RANK_ROWS]
    for r in bad:
        if r["question_id"] == "lmq/3":
            r["question_id"] = "lmq/9"
    make_rank_sidecar(strat_artifact, "badcov", bad, manifest=D.load_manifest(strat_artifact, "full"))
    with pytest.raises(EvaluatorError, match="ID coverage"):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu", ranks="badcov", stratified_cap=4)


@pytest.mark.parametrize("alpha", [float("inf"), -float("inf"), float("nan")])
def test_nonfinite_alpha_rejected_in_weighting_entry_points(strat_artifact, tok, model, alpha):
    result = evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu", max_per_task=-1,
                     ranks="hand", stratified_cap=4)
    operations = (
        lambda: evaluate(model, tok, (strat_artifact, "full"), return_details=True, device="cpu", alpha=alpha),
        lambda: evaluator_mod.task_weights({"task": 1}, alpha, ["task"]),
        lambda: evaluator_mod.weighted_core_alpha({}, alpha),
        lambda: result.core_at_alpha(alpha),
        lambda: result.stratified.c_at_alpha(alpha),
    )
    for operation in operations:
        with pytest.raises(EvaluatorError, match="alpha"):
            operation()


# CUDA execution qualification is separate; see benchmarks/README.md.


def test_scoring_backend_name_and_strict_rejection(prepared, tok):
    """Unknown scoring_backend names are rejected; scoring_backend='cuda' on
    non-CUDA hardware is rejected BEFORE any forward with the original error
    (no silent fallback under strict)."""
    from flash_core_eval.scoring import UnsupportedBackendError as ScoringUnsupported

    model = make_model()
    adapter = ModelAdapter(model, tok)
    with pytest.raises(EvaluatorError, match="scoring_backend"):
        evaluate(adapter, tok, prepared, device="cpu", scoring_backend="fa4")
    for strict in (True, False):
        with pytest.raises(ScoringUnsupported, match="CUDA"):
            evaluate(adapter, tok, prepared, device="cpu", scoring_backend="cuda", strict=strict)


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("case", ["cross_task", "missing_id"])
def test_r2_task_membership_matches_prepared_population(strat_artifact, tok, model, strict, case):
    rows = [dict(row) for row in STRAT_RANK_ROWS]
    mc = next(row for row in rows if row["question_id"] == "mcq/0")
    if case == "cross_task":
        schema = next(row for row in rows if row["question_id"] == "schemaq/0")
        mc["question_id"], schema["question_id"] = schema["question_id"], mc["question_id"]
    else:
        mc["question_id"] = "mcq/missing"
    make_rank_sidecar(strat_artifact, "invalid", rows,
                      manifest=D.load_manifest(strat_artifact, "full"))
    with pytest.raises(EvaluatorError, match="task/question.*coverage"):
        evaluate(model, tok, (strat_artifact, "full"), device="cpu",
                 ranks="invalid", stratified_cap=4, strict=strict)


# Stratum tuples contain population, selected count, evaluated count, and correct count.
@pytest.mark.parametrize("strata,point,variance,estimable,reason", [
    ({"t": [(100, 2, 2, 2)]}, 1.0, 0.0, False, "zero empirical variance"),
    ({"t": [(100, 1, 1, 1)]}, 1.0, None, False, None),
    ({"t": [(2, 2, 2, 2)]}, 1.0, 0.0, True, None),
    ({"t": [(100, 2, 2, 2)], "u": [(100, 2, 2, 1)]}, 0.75, 0.06125, True, None),
    ({"t": [(50, 2, 2, 2), (50, 2, 2, 1)]}, 0.75, 0.06, True, None),
    ({"a": [(1, 1, 0, 0)], "b": [(1, 1, 1, 1)]}, 1.0, None, False, "selected question(s) skipped"),
])
def test_r2_uncertainty_validity(strata, point, variance, estimable, reason):
    from types import SimpleNamespace
    populations, counts, task_info = {}, {}, {}
    for task, entries in strata.items():
        populations[task] = {h: entry[0] for h, entry in enumerate(entries)}
        counts[task] = {h: dict(n_selected=selected, n_evaluated=evaluated,
                                n_correct=correct, n_skipped=selected - evaluated)
                        for h, (_, selected, evaluated, correct) in enumerate(entries)}
        task_info[task] = dict(kind="mc", N_t=sum(populations[task].values()), b_t=0.0)
    sidecar = SimpleNamespace(strata_sizes=populations,
                             task_sizes={task: info["N_t"] for task, info in task_info.items()})
    from flash_core_eval.sampling import _finalize_stratified_report

    report = _finalize_stratified_report(
        sidecar, counts, task_info, alpha=0.0,
        proto=dict(ranks_name="counts", ranks_path="memory", rank_content_sha256="counts", cap=2))
    assert report.c_alpha == pytest.approx(point)
    assert report.estimable == estimable
    if variance is None:
        assert math.isnan(report.var)
    else:
        assert report.var == pytest.approx(variance)
    if estimable:
        half = 1.959963984540054 * math.sqrt(variance)
        assert report.interval95 == pytest.approx((point - half, point + half))
    else:
        assert math.isnan(report.se) and report.interval95 is None
    if reason:
        assert any(reason in warning for warning in report.warnings)
    if "a" in strata:
        assert report.weights == {"b": 1.0}
    else:
        assert all(task.complete for task in report.per_task.values())


def test_multi_prefix_predictor_only_compares_with_independent_native(model, tok):
    from itertools import accumulate
    from flash_core_eval.data import PreparedData, PreparedDataset
    from flash_core_eval.layout import PackedTooWide, Row, _plan_multi_prefix

    rows = [
        Row("q0", 8, "mc", [1, 7, 8, 9, 10], 3, 5, 3, "t"),
        Row("q0", 3, "mc", [1, 7, 8, 11, 12], 3, 5, 3, "t"),
        Row("q1", 1, "mc", [1, 4, 5, 6], 2, 4, 0, "t"),
        Row("q1", 0, "mc", [1, 4, 7, 9], 2, 4, 0, "t"),
    ]
    data = PreparedData(token_ids=[tok for row in rows for tok in row.token_ids],
                        row_offsets=[0, *accumulate(row.length for row in rows)],
                        score_start=[r.score_start for r in rows], score_end=[r.score_end for r in rows],
                        question_ids=[r.question_id for r in rows], options=[r.option for r in rows],
                        gold=[r.gold for r in rows], cropped=[0] * len(rows), tasks=["t"] * len(rows),
                        kinds=["mc"] * len(rows))
    dataset = PreparedDataset(data, task_types={"t": "mc"})
    dataset.task_table = [{"task": "t", "type": "mc", "N_t": 2, "n_selected": 2, "random_baseline": .5}]
    batch, = _plan_multi_prefix(rows, max_rows=4, max_context=64, max_width=64)
    assert batch.segments.tolist() == [[0, 3, 0, -1], [3, 4, 3, 0], [4, 5, 3, 0],
                                      [5, 7, 0, -1], [7, 8, 2, 3], [8, 9, 2, 3]]
    options = dict(device="cpu", max_rows=4, max_seq_len=64, max_batch_tokens=64)
    adapter = ModelAdapter(model, tok, max_rows=4)
    for _ in range(2):
        reference = evaluate(adapter, tok, dataset, return_details=True, strategy="ordinary", attention_backend="native", **options)
        result = evaluate(adapter, tok, dataset, return_details=True, strategy="packed-multi", **options)
        assert reference.decisions == result.decisions
        with torch.no_grad():
            model.model.embed_tokens.weight[::2].add_(0.25)

    options.update(strategy="packed-multi", max_batch_tokens=5)
    plan = _plan(adapter, tok, dataset, **options)
    assert [step.input_ids.numel() for step in plan.forwards] == [5, 4]
    with pytest.raises(PackedTooWide):
        _plan(adapter, tok, dataset, omit_suffix=False, **options)


@pytest.mark.parametrize("strategy,backend", [("auto", "native"), ("ordinary", "torch"),
                                               ("packed-multi", "torch")])
def test_prepared_monitor_owns_plan_and_reads_live_weights(prepared, model, tok, monkeypatch, strategy, backend):
    adapter = ModelAdapter(model, tok, max_rows=2)
    opts = dict(device="cpu", strategy=strategy, attention_backend=backend)
    monitor = _plan(adapter, None, prepared, batch_size=2, **opts)
    expected = evaluate(model, tok, prepared, return_details=True, **dict(opts, strategy="combined" if strategy == "auto" else strategy,
                                                    max_rows=4 if strategy == "packed-multi" else 2))
    first = monitor.evaluate(return_details=True)
    assert first.decisions == expected.decisions and first.predictions == expected.predictions
    assert first.config == "cap16" and first.per_task == expected.per_task
    first.decisions.clear()
    first.predictions.clear()
    first.counts.questions_evaluated = -1
    prepared.token_ids.numpy()[:] = 0
    prepared.score_start.numpy()[:] = 0
    prepared.task_table[0].clear()
    prepared.question_ids.clear()
    tok.bos_token_id = 99
    del adapter

    def unexpected(*args, **kwargs):
        pytest.fail("re-read, replanned or recomputed the prepared input mapping")

    for name in ("_load_dataset", "_plan_batches", "_score_mapping"):
        monkeypatch.setattr(evaluator_mod, name, unexpected)
    model.train()
    model.lm_head.eval()
    second = monitor.evaluate(return_details=True)
    assert second == expected
    assert monitor.evaluate(return_details=False).per_task == expected.per_task
    with torch.no_grad():
        model.lm_head.weight.zero_()
    updated = monitor.evaluate(return_details=True)
    assert updated.predictions != second.predictions
    assert all(not any(tokens) for tokens in updated.predictions.values())
    assert all(winner in (-1, 0) for winner, _ in updated.decisions.values())
    assert monitor.evaluate(return_details=False).per_task == updated.per_task
    assert model.training and not model.lm_head.training
    model.config.vocab_size -= 1
    with pytest.raises(EvaluatorError, match="capabilities changed"):
        monitor.evaluate()


def test_prepared_monitor_fresh_geometry_and_input_limit(prepared, model, tok):
    strategies = ("combined", "packed-multi")
    for strategy in strategies:
        evaluate(model, tok, prepared, device="cpu", strategy=strategy)
    prepared.token_ids.numpy()[int(prepared.row_offsets[1]) + 1] += 1
    ordinary = evaluate(model, tok, prepared, return_details=True, device="cpu", strategy="ordinary", attention_backend="native",
                        max_rows=1)
    for strategy in strategies:
        direct = evaluate(model, tok, prepared, return_details=True, device="cpu", strategy=strategy)
        assert direct.decisions == ordinary.decisions
        assert direct.predictions == ordinary.predictions
    native = _plan(model, tok, prepared, device="cpu", batch_size=1)
    assert len(native.forwards) == prepared.n_rows and native.evaluate(return_details=True) == ordinary
    for b in (1, 2):
        monitor = _plan(model, tok, prepared, device="cpu", batch_size=b,
                        attention_backend="torch", strategy="packed-multi")
        assert monitor.evaluate(return_details=True) == ordinary


def test_prepared_monitor_stock_cap(tmp_path, tok):
    from dataset import build
    from test_dataset import write_d3_bundle

    root = tmp_path / "stock"
    bundle = build.load_bundle(write_d3_bundle(tmp_path / "input"))
    try:
        build.build_all(bundle, root, ["cap7", "cap64", "full"])
    finally:
        bundle.close()
    model = make_model(vocab=256, max_pos=258)
    seven = load_prepared(root, "cap7", tokenizer=tok)
    common = dict(device="cpu", batch_size=2)
    selected = _plan(model, tok, (root, "full"), max_per_task=7, **common).evaluate(return_details=True)
    retained = _plan(model, tok, seven, **common).evaluate(return_details=True)
    assert selected.config == retained.config == "cap7"
    assert selected.decisions == retained.decisions and selected.counts.questions_evaluated == 7 + 3 + 4
    for cap, config in [(64, "cap64"), (-1, "full")]:
        result = _plan(model, tok, root, max_per_task=cap, **common).evaluate(return_details=True)
        assert result.config == config and result.counts.questions_evaluated == 20 + 3 + 4
        other = load_prepared(root, config, tokenizer=tok)
        assert any(a.token_ids != b.token_ids for a, b in zip(seven.rows()[:7], other.rows()[:7]))
    with pytest.raises(EvaluatorError, match="--configs cap64"):
        _plan(model, tok, seven, max_per_task=64, **common)
    with pytest.raises(D.DataError, match="--configs cap9"):
        _plan(model, tok, root, max_per_task=9, **common)
    with pytest.raises(EvaluatorError, match="stratified"):
        _plan(model, tok, seven, max_per_task=7, ranks="x", stratified_cap=1, **common)
    for invalid in (False, 0, -2, 1.5):
        with pytest.raises(EvaluatorError, match="max_per_task"):
            _plan(model, tok, seven, max_per_task=invalid, **common)
        with pytest.raises(EvaluatorError, match="batch_size"):
            _plan(model, tok, seven, device="cpu", batch_size=invalid)


def test_prepared_monitor_keeps_stratification_private(strat_artifact, tok, model):
    options = dict(device="cpu", ranks="hand", stratified_cap=2, alpha=0.5)
    monitor = _plan(model, tok, (strat_artifact, "full"), **options)
    expected = evaluate(model, tok, (strat_artifact, "full"), return_details=True, **options)
    first = monitor.evaluate(return_details=True)
    first.stratified.per_task.clear()
    second = monitor.evaluate(return_details=True)
    assert second.stratified.per_task.keys() == expected.stratified.per_task.keys()
    assert second.subset_score == expected.subset_score and second.counts.questions_evaluated == 6
    counts = monitor.evaluate(return_details=False)
    assert counts.per_task == second.per_task and counts.weighted == expected.weighted
    assert counts.stratified.c_alpha == second.stratified.c_alpha
    assert counts.stratified.warnings == second.stratified.warnings
    assert counts.stratified.n_selected == second.stratified.n_selected


def test_prepared_monitor_backend_and_batch_limits(prepared, model, tok):
    from flash_core_eval.layout import PackedTooWide

    for name in ("fa4-mask", "fa4-sparse", "fa4-varlen-mask", "fa4-varlen-sparse"):
        with pytest.raises(UnsupportedBackendError, match="CUDA SM90"):
            _plan(model, tok, prepared, device="cpu", attention_backend=name, strict=False)
    for strategy in ("packed", "packed-multi"):
        monitor = _plan(model, tok, prepared, device="cpu", batch_size=1,
                        strategy=strategy, attention_backend="torch")
        result = monitor.evaluate(return_details=True)
        assert len(monitor.forwards) == result.counts.questions_evaluated == 4
    prepared.token_ids[int(prepared.row_offsets[1])] += 1
    with pytest.raises(PackedTooWide, match="3 inputs"):
        _plan(model, tok, prepared, device="cpu", batch_size=1,
              strategy="packed-multi", attention_backend="torch")


def test_prepared_monitor_releases_inputs(artifact, model, tmp_path):
    import gc
    import weakref
    tok = TinyTokenizer()
    dataset = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    references = weakref.ref(tok), weakref.ref(dataset)
    monitor = _plan(model, tok, dataset, device="cpu", batch_size=1, scoring="rank")
    del tok, dataset
    gc.collect()
    assert all(ref() is None for ref in references)
    result = monitor.evaluate(return_details=True)
    assert result.counts.questions_evaluated == 4


def test_seeded_task_order_is_independent_of_batches(big_prepared, model, tok):
    options = dict(device="cpu", seed=7)
    expected = ["mcq/4", "mcq/0", "mcq/3", "mcq/1", "mcq/2",
                "schemaq/0", "schemaq/1", "lmq/0", "lmq/1"]
    fresh = evaluate(model, tok, big_prepared, return_details=True, max_rows=2, **options)
    plan = FlashCoreEval(model, tok, batch_size=4)
    plan.prepare_eval(big_prepared, seed=7)
    for result in (fresh, plan.evaluate(return_details=True)):
        assert list(result.decisions) == expected
        assert result.subset_score == fresh.subset_score


def test_backend_projection_eligibility(model, tok, monkeypatch):
    adapter = ModelAdapter(model, tok)
    assert adapter.supports_linear_projection()
    monkeypatch.setattr(adapter.backend, "supports_linear_projection", lambda model: False, raising=False)
    assert not adapter.supports_linear_projection()
    monkeypatch.setattr(adapter.backend, "supports_linear_projection", lambda model: True)
    with model.lm_head.register_forward_hook(lambda *args: None):
        assert not adapter.supports_linear_projection()


def test_live_head_replacement_and_adaptation(prepared, model, tok, monkeypatch):
    options = dict(device="cpu", strategy="ordinary", attention_backend="native")
    plan = _plan(model, tok, prepared, **options)
    original = model.lm_head.weight
    baseline = plan.evaluate(return_details=True)
    model.lm_head.weight = torch.nn.Parameter(-original.detach())
    changed = plan.evaluate(return_details=True)
    assert changed.decisions != baseline.decisions
    assert changed.decisions == evaluate(model, tok, prepared, return_details=True, **options).decisions
    model.lm_head.weight = original
    with monkeypatch.context() as patch:
        linear = model.lm_head.forward
        patch.setattr(model.lm_head, "forward", lambda hidden: -linear(hidden))
        adapted = plan.evaluate(return_details=True)
        assert adapted.decisions == changed.decisions
        assert adapted.subset_score == stock_reference(model, tok, prepared)[2]
        with pytest.raises(EvaluatorError, match="adapted heads"):
            _plan(model, tok, prepared, scoring="rank", **options)
    monkeypatch.setattr(evaluator_mod, "_bind_scoring", lambda *a: pytest.fail("repeated backend probe"))
    assert plan.evaluate(return_details=True).decisions == baseline.decisions


def test_single_pass_reuses_native_reference(prepared, model, tok, monkeypatch):
    from benchmarks import run

    adapter = ModelAdapter(model, tok)
    calls = []
    native = run.native_reference
    evaluate = FlashCoreEval.evaluate

    def observe(fn, *args, **kwargs):
        result = fn(*args, **kwargs)
        calls.append((fn.__name__, len(result.decisions)))
        return result

    monkeypatch.setattr(run, "native_reference", lambda *a, **k: observe(native, *a, **k))
    monkeypatch.setattr(FlashCoreEval, "evaluate", lambda *a, **k: observe(evaluate, *a, **k))
    reference, _ = run.single_pass(adapter, prepared, "native", checkpoint="tiny")
    _, report = run.single_pass(adapter, prepared, "flash", checkpoint="tiny", batch_size=4, reference=reference)
    assert calls == [("native_reference", 3), ("native_reference", 4), ("evaluate", 3), ("evaluate", 4)]
    assert report["decisions"] == reference.decisions
    assert report["drift"]["aggregate"]["signed_drift"] == 0
    with pytest.raises(ValueError, match="native reference"):
        run.single_pass(adapter, prepared, "flash", checkpoint="other", reference=reference)
    prepared.token_ids[1] += 1
    with pytest.raises(ValueError, match="native reference"):
        run.single_pass(adapter, prepared, "flash", checkpoint="tiny", reference=reference)


@pytest.mark.parametrize("choices", [["Q0? ", "Q0? AB"], ["Q0? A", "Q0? " + "B" * 64]],
                         ids=["empty-gold", "lost-predictor"])
def test_single_pass_keeps_intact_crops_and_excludes_whole_questions(tmp_path, model, tok, choices):
    from benchmarks import run

    rows = tiny_rows()
    rows[0].update(choices=choices, gold=0)
    rows[-1].update(prompt="P" * 80, full="P" * 80 + " ans")
    root = make_artifact(tmp_path / "data", "cap16", 16, rows, TINY_TASKS)
    data = load_prepared(root, "cap16", tokenizer=tok, max_context=64)
    adapter = ModelAdapter(model, tok)
    source = data.content_digest()
    ref, native = run.single_pass(adapter, data, "native", checkpoint="tiny")
    result, report = run.single_pass(adapter, data, "flash", checkpoint="tiny", batch_size=4, reference=ref)
    assert data.content_digest() == report["source_workload"] == source
    assert report["workload"] == native["workload"] != source
    assert report["excluded_question_ids"] == ["mcq/0"]
    assert report["cropped_rows"] == [["lmq/0", 0]]
    assert set(result.decisions) == set(ref.decisions) == {"mcq/1", "schemaq/0", "lmq/0"}
    assert result.predictions["lmq/0"] == ref.predictions["lmq/0"]
    assert len(ref.predictions["lmq/0"]) == len(" ans")
    with pytest.raises(ValueError, match="coverage"):
        run.check_execution(result, {}, ref)
    with pytest.raises(ValueError, match="preparation context"):
        run.single_pass(ModelAdapter(make_model(max_pos=128), tok), data, "native", checkpoint="other")


def test_nanochat_stock(model, tok):
    pytest.importorskip("nanochat.core_eval")
    from benchmarks.external import nanochat

    adapter = ModelAdapter(model, tok)
    item = dict(query="Q?", choices=["A", "B"], gold=0)
    meta = dict(task_type="multiple_choice", continuation_delimiter=" ", num_fewshot=0)
    with torch.no_grad():
        model.lm_head.weight.zero_()
    assert nanochat.stock(adapter, [item], meta) == 1


@pytest.mark.parametrize("provider,package", [("nanochat", "nanochat.core_eval"), ("dclm", "llmfoundry.eval.metrics.nlp"),
    ("harness", "lm_eval.models.huggingface"), ("lighteval", "lighteval.models.transformers.transformers_model")])
def test_fixed_replay(prepared, model, tok, provider, package):
    import importlib
    from benchmarks import external
    from benchmarks.run import check_execution
    from benchmarks.reference import native_reference
    from benchmarks.metrics import compare

    # LightEval disables gradients at import as well as in from_model.
    with torch.no_grad():
        pytest.importorskip(package)
    if provider in ("harness", "lighteval"):
        from tokenizers import Tokenizer, models
        backend = Tokenizer(models.WordLevel({str(i): i for i in range(128)}, unk_token="3"))
        tok = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="1", eos_token="2", pad_token="0")
    adapter = ModelAdapter(model, tok)
    module = importlib.import_module("benchmarks.external." + provider)
    original = model.lm_head.weight.detach().clone()
    model.train()
    model.lm_head.eval()
    cache = model.config.use_cache
    flags = [(id(p), p.requires_grad) for p in model.parameters()]
    replay = external.prepare(adapter, prepared, module, audit=True)
    timed = external.prepare(adapter, prepared, module)
    if provider == "harness":
        from types import SimpleNamespace
        # A shorter continuation sharing the longest one's predictors would
        # gather the wrong likelihood slice in the pinned native cache.
        rows = [SimpleNamespace(kind="lm", token_ids=ids, score_start=start, score_end=4)
                for ids, start in [((1, 4, 5, 6), 3), ((1, 4, 3, 0), 2), ((1, 4, 5, 2), 1)]]
        with pytest.raises(ValueError, match="unequal continuation"):
            external._likelihood(adapter, [rows], module, 64, 4, True, {})
    answers = []
    for weights in (original, torch.zeros_like(original), original):
        with torch.no_grad():
            model.lm_head.weight.copy_(weights)
        result = replay()
        repeat = timed()
        check_execution(repeat, {"engine": provider}, result)
        if provider != "nanochat":
            assert not repeat.predictions
        if provider in ("harness", "lighteval"):
            assert result.predictions and sum(len(a.event_nlls) for a in result.audit) == sum(
                row.score_end - row.score_start for row in prepared.rows())
        assert model.training and not model.lm_head.training and model.config.use_cache == cache
        assert torch.is_grad_enabled()
        answers.append(repeat.decisions)
        report = compare(native_reference(adapter, prepared, audit=True), result)
        assert not report["structural_failures"]
        assert not report["winner_flips"]["n"]
        assert not report["lm_disagreement"]["token_disagreements"]
        assert report["token_nll"]["maximum_absolute"] <= 0.001
    assert answers[0] != answers[1] != answers[2]
    assert flags == [(id(p), p.requires_grad) for p in model.parameters()]


def _tiny_native_probes(monkeypatch, package):
    """Check the pinned provider's starting size before running a small CPU forward."""
    provider = pytest.importorskip(package)
    find = provider.find_executable_batch_size

    def check_start(*, starting_batch_size):
        assert starting_batch_size == (64 if package.startswith("lm_eval.") else 512)
        return find(starting_batch_size=4)

    monkeypatch.setattr(provider, "find_executable_batch_size", check_start)


def test_single_pass_native_batching(prepared, model, tok, monkeypatch):
    from benchmarks import run
    from tokenizers import Tokenizer, models

    with torch.no_grad():
        pytest.importorskip("nanochat.core_eval")
        _tiny_native_probes(monkeypatch, "lm_eval.models.huggingface")
        _tiny_native_probes(monkeypatch, "lighteval.models.transformers.transformers_model")
    monkeypatch.setattr(run, "native_reference", lambda *a, **k: pytest.fail("extra reference pass"))
    ref, baseline = run.single_pass(ModelAdapter(model, tok), prepared, "nanochat", checkpoint="tiny")
    assert ref.audit is None and "drift" not in baseline
    backend = Tokenizer(models.WordLevel({str(i): i for i in range(128)}, unk_token="3"))
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="1", eos_token="2")
    for engine, limit in (("flash", 4), ("harness", "auto:4"), ("lighteval", "auto")):
        adapter = ModelAdapter(model, tok if engine == "flash" else tokenizer)
        _, report = run.single_pass(adapter, prepared, engine, checkpoint="tiny", batch_size=limit, reference=ref)
        assert report["reference_engine"] == "nanochat"
        assert report["decisions"] == baseline["decisions"]
        assert report["drift"]["aggregate"]["signed_drift"] == 0
        if engine != "flash":
            assert 0 < report["probe_seconds"] < report["seconds"]
            probes = report["probe"]["history"]
            if engine == "harness":
                assert probes[0]["width"] > probes[-1]["width"]
            else:
                assert len(probes) == 1 and all(n == 1 for n, _ in report["input_shapes"])
            assert sum(n for n, _ in report["input_shapes"]) == (6 if engine == "harness" else 8)
            assert all(p["start"] == report["probe"]["default_start"] for p in probes)


@pytest.mark.parametrize("engine,package", [("harness", "lm_eval.models.huggingface"),
        ("lighteval", "lighteval.models.transformers.transformers_model")])
def test_native_likelihood_batches(engine, package, model, tok, tmp_path, monkeypatch):
    import importlib
    import json
    from tokenizers import Tokenizer, models
    from benchmarks import external, run

    with torch.no_grad():
        _tiny_native_probes(monkeypatch, package)
    provider = importlib.import_module("benchmarks.external." + engine)
    # Four rows total respects the laptop limit even for the release B8 configuration.
    art = make_artifact(tmp_path/"four", "full", None, tiny_rows()[::3], TINY_TASKS[::2])
    panel = load_prepared(art, "full", tokenizer=tok, cache_dir=tmp_path/"cache")
    tokenizer = Tokenizer(models.WordLevel({str(i): i for i in range(128)}, unk_token="3"))
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=tokenizer, bos_token="1", eos_token="2")
    # LightEval rounds four one-choice documents to one (ties to even).
    cells = [dict(engine=engine, batch_size=size) for size in (4 if engine == "lighteval" else 1, 8, "auto")]
    cells[1]["attn_implementation"] = "sdpa"
    events = []
    def persist(event):
        events.append(json.loads(json.dumps(event, allow_nan=False)))
    def reload(cache):
        return panel
    reload.root = tmp_path
    single, fixed, auto = run.benchmark(model, tokenizer, panel, cells, repeats=1, warmups=1,
                                        progress=persist, reload=reload)
    assert all(r["status"] == "complete" for r in (single, fixed, auto))
    assert [e["probe"]["selected"] for e in events if e["stage"] == "sample" and e["cell"] == 3] == [4]*4
    assert single["counts"]["max_width"] > 0 and all(n == 1 for n,_,_ in single["batch_shapes"][0])
    expected = 2 if engine == "harness" else 4
    assert fixed["counts"]["rows"] == expected and fixed["forwards"] == 1
    assert fixed["batch_shapes"][0][0][:2] == (expected, 2)
    assert auto["probe_shapes"] and auto["probe"]["start"] == auto["probe"]["default_start"]
    assert not single["probe_shapes"] and not fixed["probe_shapes"]
    assert fixed["native_attention"]["calls_including_probes"] == model.config.num_hidden_layers
    from benchmarks.profile import profile
    plan = run._resolve(cells[1], panel, {})(ModelAdapter(model, tokenizer), panel)
    ops = profile(plan, torch.device("cpu"), plan)["operators"]
    assert ops["aten::_log_softmax"]["calls"] == fixed["forwards"]
    assert ops["aten::argmax"]["calls"] == expected
    if engine == "lighteval":
        assert auto["input_shapes"] == single["input_shapes"]
        plan = run._resolve(cells[2], panel, {})(ModelAdapter(model, tokenizer), panel)
        probe = profile(plan, torch.device("cpu"), plan)["probe_events"]
        assert {"lighteval.model", "lighteval.fp32", "aten::log_softmax"} <= {e["name"] for e in probe}
    for cell in (single, fixed, auto):
        assert cell["drift"]["qualified"]
        assert list(cell["audit"]) == ["mcq/0", "lmq/0"]
        assert len(cell["audit"]["mcq/0"]["rows"]) == 3
    study = run.expand(ROOT / "benchmarks/configs/native_softmax.toml")
    native = next(c for c in study if c["engine"] == engine)
    cell = dict(native, questions=2, max_seq_len=64)
    default = {k: v for k, v in cell.items() if k != "softmax_dtype"}
    fp32, bf16 = run.benchmark(make_model().bfloat16(), tokenizer, panel, [default, cell], repeats=1, warmups=0)
    assert fp32["effective"]["normalization"]["log_softmax"] == "torch.float32"
    assert bf16["effective"]["normalization"] == dict(logits="torch.bfloat16", log_softmax="torch.bfloat16",
                                                     autocast=False)
    assert fp32["workload"] == bf16["workload"] and fp32["input_shapes"] == bf16["input_shapes"]
    assert bf16["drift"]["comparison"]["coverage"]["paired_questions"] == 2
    assert bf16["sizing"]["fp32_diagnostic"]["loss_failures"] > 0

    bind = provider.bind
    def corrupted_input(adapter, context, limit, requests, observe, probe, softmax_dtype):
        def corrupt(ids, logits, pad):
            changed = ids.clone()
            changed[0, 0] += 1
            observe(changed, logits, pad)
        return bind(adapter, context, limit, requests, corrupt if observe else None, probe, softmax_dtype)
    monkeypatch.setattr(provider, "bind", corrupted_input)
    with pytest.raises(ValueError, match="changed an input"):
        run.benchmark(model, tokenizer, panel, cells[:1], repeats=1, warmups=0)

    def reversed_responses(*args):
        score = bind(*args)
        return lambda: score()[::-1]
    monkeypatch.setattr(provider, "bind", reversed_responses)
    with pytest.raises(ValueError, match="disagree"):
        external.prepare(ModelAdapter(model, tokenizer), panel, provider, max_rows=8, audit=True)()


def test_benchmark_nanochat_anchor(prepared, model, tok, monkeypatch):
    from contextlib import nullcontext
    from benchmarks import run

    pytest.importorskip("nanochat.core_eval")
    # Exercise selection with real grouped CPU scores, without requiring FA4.
    model.set_attn_implementation("sdpa")
    monkeypatch.setattr(run, "_configured_model", lambda adapter, cell: nullcontext(adapter))
    sdpa = dict(engine="nanochat", batch_size=4)
    fa4 = dict(sdpa, attn_implementation="flash_attention_4")
    for cells in ([fa4, sdpa], [dict(sdpa, attn_implementation="sdpa"), fa4]):
        records = run.benchmark(model, tok, prepared, cells, repeats=1, warmups=0)
        assert [r["options"] for r in records if "vs_nanochat" in r] == [fa4]
        control = next(r for r in records if "vs_nanochat" not in r)
        for r in records:
            assert r["nanochat_baseline_cell"] == control["cell"] and r["nanochat_output_match"]
            assert r["fresh"]["speedup_vs_nanochat"] == control["fresh"]["seconds"] / r["fresh"]["seconds"]

    split, = run.benchmark(model, tok, prepared, [dict(sdpa, batch_size=1)], repeats=1, warmups=0)
    assert "split" in split["nanochat_unavailable"]
    events = []
    resolve = run._resolve

    def fail_after_audit(cell, *args, **kwargs):
        prepare = resolve(cell, *args, **kwargs)
        def run_cell(*args, **kwargs):
            if cell == sdpa and any(e["stage"] == "audit" for e in events):
                raise ValueError("failed SDPA preparation")
            return prepare(*args, **kwargs)
        return run_cell

    monkeypatch.setattr(run, "_resolve", fail_after_audit)
    failed, competitor, other = run.benchmark(model, tok, prepared, [sdpa, fa4, {}],
                                              repeats=1, warmups=0, progress=events.append)
    assert failed["status"] == "incomplete" and "drift" in failed
    assert not any(e["stage"] == "nanochat" for e in events)
    for r in (competitor, other):
        assert r["status"] == "complete" and "drift" in r and "vs_nanochat" not in r


def test_native_attention_control(prepared, model, tok):
    from benchmarks.run import benchmark

    model.set_attn_implementation("eager")
    cell = dict(strategy="ordinary", attention_backend="native", attn_implementation="sdpa", batch_size=4)
    record, = benchmark(model, tok, prepared, [cell], repeats=1, warmups=0)
    assert model.config._attn_implementation == "eager"
    assert record["native_attention"]["calls_including_probes"] == model.config.num_hidden_layers * record["forwards"]
    assert sum(n*w for n,w in record["input_shapes"]) == record["physical"]
    assert record["padding_tokens"] == record["physical"] - record["logical"] > 0
    assert record["work_source"] == "untimed qualification"
    with pytest.raises(ValueError):
        benchmark(model, tok, prepared, [dict(cell, batch_size=0)])
    assert model.config._attn_implementation == "eager"


def test_comparison_grid_and_full_forwards(big_prepared, model, tok, tmp_path):
    from benchmarks.run import benchmark, expand

    config = tmp_path / "comparison.toml"
    config.write_text("""[defaults]
seed = 7
strategy = "ordinary"
attention_backend = "native"
[[experiments]]
grid.batch_size = [1, 4]
[[experiments]]
strategy = "combined"
max_questions_per_forward = 4
scoring_backend = { candidate = "torch", greedy = "torch" }
""")
    cells = expand(config)
    assert len(cells) == 3 and cells == expand(config)
    records = benchmark(model, tok, big_prepared, cells, repeats=1, warmups=0, profile=True)
    assert all(r["profile"]["operators"]["core.output"]["calls"] > 0 for r in records)
    assert len({r["workload"] for r in records}) == 1
    assert {r["questions"] for r in records} == {9}
    assert records[2]["scoring"]["operations"] == dict.fromkeys(("candidate", "conditional", "greedy"), "torch")
    assert records[0]["batch_comparable"] and not records[2]["batch_comparable"]
    for row in records:
        for mode in ("fresh", "reused"):
            assert row[mode]["questions_s"] == 9 / row[mode]["seconds"]


def test_benchmark_keeps_numerical_disagreement_in_audit(prepared, model, tok, monkeypatch, tmp_path):
    from benchmarks import run

    # Change the scored weights after the independent native diagnostic.
    original = run.native_reference

    @torch.no_grad()
    def before_update(*args, **kwargs):
        result = original(*args, **kwargs)
        model.lm_head.weight.zero_()
        return result

    monkeypatch.setattr(run, "native_reference", before_update)
    def reload(cache):
        return prepared
    reload.root = tmp_path
    cells = [dict(strategy="combined", scoring="auto", batch_size=4)]
    record, = run.benchmark(model, tok, prepared, cells, repeats=2, warmups=1, reload=reload)
    assert not record["drift"]["qualified"]
    assert record["audit"]["lmq/0"]["score_source"] == "diagnostic LM projection"
    assert record["audit"]["mcq/0"]["score_source"] == "observed"
    report = record["drift"]["comparison"]
    assert report["lm_disagreement"]["token_disagreements"] and report["winner_flips"]["n"]
    assert report["decisions"]["changed"] and report["core"]["absolute_drift"]
    assert set(record["reference"]["audit"]) == set(record["audit"]) == set(prepared.question_ids)
    assert len(record["fresh"]["samples_s"]) == len(record["reused"]["samples_s"]) == 2
    assert record["counts"]["forwards"] == record["forwards"]
    assert record["geometry_sha256"] and record["warm_cache_to_result_s"] > 0


@pytest.mark.parametrize("failure", ["greedy", "coverage", "aggregate coverage", "nonfinite"])
def test_benchmark_persists_partial_pairs_and_continues(prepared, model, tok, monkeypatch, tmp_path, failure):
    import json
    from benchmarks import run

    original = run._run
    calls = 0
    def unstable(plan, **kwargs):
        nonlocal calls
        calls += 1
        result = original(plan, **kwargs)
        if calls == 6:  # Both valid cells audited, first measured reuse fails.
            if failure == "greedy":
                result.predictions.clear()
            elif failure == "coverage":
                result.decisions.popitem()
            elif failure == "aggregate coverage":
                result.counts.questions_evaluated -= 1
            else:
                result.subset_score = float("nan")
        return result

    monkeypatch.setattr(run, "_run", unstable)
    path = tmp_path / "progress.jsonl"
    cells = [dict(batch_size=b, strategy="ordinary", return_details=True) for b in (0, 2, 4)]
    with path.open("x", buffering=1) as stream:
        def persist(event):
            print(json.dumps(event, allow_nan=False), file=stream)
        invalid, partial, valid = run.benchmark(model, tok, prepared, cells, repeats=2, warmups=0, progress=persist)
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert events[0]["reference"]["audit"].keys() == valid["audit"].keys()
    assert invalid["failure"]["stage"] == "preparation"
    assert partial["failure"]["stage"] == "measured 0 reused"
    assert failure in partial["failure"]["reason"]
    assert invalid["status"] == partial["status"] == "incomplete"
    assert "fresh" not in partial and len(partial["samples"]["fresh"]) == 1
    assert valid["status"] == "complete" and len(valid["reused"]["samples_s"]) == 2
    assert [e["cell"] for e in events if e["stage"] == "failure"] == [1, 2]
    saved = {e["stage"]:e for e in events if e.get("cell") == 2}
    assert saved["configuration"]["options"] == cells[1]
    assert saved["first"]["first_s"] == partial["first_s"]
    assert saved["prepared"]["preparation_s"] == partial["preparation_s"]
    assert saved["audit"]["audit"].keys() == partial["audit"].keys()
    assert saved["comparison"]["drift"]["qualified"] == partial["drift"]["qualified"]
    assert saved["sample"]["seconds"] == partial["samples"]["fresh"][0]
    rejected = saved["failure"]["failure"]["unverified"]
    assert rejected["seconds"] > 0 and rejected["shapes"]
    assert calls == 10  # Failed cells are never retried.


def test_benchmark_geometry_failure_keeps_audit(prepared, model, tok, monkeypatch):
    from benchmarks import run

    resolve = run._resolve
    def different_layout(cell, *args, **kwargs):
        first = resolve(cell, *args, **kwargs)
        changed = resolve(dict(cell, batch_size=1), *args, **kwargs)
        return lambda adapter, dataset, audit=False: (changed if audit else first)(adapter, dataset)

    monkeypatch.setattr(run, "_resolve", different_layout)
    events = []
    row, = run.benchmark(model, tok, prepared, [dict(strategy="ordinary", batch_size=4)], progress=events.append)
    assert row["status"] == "incomplete" and "fresh" not in row
    assert events[-2]["stage"] == "comparison" and events[-2]["drift"] == row["drift"]
    changed = events[-1]["failure"]["unverified"]
    assert changed["first"] != changed["audit"]


def test_invalid_audit_survives_strict_json_without_qualification(prepared, model, tok, monkeypatch):
    import json
    from benchmarks import run

    original = run.production_audit
    def invalid(*args):
        result = original(*args)
        result.audit[0].option_scores[0] = float("nan")
        return result

    monkeypatch.setattr(run, "production_audit", invalid)
    events = []
    row, = run.benchmark(model, tok, prepared, [dict(batch_size=4)], progress=events.append)
    assert events[-2]["stage"] == "audit" and "drift" not in row
    assert "nonfinite" in events[-1]["failure"]["reason"]
    assert '"nan"' in json.dumps(events, allow_nan=False)


def test_benchmark_fatal_failure_preserves_evidence_and_stops(prepared, model, tok, monkeypatch):
    from benchmarks import run

    def broken(plan):
        raise RuntimeError("device fault")

    monkeypatch.setattr(run, "_run", broken)
    events = []
    with pytest.raises(RuntimeError, match="device fault"):
        run.benchmark(model, tok, prepared, [dict(batch_size=1), dict(batch_size=2)], progress=events.append)
    assert [e["stage"] for e in events] == ["reference", "configuration", "prepared", "failure"]
    assert events[-1]["failure"]["stage"] == "first"


def test_benchmark_checks_execution_independently(prepared, model, tok):
    from benchmarks import run

    adapter = ModelAdapter(model, tok)
    cell = dict(strategy="packed-multi", attention_backend="torch", routing="by_question_type",
                scoring="auto", max_predictor_states=2)
    observer = run.Observation(adapter, cell)
    with run.observe(observer.preparation):
        plan = run._resolve(cell, prepared, {})(adapter, prepared)
    observer.evaluate(plan, run._run)
    rows = {(r.question_id, r.option): r for r in prepared.rows()}
    evidence = observer.flash_evidence(plan, rows)
    assert set(evidence["attention"]["routes"]) == {"native", "torch"}
    assert set(evidence["scoring"]["events"]) == {"candidate", "conditional", "greedy"}
    observer.calls["candidate_projection"] = 0
    with pytest.raises(ValueError, match="candidate-only"):
        observer.flash_evidence(plan, rows)
    observer.calls["conditional", "torch"] -= 1
    with pytest.raises(ValueError, match="conditional scoring"):
        observer.flash_evidence(plan, rows)
    observer.shapes.pop()
    with pytest.raises(ValueError, match="missing Transformer"):
        observer.flash_evidence(plan, rows)

    observer.kernels.update(sparse=[["flash_fwd"], ["flash_fwd"]], varlen=[["other"]])
    assert observer.require_kernels("sparse", ("flash_fwd",), 2) == 2
    with pytest.raises(ValueError, match="incomplete CUDA"):
        observer.require_kernels("varlen", ("flash_fwd",))


@pytest.mark.parametrize("grouped", [True, False])
def test_benchmark_synthetic_likelihood_observation(grouped, tmp_path, model, tok, monkeypatch):
    from types import SimpleNamespace
    from benchmarks import run

    art = make_artifact(tmp_path/"choices", "full", None, tiny_rows()[:1], TINY_TASKS[:1])
    panel = load_prepared(art, "full", tokenizer=tok, cache_dir=tmp_path/"cache")
    observations = []

    def bind(adapter, context, limit, requests, observe, probe, softmax_dtype):
        def score():
            observations.append(observe is not None)
            inputs = [p if grouped else p+t for p,t in requests]
            ids = torch.tensor(inputs[:1] if grouped else inputs)
            if observe:
                observe(ids, None, 0)
            model(ids, use_cache=False)
            probe["selected"] = 4
            logits = model(ids, use_cache=False).logits
            if observe:
                observe(ids, logits, 0)
            scores = logits[:, -1 if grouped else -2].log_softmax(-1)
            return [(float(row[t[0]]), int(row.argmax()) == t[0])
                    for row, (_, t) in zip(scores.expand(len(requests), -1), requests)]
        return score

    provider = SimpleNamespace(OMIT_LAST=grouped, bind=bind, REVISION="synthetic")
    monkeypatch.setattr(run, "import_module", lambda _: provider)
    cell = dict(engine="harness" if grouped else "lighteval", batch_size="auto")
    record, = run.benchmark(model, tok, panel, [cell], repeats=1, warmups=0)
    assert observations == [False, True, True, False, False]
    assert record["transformer_forwards"] == 2 and record["probe_forwards"] == 1
    assert record["counts"]["rows"] == (1 if grouped else 3)
    assert record["estimated_linear_flops"]["probe"] > 0
    assert record["drift"]["qualified"]


def test_benchmark_lifecycle_grid(prepared, model, tok, monkeypatch):
    from benchmarks import run

    cells = run._expand({"experiments": [{"grid": {"lifecycle": ["fresh", "reused", "both"]}}, {}]})
    events, evaluations = [], []
    original = run._run

    def execute(plan, **kwargs):
        if events and events[-1]["stage"] in ("comparison", "sample"):
            evaluations.append(plan)
        return original(plan, **kwargs)

    monkeypatch.setattr(run, "_run", execute)
    records = run.benchmark(model, tok, prepared, cells, repeats=2, warmups=0, progress=events.append)
    samples = [(e["cell"], e["mode"]) for e in events if e["stage"] == "sample"]
    assert samples == [(1, "fresh"), (2, "reused"), (3, "fresh"), (3, "reused"), (4, "fresh"), (4, "reused"),
                       (4, "fresh"), (4, "reused"), (3, "fresh"), (3, "reused"), (2, "reused"), (1, "fresh")]
    assert evaluations[0] is not evaluations[-1] and evaluations[1] is evaluations[-2]
    assert evaluations[2] is evaluations[3] and evaluations[2] is not evaluations[8]
    assert "reused" not in records[0] and "fresh" not in records[1]
    assert ["paired_speedup" in r for r in records] == [False, False, True, True]
    before = evaluations[1].evaluate(return_details=True)
    with torch.no_grad():
        model.lm_head.weight.zero_()
    assert before.predictions != evaluations[1].evaluate(return_details=True).predictions


def test_benchmark_public_defaults(prepared, model, tok):
    from pathlib import Path
    from benchmarks import run

    public, = run.expand(Path(run.__file__).parent / "configs/public.toml")
    assert public == {"batch_size": 4, "scoring": "auto"}
    adapter = ModelAdapter(model, tok)
    direct = run.FlashCoreEval(adapter, batch_size=4).prepare_eval(prepared)
    historical, default, detailed, packed = run.benchmark(model, tok, prepared, [
        {}, public, dict(public, return_details=True),
        dict(strategy="packed-multi", attention_backend="torch", scoring="rank")],
        repeats=1, warmups=0, peak_tflops=989.5)
    assert default["options"] == public
    assert detailed["reused"]["materialization"]["aggregate_cell"] == default["cell"]
    assert default["result_materialization"] == "aggregate"
    assert detailed["result_materialization"] == default["historical_result_materialization"]
    assert default["geometry_sha256"] == (run.signature(direct),)
    assert {q: (a["winner"], a["correct"]) for q,a in default["audit"].items()} == direct.evaluate(return_details=True).decisions
    assert [(r["effective"]["batch_size"], r["effective"]["scoring"]) for r in (historical, default, packed)] == [
        (4, "exact"), (4, "auto"), (4, "rank")]
    assert historical["counts"]["candidate_dots"] == 0 < default["counts"]["candidate_dots"]
    assert packed["counts"]["unique_tokens"] < packed["logical"]
    assert packed["fresh"]["physical_mfu"] > 0
    assert packed["transformer_forwards"] == len(packed["input_shapes"])


def test_benchmark_reports_actual_batches_for_each_policy(prepared, model, tok):
    from benchmarks.run import benchmark

    cells = [dict(strategy="ordinary", attention_backend="native", batch_size=size)
             for size in (4, {"default": 4})]
    cells.append(dict(cells[1], max_questions_per_forward=1))
    fixed, uniform, questions = benchmark(model, tok, prepared, cells, repeats=1, warmups=0)
    assert fixed["batch_shapes"] == uniform["batch_shapes"]
    assert fixed["batch_shapes"] == (((4, 1, 24), (4, 2, 40)),)
    for record in (fixed, uniform):
        assert record["full_forwards"] == 2 and record["batch_comparable"] is True
    assert questions["full_forwards"] == 4 and questions["batch_comparable"] is True
    assert len({r["workload"] for r in (fixed, uniform, questions)}) == 1


def test_benchmark_rejects_changed_preparation_before_reporting(prepared, model, tok, monkeypatch):
    from benchmarks import run

    resolve = run._resolve
    events = []
    def different_layout(cell, *args, **kwargs):
        first = resolve(cell, *args, **kwargs)
        changed = resolve(dict(cell, batch_size=1), *args, **kwargs)
        def prepare(adapter, dataset, audit=False):
            if any(e["stage"] == "comparison" for e in events):
                return changed(adapter, dataset)
            return first(adapter, dataset)
        return prepare

    monkeypatch.setattr(run, "_resolve", different_layout)
    cell = dict(strategy="ordinary", attention_backend="native", batch_size=4)
    record, = run.benchmark(model, tok, prepared, [cell], repeats=1, warmups=0, progress=events.append)
    assert record["failure"]["stage"] == "measured 0 fresh"
    assert "membership or positions" in record["failure"]["reason"]
    assert "fresh" not in record


def test_benchmark_cuda_workspace_excludes_live_and_split_bytes(monkeypatch):
    from benchmarks.external import cuda_workspace

    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (100, 400))
    stats = {"reserved_bytes.all.current": 260, "allocated_bytes.all.current": 120,
             "active_bytes.all.current": 140, "inactive_split_bytes.all.current": 40}
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda d: stats)
    memory = cuda_workspace(device)
    assert memory["free_bytes"] + memory["cached_bytes"] == 180


def test_benchmark_task_limits_across_ranks():
    from benchmarks.run import _batch_report

    tasks = ("hellaswag", "arc_easy")
    rank = ((4, 2, 32), (4, 2, 48))
    shapes = (rank, (rank[0], (2, 2, 24)))
    uniform = {"hellaswag": 4, "arc-easy": 4, "default": 8}
    fixed = _batch_report(dict(batch_size=uniform), tasks, shapes)
    assert fixed == _batch_report(dict(batch_size=4), tasks, shapes)
    assert fixed["full_forwards"] == 1 and fixed["batch_comparable"] is False
    for sizes in ({"hellaswag": 4, "arc-easy": 2}, {"hellaswag": 4}):
        report = _batch_report(dict(batch_size=sizes), tasks, shapes)
        assert report["batch_shapes"] == shapes
        assert report["full_forwards"] is None and report["batch_comparable"] is None
        by_question = _batch_report(dict(batch_size=sizes, max_questions_per_forward=2), tasks, shapes)
        assert by_question["full_forwards"] == 2 and by_question["batch_comparable"] is True


@pytest.mark.parametrize("strategy", ["ordinary", "packed"])
def test_shape_matched_bf16_control(prepared, model, tok, strategy):
    from benchmarks.run import benchmark

    records = benchmark(model.bfloat16(), tok, prepared,
                        [dict(strategy=strategy, attention_backend="torch")], repeats=1, warmups=0)
    assert records[0]["drift"]["max_loss_or_margin"] <= 1e-3


def test_independent_paths_and_limits(prepared, model, tok):
    options = dict(device="cpu", strategy="packed-multi", attention_backend="torch",
                   max_rows=4, max_questions_per_forward=1)
    reference = stock_reference(model, tok, prepared)[0]
    for share in (False, True):
        for omit in (False, True):
            plan = _plan(model, tok, prepared, share_prefix=share, omit_suffix=omit, **options)
            result = plan.evaluate(return_details=True)
            assert len(plan.forwards) == len(reference)
            assert result.decisions == {q: (r[4], r[3]) for q, r in reference.items()}
            assert any((f.segments[:, 2] > 0).any() for f in plan.forwards) == share
    for name in ("fa3-varlen", "fa4-varlen", "direct-fa3"):
        with pytest.raises(UnsupportedBackendError, match="SM90"):
            _plan(model, tok, prepared, device="cpu", attention_backend=name)


def test_bounded_projection_preserves_targets(prepared, model, tok, monkeypatch):
    from flash_core_eval.scoring import NativeHead

    original = NativeHead.project
    widths = []

    def observe(head, hidden, rows=None):
        widths.append(len(hidden))
        return original(head, hidden, rows)

    monkeypatch.setattr(NativeHead, "project", observe)
    plan = _plan(model, tok, prepared, device="cpu", max_predictor_states=2)
    result = plan.evaluate(return_details=True)
    outcomes, _, core, _ = stock_reference(model, tok, prepared)
    assert max(widths) == 2 and result.subset_score == core
    assert result.counts.questions_evaluated == len(outcomes)
    assert result.decisions == {q: (r[4], r[3]) for q, r in outcomes.items()}


def test_nested_workload_keeps_rendered_inputs(strat_artifact, model, tok, tmp_path):
    from benchmarks.workload import select, clearance
    from hashlib import sha256

    digest = sha256((strat_artifact / "manifests/full.json").read_bytes()).hexdigest()
    assert clearance(strat_artifact, "full", digest, "a"*64, "b"*64)["manifest"] == digest
    with pytest.raises(ValueError, match="differs"):
        clearance(strat_artifact, "full", "c"*64, "a"*64, "b"*64)

    ds = load_prepared(strat_artifact, "full", tokenizer=tok, cache_dir=tmp_path / "cache")
    small = select(ds, seed=7, per_task=1)
    large = select(ds, seed=7, per_task=2)
    assert small.rows() == [r for r in large.rows() if r.question_id in small.question_ids]
    assert set(small.rows()) <= set(ds.rows())
    from benchmarks.run import benchmark
    row, = benchmark(model, tok, ds, [dict(seed=7, per_task=1, strategy="ordinary")], warmups=0, repeats=1)
    assert row["questions"] == 3 and row["config"] == small.config
    assert evaluate(model, tok, small, return_details=True, device="cpu").counts.questions_evaluated == 3
    with pytest.raises(ValueError, match="insufficient"):
        select(ds, seed=7, panel="lm", questions=1024)


def test_grouped_native_and_shared_routes(prepared, model, tok):
    options = dict(strategy="packed-multi", attention_backend="torch", routing="by_question_type")
    monitor = FlashCoreEval(model, tok, batch_size=4)._prepare_eval(prepared, seed=7, **options)
    result = monitor.evaluate(return_details=True)
    native = evaluate(model, tok, prepared, return_details=True, seed=7, device="cpu", attention_backend="native")
    assert {step.attention for step in monitor._plan.forwards} == {None, shared_prefix_attn}
    assert result.decisions == native.decisions and result.predictions == native.predictions


def test_flash_core_eval_automatic_stock_lifecycle(tmp_path, model, tok, monkeypatch):
    import random
    import shutil
    import numpy as np
    from dataset import build
    from test_dataset import write_d3_bundle

    # Synthetic local archive with the pinned names, never the evaluation population.
    source = write_d3_bundle(tmp_path / "source")
    labels = D.CORE_TASKS
    task = (source / "core.yaml").read_text().split("\n-\n")[1]
    (source / "core.yaml").write_text("icl_tasks:\n" + "".join(
        "-\n" + task.replace("mc_task", label) + "\n" for label in labels))
    meta = (source / "eval_meta_data.csv").read_text().splitlines()
    (source / "eval_meta_data.csv").write_text("\n".join(
        [meta[0]] + [meta[1].replace("mc_task", label) for label in labels]))
    archive = Path(shutil.make_archive(str(tmp_path / "bundle"), "zip", source))
    monkeypatch.setattr(build, "EVAL_BUNDLE_URL", archive.as_uri())
    monkeypatch.setattr(build, "PINNED_BUNDLE_SHA256", build.sha256_file(archive))
    before = random.getstate(), np.random.get_state(), torch.get_rng_state()
    monitor = FlashCoreEval(model, tok, batch_size=4, tasks="hellaswag,arc-easy,piqa", max_per_task=7, seed=7)
    assert not D.default_cache_dir().exists()
    monitor.prepare_eval(strategy="packed", scoring="rank")
    result = monitor.evaluate(return_details=True)
    assert tuple(result.per_task) == ("arc_easy", "piqa", "hellaswag")
    assert result.core is None and result.subset_score == pytest.approx(
        sum(t.c_t for t in result.per_task.values()) / 3)
    assert result.counts.questions_evaluated == 21
    archive.unlink()
    import weakref
    previous = monitor._plan
    setup = evaluator_mod._setup
    released = []

    def observe_full(evaluator, dataset, *args):
        plan = setup(evaluator, dataset, *args)
        assert plan.config.scoring == "exact" and plan.coverage.config == "full"
        if not released:
            assert plan.attention is previous.attention
            assert all(step.segments is not None for step in plan.forwards)
        assert all(p.mode == "exact" for step in plan.forwards for p in step.plan.passes)
        released.append(weakref.ref(plan.adapter))
        return plan

    with monkeypatch.context() as guard:
        guard.setattr(evaluator_mod, "_setup", observe_full)
        exhaustive = monitor.evaluate_full(return_details=True)
        assert exhaustive.counts.questions_evaluated == len(exhaustive.decisions) == 60
        assert exhaustive.core is None and exhaustive.per_task.keys() == result.per_task.keys()
        fresh = FlashCoreEval(model, tok, batch_size=4, tasks="hellaswag,arc-easy,piqa", max_per_task=7)
        assert fresh.evaluate_full().per_task == exhaustive.per_task
        assert fresh._plan is None and monitor._plan is previous
        assert len(released) == 2 and all(ref() is None for ref in released)
    complete = FlashCoreEval(model, tok, batch_size=4)
    full = complete.evaluate(return_details=True)
    counts = complete.evaluate(return_details=False)
    assert counts.core == full.core and counts.subset_score is None
    assert counts.counts == full.counts and counts.per_task == full.per_task
    assert tuple(full.per_task) == labels and full.subset_score is None
    assert full.core == pytest.approx(sum(t.c_t for t in full.per_task.values()) / 22)
    assert D.select_tasks("core") == labels and D.select_tasks("hellaswag-zeroshot") == (labels[0],)
    with pytest.raises(D.DataError, match="all"):
        FlashCoreEval(model, tok, batch_size=4, tasks="all")
    with pytest.raises(D.DataError, match="gsm8k"):
        FlashCoreEval(model, tok, batch_size=4, tasks="gsm8k")

    monkeypatch.setattr(build, "load_bundle", lambda *_: pytest.fail("rendered twice"))
    replay = FlashCoreEval(model, tok, batch_size=4, tasks="arc_easy,piqa,hellaswag", max_per_task=7, seed=42).evaluate(return_details=True)
    assert replay.decisions == result.decisions and list(replay.decisions) != list(result.decisions)
    monkeypatch.setattr(D, "load_prepared", lambda *a, **k: pytest.fail("loaded twice"))
    assert monitor.evaluate(return_details=True).decisions == result.decisions
    assert random.getstate() == before[0] and torch.equal(torch.get_rng_state(), before[2])
    np.testing.assert_equal(np.random.get_state(), before[1])


def test_geometry_limits_and_mixed_task_pooling(tmp_path, tok, monkeypatch):
    model = make_model(max_pos=258)
    rows = []
    for i, size in enumerate((4, 5, 6, 7, 150, 151)):
        task = "arc_easy" if i % 2 else "piqa"
        prompt = "Q" * size
        rows.append(dict(task=task, question_id=f"{task}/{i}", source_index=i,
                         type="lm", prompt=prompt, full=prompt + "x", choices=[],
                         gold=-1, demo_ids=[], delimiter=" "))
    table = [dict(task=t, type="lm", n_selected=3, N_t=3, random_baseline=0)
             for t in ("arc_easy", "piqa")]
    ds = load_prepared(make_artifact(tmp_path, "full", None, rows, table), "full", tokenizer=tok)
    with pytest.raises(TypeError, match="batch_size"):
        FlashCoreEval(model, tok)
    with pytest.raises(ValueError, match="batch_size mapping cannot be empty"):
        FlashCoreEval(model, tok, batch_size={})
    with pytest.raises(ValueError, match="batch_size.*arc_easy"):
        FlashCoreEval(model, tok, batch_size={"piqa": 1}).prepare_eval(ds)
    reference = evaluate(model, tok, ds, return_details=True, device="cpu", max_rows=1, attention_backend="native")
    for size, shapes in [(3, [3, 3]), ({"arc-easy": 2, "default": 4}, [2, 2, 2]),
                         ({"piqa": 1, "arc_easy": 1}, [1] * 6)]:
        monitor = FlashCoreEval(model, tok, batch_size=size).prepare_eval(ds)
        assert [f.input_ids.shape[0] for f in monitor._plan.forwards] == shapes
        result = monitor.evaluate(return_details=True)
        assert list(result.predictions.items()) == list(reference.predictions.items())
        assert result.per_task == reference.per_task
    subset = FlashCoreEval(model, tok, batch_size=4, tasks="arc-easy").prepare_eval(ds).evaluate(return_details=True)
    assert subset.per_task == {"arc_easy": reference.per_task["arc_easy"]}
    assert subset.core is None
    for bad in ("auto", {"default": "auto"}, {"piqa": 0}, {"arc_easy": 2, "arc-easy": 3}, {"unknown": 4}):
        with pytest.raises(ValueError):
            FlashCoreEval(model, tok, batch_size=bad)

    # A shared predictor and greedy states can share a native Transformer call.
    rows[0].update(type="mc", choices=["QQQQa", "QQQQb"], full="", gold=1)
    rows[1].update(type="lm", full="QQQQQxy")
    for t in table:
        t["N_t"] = t["n_selected"] = 1
    table[1].update(type="mc", random_baseline=.5)
    ds = load_prepared(make_artifact(tmp_path, "full", None, rows[:2], table), "full", tokenizer=tok)
    reference = evaluate(model, tok, ds, return_details=True, device="cpu", max_rows=1, attention_backend="native")
    for strategy in ("combined", "packed-multi"):
        plan = _plan(model, tok, ds, device="cpu", strategy=strategy, scoring="rank",
                     batch_size={"piqa": 2, "arc-easy": 4}, max_predictor_states=2)
        result = plan.evaluate(return_details=True)
        assert result.decisions == reference.decisions and result.predictions == reference.predictions
        assert len(plan.forwards) == 1
        assert [p.mode for p in plan.forwards[0].plan.passes] == ["rank"]

    monitor = FlashCoreEval(model, tok, batch_size=4).prepare_eval(ds)
    assert monitor.evaluate(return_details=True).decisions == reference.decisions
    linear = model.lm_head.forward
    monkeypatch.setattr(model.lm_head, "forward", lambda hidden: -linear(hidden))
    adapted = monitor.evaluate(return_details=True)
    reference = evaluate(model, tok, ds, return_details=True, device="cpu", max_rows=1, attention_backend="native")
    assert adapted.decisions == reference.decisions and adapted.predictions == reference.predictions


def test_setup_hooks_and_chunked_greedy(prepared, model, tok):
    from flash_core_eval.scoring import TorchScoringBackend, UnsupportedBackendError as ScoringUnsupported

    setup, sizes = [], []

    class Greedy(TorchScoringBackend):
        name = "test-greedy"

        def lm_argmax(self, hidden, head):
            sizes.append(len(hidden))
            return super().lm_argmax(hidden, head)

    class Custom(FlashCoreEval):
        def setup_attention(self):
            setup.append("attention")
            return super().setup_attention()

        def setup_scoring(self):
            setup.append("scoring")
            return super().setup_scoring()._replace(greedy=Greedy())

        def setup_batching(self, rows, ctx):
            setup.append("batching")
            return super().setup_batching(rows, ctx)

    reference = evaluate(model, tok, prepared, return_details=True, device="cpu", strategy="auto")
    monitor = Custom(model, tok, batch_size=4)
    assert setup == ["attention", "scoring"]
    setup.clear()
    monitor.prepare_eval(prepared, scoring="exact", max_predictor_states=1)
    for _ in range(2):
        result = monitor.evaluate(return_details=True)
        assert result.predictions == reference.predictions and result.decisions == reference.decisions
        assert sizes == [1] * sum(map(len, result.predictions.values()))
        sizes.clear()
    assert setup == ["attention", "scoring", "batching"]
    with pytest.raises(EvaluatorError, match="candidate"):
        monitor.prepare_eval(prepared, scoring_backend={"candidate": "triton"})
    with pytest.raises(ScoringUnsupported):
        monitor.prepare_eval(prepared, scoring_backend={"greedy": "cuda"}, strict=False)


def test_memory_follows_cropped_inputs_not_model_context(monkeypatch):
    from types import SimpleNamespace as NS
    from flash_core_eval.batching import batch_limits
    from flash_core_eval.layout import Row

    # Simulate the long-context BF16 model without allocating weights or using CUDA.
    free = 40 << 30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 80 << 30))
    adapter = NS(device=torch.device("cuda"), compute_dtype=torch.bfloat16,
                 geometry=lambda: ModelGeometry(4096, 32, 8, 128, 14336),
                 vocab_size=128000, vocab_range=None,
                 capabilities=NS(head_dtype=torch.bfloat16, attn_impl="sdpa"))
    scoring = NS(conditional=NS(name="torch"), greedy=NS(name="torch"))
    short = Row("short", 0, "lm", [1] * 128, 127, 128)
    long = Row("long", 0, "lm", [1] * 512, 511, 512)

    def limits(rows, ctx, size):
        cfg = evaluator_mod._EvalConfig("cuda", batch_size=size, max_seq_len=ctx).validate()
        return batch_limits(adapter, cfg, scoring, rows, ctx)

    assert limits([long], 2048, 1) == limits([long], 131072, 1)
    assert limits([long], 128, 1)[2] == limits([short], 128, 1)[2]
    free = 260 << 20
    maximum, per_input, tokens = limits([short, long], 131072, 4)
    assert 640 <= tokens < 1024
    batches, _ = evaluator_mod._plan_batches(
        [short, long], strategy="combined", max_rows=maximum, input_limits=per_input,
        max_context=131072, max_width=131072, max_batch_tokens=tokens, pad_token_id=0, scoring="exact")
    assert [b.input_ids.numel() for b in batches] == [128, 512]  # padding would exceed the budget
    free = 128 << 20
    with pytest.raises(ValueError, match="need at least 512"):
        limits([long], 131072, 1)
    assert limits([long], 128, 1)[2] >= 128


@pytest.mark.parametrize("strategy", ["ordinary", "combined", "packed"])
def test_physical_budget_never_crops_logical_inputs(prepared, model, tok, strategy):
    from flash_core_eval.layout import LayoutError

    longest = max(r.length for r in prepared.rows())
    opts = dict(device="cpu", strategy=strategy, batch_size=4)
    reference = evaluate(model, tok, prepared, return_details=True, device="cpu", max_rows=1, attention_backend="native")
    plan = _plan(model, tok, prepared, max_batch_tokens=longest, **opts)
    result = plan.evaluate(return_details=True)
    assert all(f.input_ids.numel() <= longest for f in plan.forwards)
    assert not result.cropped and result.decisions == reference.decisions
    assert result.predictions == reference.predictions
    with pytest.raises(LayoutError):
        _plan(model, tok, prepared, max_batch_tokens=longest - 1, **opts)


@pytest.mark.parametrize("global_kv,local_q,local_kv", [(1, 1, 1), (2, 1, 1), (2, 2, 2), (1, 2, 1)])
def test_tp_local_geometry(model, tok, global_kv, local_q, local_kv):
    adapter = ModelAdapter(model, tok)
    for layer in model.model.layers:
        attn = layer.self_attn
        attn.q_proj = torch.nn.Linear(32, 16 * local_q)
        attn.k_proj = torch.nn.Linear(32, 16 * local_kv)
        attn.v_proj = torch.nn.Linear(32, 16 * local_kv)
        layer.mlp.up_proj = torch.nn.Linear(32, 32)
    assert adapter._local_geometry(2, global_kv, 16, 64) == (local_q, local_kv, 32)

    # A missing projection in one layer restores only that global bound.
    del model.model.layers[-1].self_attn.k_proj
    assert adapter._local_geometry(2, global_kv, 16, 64) == (local_q, global_kv, 32)


def test_tp_fused_projection_uses_local_tensor(model, tok):
    from types import SimpleNamespace as NS

    adapter = ModelAdapter(model, tok)
    weight = NS(shape=(32, 16), to_local=lambda: torch.empty(24, 16))
    attn = NS(qkv_proj=NS(weight=weight), o_proj=torch.nn.Linear(8, 16))
    adapter.model = NS(blocks=[NS(attention=attn, ffn=NS(w_2=torch.nn.Linear(16, 16)))])
    assert adapter._local_geometry(2, 1, 8, 32) == (1, 1, 16)


def test_tp_uses_smallest_workspace_before_planning(prepared, model, tok, monkeypatch):
    from flash_core_eval.batching import batch_limits

    adapter = ModelAdapter(model, tok)
    cfg = evaluator_mod._EvalConfig("cpu", batch_size=4).validate()
    cfg.device_mesh.tp, cfg.device_mesh.tp_size = "tp", 2
    scoring = evaluator_mod._bind_scoring(cfg, adapter)
    capacity = max(r.length for r in prepared.rows())

    def reduce(bounds, group, op=torch.distributed.ReduceOp.SUM):
        assert group == "tp"
        if op == torch.distributed.ReduceOp.MIN:
            bounds.fill_(capacity)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    assert batch_limits(adapter, cfg, scoring, prepared.rows(), 64) == (4, None, capacity)
    capacity -= 1
    with pytest.raises(ValueError, match="estimated free workspace"):
        batch_limits(adapter, cfg, scoring, prepared.rows(), 64)


def test_workspace_tracks_scoring_provider_and_free_memory(monkeypatch):
    from types import SimpleNamespace
    from flash_core_eval.batching import _device_budget

    # Arithmetic only. No driver query or model allocation.
    free = 1 << 20
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 4 << 20))
    adapter = SimpleNamespace(device=torch.device("cuda"), compute_dtype=torch.bfloat16, vocab_size=256, vocab_range=None,
                              capabilities=SimpleNamespace(head_dtype=torch.bfloat16, attn_impl="sdpa"))
    cfg = SimpleNamespace(max_predictor_states=16, attention_backend="native", routing="fixed", audit=False)

    def estimate(provider):
        op = SimpleNamespace(name=provider)
        scoring = SimpleNamespace(conditional=op, greedy=op)
        return _device_budget(adapter, cfg, scoring, 128, 16, 32, 64, 2, 1, 16)

    limit = estimate("torch")
    assert 128 < limit < estimate("triton")
    free //= 2
    assert estimate("torch") < limit
    cfg.attention_backend = "torch"
    assert estimate("torch") < estimate("triton")


def test_aggregate_default_and_summary(prepared, model, tok, capsys):
    plan = _plan(model, tok, prepared, device="cpu")
    aggregate = plan.evaluate()
    details = plan.evaluate(return_details=True)
    assert aggregate.decisions is None and aggregate.predictions is None
    assert aggregate.per_task == details.per_task
    assert aggregate.counts == details.counts
    aggregate.print_summary()
    output = capsys.readouterr().out
    assert "Coverage" in output and "Centered" in output
    aggregate._reporting_rank = False
    aggregate.print_summary()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("device,capability,warns", [
    ("cpu", None, False), ("mps", None, False),
    ("cuda:0", (9, 0), False), ("cuda:0", (8, 0), True),
])
def test_initialization_capability_routes(model, tok, monkeypatch, device, capability, warns):
    import warnings
    monkeypatch.setattr(ModelAdapter, "device", property(lambda self: torch.device(device)))
    calls = []
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: calls.append(d) or capability)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        monitor = FlashCoreEval(ModelAdapter(model, tok), batch_size=4, device=device)
    assert len(caught) == int(warns)
    assert len(calls) == int(device.startswith("cuda"))
    assert monitor.attention.name == "native" and monitor.config.strategy == "combined"


def test_automatic_attention_routes_and_fallback(prepared, model, tok, monkeypatch):
    from types import SimpleNamespace
    from flash_core_eval.attention import get_attention_backend

    monitor = FlashCoreEval(model, tok, batch_size=1)
    reference = monitor.prepare_eval(prepared).evaluate(return_details=True)
    for option in ({"routing": "adaptive"}, {"attention_backend": "native"}):
        with pytest.raises(TypeError, match="benchmark"):
            monitor.prepare_eval(prepared, **option)

    # Exercise the real planner with portable operations standing in for both GPU kernels.
    hopper = SimpleNamespace(device=torch.device("cuda"), adapter=monitor.adapter)
    assert monitor.adapter.geometry() == ModelGeometry(32, 2, 2, 16, 64)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    with monkeypatch.context() as patch:
        patch.setattr(model, "config", SimpleNamespace())
        assert monitor.adapter.geometry().head_dim is None
        with pytest.raises(UnsupportedBackendError, match="head dimension"):
            evaluator_mod._automatic_attention(hopper)

    def validate(dim, dim_v, capability, alignment):
        assert capability == 9 and dim == dim_v and dim % alignment == 0, "unsupported head dimension"

    monkeypatch.setattr("flash_core_eval.attention._fa4_varlen_interface",
                        lambda: SimpleNamespace(_validate_head_dims=validate))
    policy = evaluator_mod._automatic_attention(hopper)
    with monkeypatch.context() as patch:
        patch.setattr(monitor.adapter.backend, "geometry",
                      lambda model: ModelGeometry(24, 2, 2, 12, 64), raising=False)
        with pytest.raises(UnsupportedBackendError, match="unsupported head dimension"):
            evaluator_mod._automatic_attention(hopper)
    monkeypatch.setattr(evaluator_mod, "_automatic_attention", lambda monitor: policy)
    routes = []

    def provider(name, **kwargs):
        if name == "fa4-varlen-sparse":
            def sparse(**batch):
                routes.append(name)
                return shared_prefix_attn
            return SimpleNamespace(name=name, op_for_batch=sparse)
        if name == "fa4-varlen":
            def causal(*args):
                routes.append(name)
                return shared_prefix_attn
            return SimpleNamespace(name=name, bind=causal)
        return get_attention_backend(name, **kwargs)

    monkeypatch.setattr(evaluator_mod, "get_attention_backend", provider)
    monitor.prepare_eval(prepared)
    assert set(routes) == {"fa4-varlen", "fa4-varlen-sparse"}
    for step, route in zip(monitor._plan.forwards, routes, strict=True):
        branched = any(parent >= 0 and end > start for start, end, _, parent in step.segments.tolist())
        assert route == ("fa4-varlen-sparse" if branched else "fa4-varlen")
    result = monitor.evaluate(return_details=True)
    assert result.decisions == reference.decisions and result.predictions == reference.predictions

    monkeypatch.setattr(evaluator_mod, "get_attention_backend", get_attention_backend)
    with pytest.warns(RuntimeWarning, match="portable attention"):
        monitor.prepare_eval(prepared)
    assert monitor._plan.attention.name == "native"
    assert monitor.evaluate(return_details=True).decisions == reference.decisions


def test_benchmark_full_lifecycle_uses_temporary_exact_plan(tmp_path, model, tok, monkeypatch):
    from benchmarks import run

    artifact = make_artifact(tmp_path / "full-artifact", "full", None, tiny_rows(), TINY_TASKS)
    prepared = load_prepared(artifact, "full", tokenizer=tok, max_context=64, cache_dir=tmp_path / "cache")
    fixed = dict(lifecycle="full", strategy="ordinary", batch_size=4, seed=7)
    loads = []

    def read(cache):
        loads.append(Path(cache))
        return load_prepared(artifact, "full", tokenizer=tok, max_context=64, cache_dir=cache)

    read.root = tmp_path
    read.full_source = lambda: read(tmp_path / "cache")
    row, = run.benchmark(model, tok, prepared, [fixed], repeats=1, warmups=0, reload=read)
    assert len(loads) == 5 and loads[2] == loads[3] and not loads[2].exists()
    assert loads[0] == loads[1] == loads[4] == tmp_path / "cache"
    assert row["status"] == "complete" and row["geometry_sha256"]
    assert row["full"]["seconds"] >= 0 and row["effective"]["scoring"] == "exact"
    assert row["result_materialization"] == "aggregate"

    # Change only the measured call after independent first and qualification plans.
    signatures = iter(["initial", "initial", "changed"])
    monkeypatch.setattr(run, "signature", lambda plan: next(signatures))
    rejected, = run.benchmark(model, tok, prepared, [fixed], repeats=1, warmups=0, progress=lambda event: None)
    assert rejected["failure"]["stage"] == "measured 0 full"


def test_benchmark_compares_each_timed_result_to_its_own_audit(prepared, model, tok, tmp_path):
    from benchmarks import run

    events = []
    def persist(event):
        events.append(event)
        if event["stage"] == "comparison":
            with torch.no_grad():
                model.lm_head.weight.zero_()

    def reload(cache):
        return prepared
    reload.root = tmp_path
    original = model.lm_head.weight.detach().clone()
    for details in (False, True):
        with torch.no_grad():
            model.lm_head.weight.copy_(original)
        events.clear()
        row, = run.benchmark(model, tok, prepared, [dict(return_details=details)], repeats=1,
                             warmups=1, progress=persist, reload=reload)
        assert row["status"] == "complete" and row["reporting_agreement"]
        first, *calls = row["timed_observations"]
        assert first["stage"] == "first" and first["aggregate"]["signed_drift"] == 0
        assert [e["observation"] for e in events if "observation" in e] == calls
        assert [c["stage"] for c in calls] == ["empty_cache", "warm_cache", "warmup -1 fresh",
                                             "warmup -1 reused", "measured 0 fresh", "measured 0 reused"]
        for call in calls:
            assert call["evaluated"] == row["questions"] == 4 and call["geometry_matches_audit"]
            assert call["aggregate"]["signed_drift"] and call["score"] == "subset_score"
            assert any(t["correct_delta"] and t["centered_delta"] for t in call["per_task"].values())
            if details:
                assert call["winner_changes"] and call["greedy_changes"] and call["lm_questions"] == 1
            else:
                assert "winner_changes" not in call and "greedy_changes" not in call
