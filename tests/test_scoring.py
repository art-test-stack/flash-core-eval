"""Deterministic small CPU tests for S1: output scoring math (contract C6).

Covers the S1 acceptance list: exact native parity (trimmed padded vocab,
bias, BF16 head compute dtype, softcap, first ties, LM decisions), the
deterministic unnormalized multi-token counterexample, one LSE per unique
shared state and zero LSE in rank mode, additive-invariant proxy-vs-exact
comparison with measured near-tie flips, heterogeneous choice counts, empty
safe cases, target bounds, and no per-option host sync in the reduction.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from scoring_reference import (
    OptionEvents, QuestionSpec, RESULT_NLL, RESULT_RANKING_PROXY, score_questions, score_questions_backend,
)
from flash_core_eval.scoring import (
    NativeHead,
    ScoringError,
    UnsupportedHeadError,
    candidate_logits,
    exact_lse,
    lm_argmax,
    lm_match,
    token_nll,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_head(vocab_pad=9, valid=6, d=4, bias=True, compute=torch.float32,
              output=torch.float32, softcap=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(vocab_pad, d, generator=g)
    if vocab_pad > valid:
        w[valid:] = float("nan")  # trimmed padding rows must never be read
    b = torch.randn(vocab_pad, generator=g) if bias else None
    return NativeHead(weight=w, bias=b, valid_vocab=valid, compute_dtype=compute,
                      output_dtype=output, softcap=softcap)


def native_logits(hidden, head):
    """Independent native-style head computation: linear + bias in compute
    dtype, tanh softcap in compute dtype, then upcast to output (loss)
    precision."""
    h = hidden.to(head.compute_dtype)
    w = head.weight[: head.valid_vocab].to(head.compute_dtype)
    b = head.bias[: head.valid_vocab].to(head.compute_dtype) if head.bias is not None else None
    logits = F.linear(h, w, b)
    if head.softcap is not None:
        logits = (logits / head.softcap).tanh() * head.softcap
    return logits.to(head.output_dtype)


def ev(*pairs):
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


# ---------------------------------------------------------------------------
# (d) head contract: validation and explicit rejection of unsupported configs
# ---------------------------------------------------------------------------

def test_head_validation_rejects_unsupported_configs():
    base = make_head()
    # quantized / non-floating weight
    q = make_head()
    object.__setattr__(q, "weight", torch.randint(-4, 4, (9, 4), dtype=torch.int8))
    with pytest.raises(UnsupportedHeadError, match="quantized"):
        q.validate()
    # unsupported nonlinearity
    nl = make_head()
    object.__setattr__(nl, "nonlinearity", "gelu")
    with pytest.raises(UnsupportedHeadError, match="nonlinearity"):
        nl.validate()
    # loss-downcast mixed precision (fp32 compute -> bf16 output)
    mp = make_head(compute=torch.float32, output=torch.bfloat16)
    with pytest.raises(UnsupportedHeadError, match="mixed precision"):
        mp.validate()
    # non-floating compute dtype
    nf = make_head()
    object.__setattr__(nf, "compute_dtype", torch.int32)
    with pytest.raises(UnsupportedHeadError, match="precision"):
        nf.validate()
    # valid_vocab bounds (trimmed/padded vocab must be respected)
    for bad in (0, 10, -1):
        h = make_head()
        object.__setattr__(h, "valid_vocab", bad)
        with pytest.raises(UnsupportedHeadError, match="valid_vocab"):
            h.validate()
    # bias shape
    bs = make_head()
    object.__setattr__(bs, "bias", torch.randn(3))
    with pytest.raises(UnsupportedHeadError, match="bias"):
        bs.validate()
    # softcap must be positive finite
    sc = make_head()
    object.__setattr__(sc, "softcap", -1.0)
    with pytest.raises(UnsupportedHeadError, match="softcap"):
        sc.validate()
    base.validate()  # valid head passes


def test_trimmed_padded_vocab_never_reads_pad_rows():
    head = make_head(vocab_pad=9, valid=6)  # rows 6..8 are NaN
    hidden = torch.randn(3, 4, generator=torch.Generator().manual_seed(1))
    logits = head.project(hidden)
    assert logits.shape == (3, 6)  # trimmed to valid vocab only
    assert bool(torch.isfinite(logits).all())  # NaN pad rows were not read
    with pytest.raises(ScoringError, match="trimmed"):
        head.project(hidden, rows=[6])  # candidate row beyond valid vocab


# ---------------------------------------------------------------------------
# (b) candidate_logits: rank-only candidate weight-row projection (C6)
# ---------------------------------------------------------------------------

def test_candidate_logits_projects_only_candidate_rows():
    torch.manual_seed(0)
    d, v = 4, 8
    hidden = torch.randn(2, d)
    w = torch.randn(v, d)
    b = torch.randn(v)
    rows = [0, 3, 5]
    out = candidate_logits(hidden, w, b, rows=rows)
    assert out.shape == (2, 3)
    assert torch.equal(out, F.linear(hidden, w[rows], b[rows]))
    full = candidate_logits(hidden, w, b)
    assert full.shape == (2, v)
    # same values as the row-only projection (fp32 GEMM blocking may differ by ulps)
    assert torch.allclose(full[:, rows], out, atol=1e-6, rtol=1e-6)
    with pytest.raises(ScoringError):
        candidate_logits(hidden, w, b, rows=[v])  # out of range


# ---------------------------------------------------------------------------
# (a)/(d) exact scoring parity with the native head computation
# ---------------------------------------------------------------------------

def test_exact_lse_one_per_unique_state_and_native_parity():
    head = make_head(compute=torch.bfloat16, output=torch.float32, softcap=15.0, seed=2)
    hidden = torch.randn(5, 4, generator=torch.Generator().manual_seed(3))
    lse = exact_lse(hidden, head)
    assert lse.shape == (5,)
    assert lse.dtype == torch.float32
    ref = torch.logsumexp(native_logits(hidden, head), dim=-1)
    assert torch.equal(lse, ref)  # same op sequence as the native head
    # empty input is safe
    assert exact_lse(torch.empty(0, 4), head).shape == (0,)


def test_token_nll_matches_native_cross_entropy_bf16_softcap_bias():
    head = make_head(vocab_pad=9, valid=6, bias=True, compute=torch.bfloat16,
                     output=torch.float32, softcap=15.0, seed=4)
    hidden = torch.randn(4, 4, generator=torch.Generator().manual_seed(5))
    pairs = torch.tensor([[0, 0], [0, 3], [1, 5], [2, 2], [3, 1], [3, 4]], dtype=torch.long)
    nll = token_nll(hidden, head, pairs)
    assert nll.shape == (6,) and nll.dtype == torch.float32
    assert bool(torch.isfinite(nll).all())  # NaN trimmed pad rows not read
    ref_logits = native_logits(hidden, head)  # (4, 6) fp32 after upcast
    ref = F.cross_entropy(ref_logits[pairs[:, 0]], pairs[:, 1], reduction="none")
    maxdiff = float((nll - ref).abs().max())
    assert maxdiff < 1e-5, f"max |nll - native CE| = {maxdiff}"  # fp32 ulp-level parity
    # same normalizer reused: nll == lse[state] - logit[state, target]
    lse = torch.logsumexp(ref_logits, dim=-1)
    manual = lse[pairs[:, 0]] - ref_logits[pairs[:, 0], pairs[:, 1]]
    assert float((nll - manual).abs().max()) < 1e-5


def test_lm_argmax_native_parity_and_first_tie():
    head = make_head(compute=torch.bfloat16, output=torch.float32, softcap=30.0, seed=6)
    hidden = torch.randn(3, 4, generator=torch.Generator().manual_seed(7))
    am = lm_argmax(hidden, head)
    ref = native_logits(hidden, head).argmax(dim=-1)
    assert torch.equal(am, ref)
    assert am.dtype == torch.long
    # exact tie -> first (lowest) vocabulary index wins
    w = torch.zeros(6, 4)
    w[2] = torch.tensor([1.0, 0, 0, 0])
    w[4] = torch.tensor([1.0, 0, 0, 0])  # identical logits at rows 2 and 4
    tie_head = NativeHead(weight=w, bias=None, valid_vocab=6)
    h = torch.tensor([[1.0, 0, 0, 0]])
    assert int(lm_argmax(h, tie_head)[0]) == 2
    # lm_match reuses the same projection
    pairs = torch.tensor([[0, 2], [0, 3]], dtype=torch.long)
    m = lm_match(h, tie_head, pairs)
    assert m.tolist() == [True, False]


# ---------------------------------------------------------------------------
# (a) deterministic counterexample: unnormalized multi-token scores flip
# ---------------------------------------------------------------------------

def test_unnormalized_multitoken_counterexample():
    # Hand-built head (fp32, no bias/softcap, no padding) where ranking by
    # unnormalized target logits picks a different answer than exact NLL.
    c = 20.0 - math.log(4.0)
    w = torch.tensor([
        [5.0, 0.0, 0.0, 0.0],   # target of option A token 1 at state s1: logit 5
        [5.0, 0.0, 0.0, 0.0],   # target of option A token 2 at state s1: logit 5
        [c, 9.0, 0.0, 0.0],     # target of option B at state s2: logit 9
        [c, 0.0, 0.0, 0.0],
        [c, 0.0, 0.0, 0.0],
        [c, 0.0, 0.0, 0.0],
    ])
    head = NativeHead(weight=w, bias=None, valid_vocab=6)
    s1 = torch.tensor([1.0, 0, 0, 0])
    s2 = torch.tensor([0.0, 1.0, 0, 0])
    hidden = torch.stack([s1, s2])  # U = 2 unique predictor states
    # state s1 has a near-flat distribution: LSE(s1) ~= 20 -> NLL per token ~ 15
    # state s2 is concentrated: LSE(s2) ~= 9.0006 -> NLL ~ 0.0006
    opt_a = OptionEvents(0, ev((0, 0), (0, 1)))  # two scored tokens, state 0
    opt_b = OptionEvents(1, ev((1, 2)))          # one scored token, state 1
    q = QuestionSpec("counter", (opt_a, opt_b))
    res = score_questions(hidden, head, [q], mode="exact")
    assert res.kind == RESULT_NLL
    assert res.winner_list() == [1]  # exact normalized NLL picks option B
    scores = res.option_scores[0]
    assert float(scores[0]) > 14.0 and float(scores[1]) < 0.01

    # The wrong baseline: rank by unnormalized (summed) target logits across
    # different predictor states -> picks option A (10 > 9).
    logits_a = candidate_logits(hidden[0:1], w, rows=[0, 1]).sum().item()
    logits_b = candidate_logits(hidden[1:2], w, rows=[2]).item()
    naive_winner = int(torch.tensor([logits_a, logits_b]).argmax())
    assert naive_winner == 0, "counterexample must flip under unnormalized ranking"
    assert naive_winner != res.winner_list()[0]


# ---------------------------------------------------------------------------
# (b) shared-state single-token options: exact vs rank-only proxy
# ---------------------------------------------------------------------------

def shared_state_questions(n_options=4, n_questions=2, seed=8):
    g = torch.Generator().manual_seed(seed)
    head = make_head(valid=6, vocab_pad=6, d=4, bias=True, compute=torch.float32, seed=9)
    hidden = torch.randn(n_questions, 4, generator=g)  # one unique state per prompt
    questions = []
    for qi in range(n_questions):
        cands = torch.randperm(6, generator=g)[:n_options].tolist()
        opts = tuple(OptionEvents(j, ev((qi, int(cands[j])))) for j in range(n_options))
        questions.append(QuestionSpec(f"q{qi}", opts))
    return head, hidden, questions


def test_shared_state_exact_vs_rank_proxy_additive_invariant():
    head, hidden, questions = shared_state_questions()
    exact = score_questions(hidden, head, questions, mode="exact")
    rank = score_questions(hidden, head, questions, mode="rank")

    assert exact.kind == RESULT_NLL and rank.kind == RESULT_RANKING_PROXY
    # winner agreement and additive-invariant gaps/margins
    assert exact.winner_list() == rank.winner_list()
    for qe, qr in zip(exact.option_scores, rank.option_scores):
        # proxy and exact differ by exactly the additive per-state constant LSE
        diff = (qe - qr)
        assert float((diff - diff[0]).abs().max()) < 1e-6


def test_rank_mode_rejects_multitoken_mixed_states_and_empty():
    head, hidden, _ = shared_state_questions()
    # multi-token option in rank mode
    q_multi = QuestionSpec("multi", (OptionEvents(0, ev((0, 0), (0, 1))), OptionEvents(1, ev((0, 2)))))
    with pytest.raises(ScoringError, match="single-token"):
        score_questions(hidden, head, [q_multi], mode="rank")
    # options with different predictor states in rank mode
    q_mixed = QuestionSpec("mixed", (OptionEvents(0, ev((0, 0))), OptionEvents(1, ev((1, 1)))))
    with pytest.raises(ScoringError, match="share one"):
        score_questions(hidden, head, [q_mixed], mode="rank")
    # empty option is not a single-token option
    q_empty = QuestionSpec("empty", (OptionEvents(0, torch.empty(0, 2, dtype=torch.long)),))
    with pytest.raises(ScoringError, match="single-token"):
        score_questions(hidden, head, [q_empty], mode="rank")
    # bad mode
    with pytest.raises(ScoringError, match="mode"):
        score_questions(hidden, head, [], mode="nope")


# ---------------------------------------------------------------------------
# (e) batching, heterogeneous choice counts, empty safe cases, bounds
# ---------------------------------------------------------------------------

def test_heterogeneous_questions_empty_cases_and_bounds():
    g = torch.Generator().manual_seed(10)
    head = make_head(valid=6, vocab_pad=6, d=4, seed=11)
    hidden = torch.randn(3, 4, generator=g)  # 3 unique states
    q1 = QuestionSpec("q1", (OptionEvents(0, ev((0, 0), (0, 1))), OptionEvents(1, ev((0, 2)))))
    q2 = QuestionSpec("q2", tuple(OptionEvents(j, ev((1, j % 6))) for j in range(3)))
    q3 = QuestionSpec("q3", tuple(OptionEvents(j, ev((2, (j + 1) % 6), (2, (j + 2) % 6))) for j in range(5)))
    q4 = QuestionSpec("q4", (OptionEvents(0, torch.empty(0, 2, dtype=torch.long)), OptionEvents(1, ev((0, 3)))))
    q5 = QuestionSpec("q5", ())  # no options at all
    res = score_questions(hidden, head, [q1, q2, q3, q4, q5], mode="exact")
    assert [s.shape[0] for s in res.option_scores] == [2, 3, 5, 2, 0]  # heterogeneous counts
    winners = res.winner_list()
    assert winners[4] == -1  # empty question -> no winner
    assert winners[3] == 1  # empty-span option never beats a scored option
    assert isinstance(res.winners, torch.Tensor) and res.winners.device == hidden.device
    # multi-token option score is the mean over its actual scored tokens
    nlls = token_nll(hidden, head, q1.options[0].events)
    assert abs(float(res.option_scores[0][0]) - float(nlls.mean())) < 1e-6

    # empty batch is safe
    empty = score_questions(hidden, head, [], mode="exact")
    assert empty.question_ids == () and empty.winners.shape == (0,)

    # target bounds: target ids must lie in the trimmed valid vocab
    with pytest.raises(ScoringError, match="target"):
        token_nll(hidden, head, ev((0, 6)))
    with pytest.raises(ScoringError, match="target"):
        token_nll(hidden, head, ev((0, -1)))
    # state bounds
    with pytest.raises(ScoringError, match="state"):
        token_nll(hidden, head, ev((3, 0)))
    # Bounds validation precedes rank eligibility, including multi-token options.
    bad = QuestionSpec("bad", (OptionEvents(0, ev((3, 0), (0, 0))),))
    with pytest.raises(ScoringError, match="state"):
        score_questions(hidden, head, [bad], mode="rank")


def test_first_option_wins_exact_tie():
    head = NativeHead(weight=torch.zeros(6, 4), bias=None, valid_vocab=6)
    hidden = torch.ones(1, 4)
    q = QuestionSpec("tie", tuple(OptionEvents(option, ev((0, target)))
                                  for option, target in zip((2, 0, 1), (1, 3, 5))))
    for mode in ("exact", "rank"):
        res = score_questions(hidden, head, [q], mode=mode)
        assert res.winner_list() == [0]  # standalone returns the first POSITION, not option ID 0
        assert q.options[res.winner_list()[0]].option == 2
        assert res.kind == (RESULT_NLL if mode == "exact" else RESULT_RANKING_PROXY)
        assert len(set(res.option_scores[0].tolist())) == 1
        assert res.option_scores[0].tolist() == pytest.approx([math.log(6) if mode == "exact" else 0.0] * 3)


def test_no_per_option_host_sync(monkeypatch):
    head, hidden, questions = shared_state_questions(n_options=4, n_questions=5)
    # add multi-token exact-mode events on top: 5 questions x 4 options x 3 tokens
    exact_questions = []
    for qi, q in enumerate(questions):
        opts = tuple(
            OptionEvents(j, torch.tensor([[qi, (j + k) % 6] for k in range(3)], dtype=torch.long))
            for j in range(4)
        )
        exact_questions.append(QuestionSpec(q.question_id, opts))

    calls = {"item": 0, "tolist": 0}
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist

    def counting_item(self, *a, **k):
        calls["item"] += 1
        return orig_item(self, *a, **k)

    def counting_tolist(self, *a, **k):
        calls["tolist"] += 1
        return orig_tolist(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "item", counting_item)
    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    n_events = 5 * 4 * 3
    res_exact = score_questions(hidden, head, exact_questions, mode="exact")
    exact_calls = dict(calls)
    calls["item"] = calls["tolist"] = 0
    res_rank = score_questions(hidden, head, questions, mode="rank")
    rank_calls = dict(calls)
    monkeypatch.undo()

    # 60 events / 20 options / 5 questions, but only a constant number of
    # scalar host reads (validation), never per-option or per-event syncs.
    assert n_events == 60
    assert exact_calls["item"] <= 16, exact_calls
    assert rank_calls["item"] <= 16, rank_calls
    assert exact_calls["tolist"] == 0 and rank_calls["tolist"] == 0
    assert res_exact.winners.device == hidden.device and res_rank.winners.device == hidden.device
    assert res_exact.winner_list() and res_rank.winner_list()


# ---------------------------------------------------------------------------
# I2 — scoring backend dispatch (TODO §11 I2): torch reference, cuda routing,
# strict selection semantics, labels, and parity with the reviewed S2a/S2b module
# ---------------------------------------------------------------------------

def test_scoring_backend_dispatch_torch_matches_s1_and_labels():
    from flash_core_eval.scoring import (
        SCORING_BACKENDS,
        UnsupportedBackendError,
        get_scoring_backend,
    )

    assert SCORING_BACKENDS == ("torch", "cuda", "triton")
    with pytest.raises(UnsupportedBackendError, match="SM90"):
        get_scoring_backend("triton", device="cpu")
    b = get_scoring_backend("torch")
    assert b.name == "torch" and b.impl == "s1-native-head"
    head, hidden, questions = shared_state_questions(n_options=4, n_questions=2)

    # the backend-pluggable entry point is EXACTLY the S1 path, in both modes
    for mode in ("exact", "rank"):
        r_direct = score_questions(hidden, head, questions, mode=mode)
        r_back = score_questions_backend(b, hidden, head, questions, mode=mode)
        assert r_back.kind == r_direct.kind
        assert r_back.kind == (RESULT_NLL if mode == "exact" else RESULT_RANKING_PROXY)
        assert r_back.winner_list() == r_direct.winner_list()
        assert r_back.question_ids == r_direct.question_ids
        for x, y in zip(r_back.option_scores, r_direct.option_scores):
            assert torch.equal(x, y)
    # unknown backend names are rejected with the supported list (original error)
    with pytest.raises(ValueError, match="unknown scoring_backend.*torch.*cuda"):
        get_scoring_backend("fa4")


def test_scoring_backend_cuda_routing(monkeypatch):
    """Reject unsupported devices and chain the original artifact load error."""
    from flash_core_eval.scoring import UnsupportedBackendError as SBE
    from flash_core_eval.scoring import get_scoring_backend

    # CPU device: never dispatched there
    with pytest.raises(SBE, match="CUDA"):
        get_scoring_backend("cuda", device=torch.device("cpu"))
    # ... even if a CUDA device were present: routing is by the actual device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(SBE, match="CUDA"):
        get_scoring_backend("cuda", device=torch.device("cpu"))
    # CUDA device but no built artifact: clear unsupported error (K5 contract)
    monkeypatch.delenv("CORE_EVAL_LOCAL_KERNELS", raising=False)
    with pytest.raises(SBE, match="CORE_EVAL_LOCAL_KERNELS"):
        get_scoring_backend("cuda", device=torch.device("cuda"))
    # bogus artifact path: the ORIGINAL loader error is chained as __cause__
    monkeypatch.setenv("CORE_EVAL_LOCAL_KERNELS", "/nonexistent/artifact")
    with pytest.raises(SBE) as ei:
        get_scoring_backend("cuda", device=torch.device("cuda"))
    assert ei.value.__cause__ is not None


def test_reviewed_s2_module_integrated_matches_s1_on_identical_states():
    """The reviewed S2a/S2b module under kernels/output_scoring/cuda/ is the I2
    integration target; on CPU its exact ops route to the recorded torch mirror
    (backend 'torch', never silent), and its math must match S1 on identical
    selected hidden states: one LSE per unique state, exact NLL per target, LM
    argmax.  The S2a candidate op itself is CUDA-only (no CPU dispatch)."""
    from flash_core_eval import _output_scoring as mod

    head, hidden, questions = shared_state_questions(n_options=3, n_questions=2)
    pairs = torch.cat([opt.events for q in questions for opt in q.options], dim=0)
    states, targets = pairs[:, 0].long(), pairs[:, 1].long()
    kw = dict(bias=head.bias, valid_vocab=head.valid_vocab, compute_dtype=head.compute_dtype,
              output_dtype=head.output_dtype, softcap=head.softcap)

    res = mod.exact_token_nll(hidden, head.weight, states, targets, **kw)
    assert res.plan.backend == "torch"  # CPU mirror, recorded in the plan
    assert res.lse.shape == (2,)
    ref = token_nll(hidden, head, pairs)
    maxdiff = float((res.nll - ref).abs().max())
    assert maxdiff < 1e-6, f"S2b mirror vs S1 exact NLL max diff {maxdiff}"

    am = mod.exact_lm_argmax(hidden, head.weight, **kw)
    assert am.plan.backend == "torch"
    assert torch.equal(am.argmax, lm_argmax(hidden, head))

    # the S2a rank-only candidate op is CUDA-only: CPU tensors are rejected with
    # the reviewed module's ORIGINAL routing error (the S1 torch path is used
    # elsewhere, never a silent dispatch)
    with pytest.raises(mod.UnsupportedBackendError, match="CUDA"):
        mod.candidate_scores(hidden, head.weight, states, targets, **kw)


def test_tiled_target_index_preserves_all_events():
    from flash_core_eval._tiled import prepare_targets

    pairs = torch.tensor([[2, 128], [0, 257], [2, 0], [1, 127], [0, 1]])
    for tiled in (False, True):
        stored, order, offsets = prepare_targets(pairs, 3, 258, tile_owned=tiled)
        assert offsets.tolist() == [0, 2, 3, 5]
        assert torch.equal(stored[order][order.argsort()], pairs)
        assert stored[order, 0].tolist() == [0, 0, 1, 2, 2]


def test_replay_candidates_cancellation_and_prefix_merge():
    from benchmarks.research.projection import replay, equal_length_margins
    from benchmarks.research.prefix import merge
    from flash_core_eval.scoring import NativeHead

    head = NativeHead(torch.eye(3), None, 3)
    hidden = torch.tensor([[2., 3., 1.]])
    pairs = torch.tensor([[0, 2], [0, 1], [0, 2]])
    for method in ("dense", "gather", "reuse"):
        values = replay(hidden, head, pairs, operation="candidate", method=method)()
        assert values.tolist() == [1, 3, 1]
    margins = equal_length_margins(values, torch.ones(3, 1), pairs[:, 0])
    assert margins.tolist() == [0, -1, 0]
    with pytest.raises(ValueError):
        equal_length_margins(values, torch.ones(3, 1), torch.arange(3))
    lhs = torch.ones(2, 1, 3)
    lse = torch.zeros(1, 2)
    torch.testing.assert_close(merge(lhs, lse, lhs * 3, lse), lhs * 2)


@pytest.mark.skipif(__import__("os").getenv("CORE_EVAL_TEST_SM90") != "1",
                    reason="requires explicit SM90 qualification")
@pytest.mark.parametrize("block", [16, 32, 64])
def test_tiled_hidden_replay(block):
    from benchmarks.research.projection import replay
    from flash_core_eval.scoring import NativeHead

    generator = torch.Generator(device="cuda").manual_seed(7)
    def rand(*shape):
        return torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16)
    head = NativeHead(rand(517, 64) / 32, None, 515, compute_dtype=torch.bfloat16)
    hidden = rand(19, 64)
    pairs = torch.tensor([[0, 0], [0, 514], [18, 497]], device="cuda")
    logits = torch.nn.functional.linear(hidden, head.weight[:515]).float()
    expected = -logits.log_softmax(-1)[pairs[:, 0], pairs[:, 1]]
    for operation in ("normalized", "greedy"):
        run = replay(hidden, head, pairs, operation=operation, method="tiled", tile=(block, 32, 4))
        if operation == "greedy":
            assert torch.equal(run(), logits.argmax(-1))
        else:
            torch.testing.assert_close(run(), expected, rtol=0, atol=1e-3)
