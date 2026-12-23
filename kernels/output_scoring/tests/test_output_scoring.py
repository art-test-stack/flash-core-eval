"""Tests for the output-scoring CUDA backend (TODO §10 S2a + S2b).

Check candidate mapping, mixed precision, bounds, dispatch and exact CPU
parity including shared-state LSE reuse, ties, trimming and greedy decoding.
GPU tests require a matching CUDA device and toolchain.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scoring_reference import OptionEvents, QuestionSpec, score_questions  # noqa: E402
from flash_core_eval.scoring import (  # noqa: E402
    NativeHead,
    ScoringError,
    exact_lse,
    lm_argmax,
    token_nll,
)
_binding_path = REPO_ROOT / "kernels/output_scoring/cuda/output_scoring.py"
_spec = importlib.util.spec_from_file_location("core_eval_scoring_test_binding", _binding_path)
os_cuda = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = os_cuda
_spec.loader.exec_module(os_cuda)
CandidateBoundsError = os_cuda.CandidateBoundsError
OutputScoringError = os_cuda.OutputScoringError
UnsupportedBackendError = os_cuda.UnsupportedBackendError
build_candidate_pairs = os_cuda.build_candidate_pairs
candidate_scores = os_cuda.candidate_scores
check_pair_bounds = os_cuda.check_pair_bounds
cuda_available = os_cuda.cuda_available
exact_lm_argmax = os_cuda.exact_lm_argmax
exact_state_lse = os_cuda.exact_state_lse
exact_token_nll = os_cuda.exact_token_nll
plan_candidate_scores = os_cuda.plan_candidate_scores
plan_exact_token_nll = os_cuda.plan_exact_token_nll

CUDA_PRESENT = cuda_available()
requires_cuda = pytest.mark.skipif(
    not CUDA_PRESENT,
    reason="no CUDA device on this host (hardware skip, NOT a correctness result; "
    "no CUDA execution is authorized for S2a/S2b)",
)


def load_ext():
    """Load the extension on CUDA hosts and propagate build failures."""
    return os_cuda._get_extension()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_weight(vocab_pad=11, d=8, valid=7, bias=True, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(vocab_pad, d, generator=g).to(dtype)
    if vocab_pad > valid:
        w[valid:] = float("nan")  # padded rows must never be read
    b = torch.randn(vocab_pad, generator=g).to(dtype) if bias else None
    if b is not None and vocab_pad > valid:
        b[valid:] = float("nan")
    return w, b


def variable_count_batch():
    """4 questions with variable choice counts [1, 3, 2, 4], each sharing one
    unique predictor state; returns (state_of_question, counts, targets)."""
    state_of_question = torch.tensor([0, 2, 1, 3], dtype=torch.long)  # non-monotonic on purpose
    counts = torch.tensor([1, 3, 2, 4], dtype=torch.long)
    targets = torch.tensor([0, 5, 2, 6, 1, 3, 4, 0, 2, 6], dtype=torch.long)  # sum = 10
    return state_of_question, counts, targets


# ---------------------------------------------------------------------------
# CPU: pair building with variable choice counts (repeat counts as tensor)
# ---------------------------------------------------------------------------

def test_build_candidate_pairs_variable_counts():
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    assert states.dtype == torch.long and tgt.dtype == torch.long
    # repeat_interleave with the counts tensor: question 1 (state 2) repeated 3x etc.
    assert states.tolist() == [0, 2, 2, 2, 1, 1, 3, 3, 3, 3]
    assert tgt.tolist() == targets.tolist()
    # list inputs and tensor repeat counts agree
    s2, t2 = build_candidate_pairs(soq.tolist(), counts.tolist(), targets.tolist())
    assert torch.equal(s2, states) and torch.equal(t2, tgt)
    # explicit repeat_interleave with a tensor repeats matches
    assert torch.equal(states, torch.repeat_interleave(soq, counts))


def test_build_candidate_pairs_zero_count_question():
    soq = torch.tensor([0, 1, 2])
    counts = torch.tensor([2, 0, 1])  # middle question has no options
    targets = torch.tensor([4, 5, 6])
    states, tgt = build_candidate_pairs(soq, counts, targets)
    assert states.tolist() == [0, 0, 2]
    assert tgt.tolist() == [4, 5, 6]


def test_build_candidate_pairs_rejects_bad_shapes():
    with pytest.raises(OutputScoringError):
        build_candidate_pairs([0, 1], [1], [0])  # length mismatch
    with pytest.raises(OutputScoringError):
        build_candidate_pairs([0], [2], [0])  # sum(counts) != len(targets)
    with pytest.raises(OutputScoringError):
        build_candidate_pairs([0], [-1], [])  # negative count
    with pytest.raises(OutputScoringError):
        build_candidate_pairs([0], [1], [[0]])  # targets must be 1D


# ---------------------------------------------------------------------------
# CPU: candidate shapes and rank-only routing
# ---------------------------------------------------------------------------

def test_candidate_plan_shapes():
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    plan = plan_candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=7)
    assert plan.n_pairs == 10 and plan.n_states == 4 and plan.hidden_dim == 8
    assert plan.valid_vocab == 7 and plan.has_bias
    assert plan.backend == "unsupported"  # CPU tensors here
    plan0 = plan_candidate_scores(hidden, w, torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    assert plan0.n_pairs == 0


def test_rank_only_routing_never_touches_logsumexp(monkeypatch):
    """The CPU-routable composition of the rank-only path (pair building +
    planning + bounds) must not invoke any full-vocab normalization."""
    def boom(*a, **k):
        raise AssertionError("logsumexp must not be called in rank-only mode")

    monkeypatch.setattr(torch, "logsumexp", boom)
    monkeypatch.setattr(torch, "softmax", boom)
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    plan = plan_candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=7, softcap=30.0)
    check_pair_bounds(states, tgt, plan.n_states, plan.valid_vocab)


# ---------------------------------------------------------------------------
# CPU: routing / dispatch
# ---------------------------------------------------------------------------

def test_candidate_scores_rejects_cpu_tensors_without_dispatch(monkeypatch):
    monkeypatch.delenv("CORE_EVAL_OUTPUT_SCORING_SO", raising=False)
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    with pytest.raises(UnsupportedBackendError, match="CUDA"):
        candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=7)


def test_extension_load_error_is_clear_without_toolchain(monkeypatch):
    monkeypatch.delenv("CORE_EVAL_OUTPUT_SCORING_SO", raising=False)
    monkeypatch.setattr(os_cuda, "_ext", None)
    monkeypatch.setattr(os_cuda, "_ext_key", None)
    if shutil.which("nvcc") is not None:
        pytest.skip("nvcc present; build path would be exercised instead")
    with pytest.raises(RuntimeError, match="nvcc|CORE_EVAL_OUTPUT_SCORING_SO"):
        os_cuda._get_extension()


# ---------------------------------------------------------------------------
# CPU: bounds + mixed-dtype contract
# ---------------------------------------------------------------------------

def test_check_pair_bounds_valid_and_pad_boundary():
    states = torch.tensor([0, 3, 1])
    targets = torch.tensor([0, 6, 3])  # 6 == valid_vocab - 1 is the last valid row
    check_pair_bounds(states, targets, n_states=4, valid_vocab=7)
    with pytest.raises(CandidateBoundsError, match="trimmed valid vocab"):
        check_pair_bounds(states, torch.tensor([0, 7, 3]), 4, 7)  # first padded row
    with pytest.raises(CandidateBoundsError):
        check_pair_bounds(states, torch.tensor([0, 10, 3]), 4, 7)  # deep in the pad
    with pytest.raises(CandidateBoundsError):
        check_pair_bounds(torch.tensor([0, 4, 1]), targets, 4, 7)  # state == n_states
    with pytest.raises(CandidateBoundsError):
        check_pair_bounds(torch.tensor([0, -1, 1]), targets, 4, 7)


def test_plan_mixed_dtype_contract():
    w, b = make_weight(dtype=torch.bfloat16)
    hidden = torch.randn(4, 8)  # fp32 hidden, bf16 weight -> promote to fp32 compute
    states = torch.tensor([0, 1])
    targets = torch.tensor([0, 1])
    plan = plan_candidate_scores(hidden, w, states, targets, compute_dtype=None, output_dtype=torch.float32)
    assert plan.compute_dtype == torch.float32  # promoted, not silently downcast
    plan = plan_candidate_scores(hidden, w, states, targets, compute_dtype=torch.bfloat16, output_dtype=torch.float32)
    assert plan.compute_dtype == torch.bfloat16 and plan.output_dtype == torch.float32
    # loss-downcast mixed precision is rejected, never silently cast
    with pytest.raises(OutputScoringError, match="lower precision"):
        plan_candidate_scores(hidden, w, states, targets, compute_dtype=torch.float32, output_dtype=torch.bfloat16)
    # unsupported precision
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, states, targets, compute_dtype=torch.int32)


def test_plan_validation_rejects_bad_inputs():
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    s = torch.tensor([0])
    t = torch.tensor([0])
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(torch.randn(4), w, s, t)  # hidden not 2D
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, torch.randn(7), s, t)  # weight not 2D
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, torch.randn(7, 9), s, t)  # dim mismatch
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, s, t, bias=torch.randn(5))  # bias length
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, s, t, valid_vocab=0)
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, s, t, valid_vocab=12)  # > V_pad
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, s, t, valid_vocab=2.5)
    for bad in (0.0, -1.0, float("nan"), float("inf"), "30", True):
        with pytest.raises(OutputScoringError):
            plan_candidate_scores(hidden, w, s, t, softcap=bad)
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, torch.tensor([0, 1]), t)  # numel mismatch
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, torch.tensor([[0]]), t)  # states not 1D
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, w, torch.tensor([0.5]), t)  # states not integer
    # quantized weight is rejected explicitly
    wq = torch.quantize_per_tensor(torch.randn(11, 8), 0.1, 0, torch.qint8)
    with pytest.raises(OutputScoringError):
        plan_candidate_scores(hidden, wq, s, t)
    # device mismatch
    with pytest.raises(OutputScoringError, match="same device"):
        plan_candidate_scores(hidden, w.to("meta"), s, t)


# ---------------------------------------------------------------------------
# CPU: the flat pair mapping equals the S1 rank path (candidate columns)
# ---------------------------------------------------------------------------

def test_pair_mapping_matches_s1_rank_candidate_columns():
    """The (states, targets) pairs this op consumes must select exactly the
    same candidate logits as the S1 rank-only path: one projection of the
    unique states against the unique candidate weight rows (full-head
    candidate columns), gathered at the pairs."""
    g = torch.Generator().manual_seed(7)
    U, d, V_pad, valid = 4, 8, 11, 7
    hidden = torch.randn(U, d, generator=g)
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=3)
    head = NativeHead(weight=w, bias=b, valid_vocab=valid, compute_dtype=torch.float32,
                      output_dtype=torch.float32, softcap=None)
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)

    # S1 reference: rank-mode score_questions over the same questions.
    questions = []
    off = 0
    for qi, n in enumerate(counts.tolist()):
        opts = tuple(
            OptionEvents(option=j, events=torch.tensor([[int(soq[qi]), int(targets[off + j])]]))
            for j in range(n)
        )
        questions.append(QuestionSpec(question_id=f"q{qi}", options=opts))
        off += n
    ref = score_questions(hidden, head, questions, mode="rank")

    # Full-head candidate columns (S1 candidate projection over unique rows),
    # gathered at our flat pairs — this is exactly what the CUDA kernel
    # computes per pair.
    used_states, s_inv = torch.unique(states, return_inverse=True)
    uniq_cands, c_inv = torch.unique(tgt, return_inverse=True)
    cols = head.project(hidden[used_states], rows=uniq_cands)  # (S, K) candidate columns
    pair_logits = cols[s_inv, c_inv]  # (E,)
    assert torch.allclose(pair_logits, -torch.cat(ref.option_scores), atol=1e-6)

    # And the S1 raw primitive candidate_logits over candidate rows agrees too.
    from flash_core_eval.scoring import candidate_logits
    raw = candidate_logits(hidden, head.weight[:valid], head.bias[:valid], rows=uniq_cands)
    assert torch.allclose(raw[s_inv, c_inv], pair_logits, atol=1e-6)


def test_pair_mapping_ties_and_variable_counts():
    """Composition-level tie check: duplicated candidate rows map to the same
    column, hence identical logits (first-wins-tie is the consumer's rule)."""
    d, V_pad, valid = 8, 6, 6
    g = torch.Generator().manual_seed(11)
    w = torch.randn(V_pad, d, generator=g)
    w[4] = w[1]  # duplicate candidate row -> exact tie
    b = torch.zeros(V_pad)
    hidden = torch.randn(2, d, generator=g)
    head = NativeHead(weight=w, bias=b, valid_vocab=valid)
    soq = torch.tensor([0, 1])
    counts = torch.tensor([3, 1])  # variable choice counts
    targets = torch.tensor([1, 4, 2, 0])  # question 0 ties between options 0 and 1
    states, tgt = build_candidate_pairs(soq, counts, targets)
    uniq_cands, c_inv = torch.unique(tgt, return_inverse=True)
    cols = head.project(hidden[states], rows=uniq_cands)
    pair_logits = cols[torch.arange(len(states)), c_inv]
    assert pair_logits[0] == pair_logits[1]  # bitwise tie, same column values
    plan = plan_candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=valid)
    assert plan.n_pairs == 4


# ---------------------------------------------------------------------------
# Prepared GPU tests — NOT executed here (no CUDA device/nvcc, no CUDA
# execution authorized).
# ---------------------------------------------------------------------------

@requires_cuda
def test_gpu_parity_vs_s1_candidate_columns_fp32():
    ext = load_ext()
    g = torch.Generator(device="cuda").manual_seed(0)
    U, d, V_pad, valid = 5, 64, 12, 9
    hidden = torch.randn(U, d, generator=g, device="cuda")
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=1)
    w, b = w.cuda(), b.cuda()
    head = NativeHead(weight=w, bias=b, valid_vocab=valid)
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    states, tgt = states.cuda(), tgt.cuda()

    res = candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=valid,
                           compute_dtype=torch.float32, output_dtype=torch.float32)
    assert res.logits.device.type == "cuda" and res.logits.dtype == torch.float32
    assert res.logits.shape == (10,)

    used_states, s_inv = torch.unique(states, return_inverse=True)
    uniq_cands, c_inv = torch.unique(tgt, return_inverse=True)
    ref = head.project(hidden[used_states], rows=uniq_cands)[s_inv, c_inv]
    assert torch.allclose(res.logits, ref, atol=1e-5, rtol=1e-5)


@requires_cuda
def test_gpu_padded_vocab_rows_never_projected():
    ext = load_ext()
    U, d, V_pad, valid = 3, 32, 10, 6
    g = torch.Generator(device="cuda").manual_seed(2)
    hidden = torch.randn(U, d, generator=g, device="cuda")
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=5)  # pad rows are NaN
    w, b = w.cuda(), b.cuda()
    targets = torch.tensor([0, 5, 3, 5, 1], device="cuda")  # only valid rows
    states = torch.tensor([0, 0, 1, 2, 2], device="cuda")
    res = candidate_scores(hidden, w, states, targets, bias=b, valid_vocab=valid)
    assert torch.isfinite(res.logits).all()  # NaN pad rows were never read


@requires_cuda
def test_gpu_bounds_error_flag_single_sync():
    ext = load_ext()
    U, d, V_pad, valid = 2, 16, 8, 5
    hidden = torch.randn(U, d, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=6)
    w = w.cuda()
    states = torch.tensor([0, 1], device="cuda")
    bad = torch.tensor([0, valid], device="cuda")  # first padded row -> reject
    with pytest.raises(CandidateBoundsError):
        candidate_scores(hidden, w, states, bad, valid_vocab=valid)
    bad_state = torch.tensor([U, 0], device="cuda")
    ok_t = torch.tensor([0, 1], device="cuda")
    with pytest.raises(CandidateBoundsError):
        candidate_scores(hidden, w, bad_state, ok_t, valid_vocab=valid)


@requires_cuda
def test_gpu_exact_ties_and_variable_choice_counts():
    ext = load_ext()
    d, V_pad, valid = 32, 8, 8
    g = torch.Generator(device="cuda").manual_seed(3)
    w = torch.randn(V_pad, d, generator=g, device="cuda")
    w[6] = w[2]  # duplicated candidate row
    hidden = torch.randn(3, d, generator=g, device="cuda")
    soq = torch.tensor([0, 1, 2], device="cuda")
    counts = torch.tensor([4, 1, 2], device="cuda")  # different choice counts
    targets = torch.tensor([2, 6, 0, 5, 1, 3, 7], device="cuda")
    states, tgt = build_candidate_pairs(soq, counts, targets)
    states, tgt = states.cuda(), tgt.cuda()
    res = candidate_scores(hidden, w, states, tgt, valid_vocab=valid)
    assert res.logits.shape == (7,)
    assert res.logits[0] == res.logits[1]  # bitwise tie from the duplicate row


@requires_cuda
@pytest.mark.parametrize("compute", [torch.bfloat16, torch.float16, torch.float32])
def test_gpu_mixed_dtype_bf16_softcap_bias_parity(compute):
    ext = load_ext()
    U, d, V_pad, valid, softcap = 4, 48, 13, 10, 30.0
    g = torch.Generator().manual_seed(4)
    hidden = torch.randn(U, d, generator=g).cuda()  # fp32 hidden, reduced compute
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=8, dtype=compute)
    w, b = w.cuda(), b.cuda()
    head = NativeHead(weight=w, bias=b, valid_vocab=valid, compute_dtype=compute,
                      output_dtype=torch.float32, softcap=softcap)
    soq, counts, targets = variable_count_batch()
    states, tgt = build_candidate_pairs(soq, counts, targets)
    states, tgt = states.cuda(), tgt.cuda()
    res = candidate_scores(hidden, w, states, tgt, bias=b, valid_vocab=valid,
                           compute_dtype=compute, output_dtype=torch.float32, softcap=softcap)
    assert res.logits.dtype == torch.float32
    used_states, s_inv = torch.unique(states, return_inverse=True)
    uniq_cands, c_inv = torch.unique(tgt, return_inverse=True)
    ref = head.project(hidden[used_states], rows=uniq_cands)[s_inv, c_inv]
    atol = 2e-2 if compute in (torch.bfloat16, torch.float16) else 1e-5
    assert torch.allclose(res.logits, ref, atol=atol, rtol=atol)
    # real nonzero softcap semantics: |logit| <= softcap and finite
    assert torch.isfinite(res.logits).all()
    assert bool((res.logits.abs() <= softcap + 1e-3).all())


# ===========================================================================
# S2b — exact conditional NLL / streamed normalization (TODO §10 S2b)
#
# CPU tests below run the exact ops through the portable torch mirror
# (backend "torch", recorded in the plan) and compare vs the S1/native
# reference.  Prepared GPU tests at the end of the file.
# ===========================================================================


def exact_pairs_batch():
    """Flat (state, target) pairs with repeated (shared) states AND differing
    states: 8 events over 4 unique states."""
    states = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3])
    targets = torch.tensor([0, 5, 2, 6, 1, 3, 4, 0])
    return states, targets


def questions_from_pairs(soq, counts, targets):
    """Build S1 QuestionSpecs (single-token options sharing one state per
    question) from the flat pair mapping — same layout as the S2a tests."""
    questions = []
    off = 0
    for qi, n in enumerate(counts.tolist()):
        opts = tuple(
            OptionEvents(option=j, events=torch.tensor([[int(soq[qi]), int(targets[off + j])]]))
            for j in range(n)
        )
        questions.append(QuestionSpec(question_id=f"q{qi}", options=opts))
        off += n
    return questions


# ---------------------------------------------------------------------------
# CPU: exact scoring plan and input validation
# ---------------------------------------------------------------------------

def test_exact_plan_shapes():
    states, targets = exact_pairs_batch()
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    plan = plan_exact_token_nll(hidden, w, states, targets, bias=b, valid_vocab=7, softcap=30.0)
    assert plan.backend == "torch"  # CPU tensors -> torch mirror (recorded)
    assert plan.n_pairs == 8
    plan0 = plan_exact_token_nll(hidden, w, torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    assert plan0.n_pairs == 0


def test_plan_exact_validation_rejects_bad_inputs():
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    s = torch.tensor([0])
    t = torch.tensor([0])
    with pytest.raises(OutputScoringError):
        plan_exact_token_nll(torch.randn(4), w, s, t)  # hidden not 2D
    with pytest.raises(OutputScoringError):
        plan_exact_token_nll(hidden, w, s, t, bias=torch.randn(5))  # bias length
    with pytest.raises(OutputScoringError):
        plan_exact_token_nll(hidden, w, s, t, valid_vocab=0)
    with pytest.raises(OutputScoringError):
        plan_exact_token_nll(hidden, w, s, t, valid_vocab=12)  # > V_pad
    for bad in (0.0, -1.0, float("nan"), float("inf"), "30", True):
        with pytest.raises(OutputScoringError):
            plan_exact_token_nll(hidden, w, s, t, softcap=bad)
    with pytest.raises(OutputScoringError):
        plan_exact_token_nll(hidden, w, torch.tensor([0.5]), t)  # non-integer states
    with pytest.raises(OutputScoringError):
        plan_exact_token_nll(hidden, w, torch.tensor([0, 1]), t)  # numel mismatch
    with pytest.raises(OutputScoringError, match="lower precision"):
        plan_exact_token_nll(hidden, w, s, t, compute_dtype=torch.float32, output_dtype=torch.bfloat16)
    with pytest.raises(OutputScoringError, match="same device"):
        plan_exact_token_nll(hidden, w.to("meta"), s, t)
    # unsupported (non cpu/cuda) device is rejected by the exact backend routing
    with pytest.raises(UnsupportedBackendError):
        plan_exact_token_nll(hidden.to("meta"), w.to("meta"), s.to("meta"), t.to("meta"))


def test_exact_cpu_mirror_bounds_enforced_host_side():
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    with pytest.raises(CandidateBoundsError):
        exact_token_nll(hidden, w, torch.tensor([0, 4]), torch.tensor([0, 1]), valid_vocab=7)  # state >= U
    with pytest.raises(CandidateBoundsError, match="trimmed valid vocab"):
        exact_token_nll(hidden, w, torch.tensor([0, 1]), torch.tensor([0, 7]), valid_vocab=7)  # padded row
    with pytest.raises(CandidateBoundsError):
        exact_token_nll(hidden, w, torch.tensor([0, -1]), torch.tensor([0, 1]), valid_vocab=7)


def test_exact_empty_batch():
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    res = exact_token_nll(hidden, w, torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long),
                          bias=b, valid_vocab=7)
    assert res.nll.shape == (0,) and res.lse.shape == (0,) and res.logits.shape == (0,)
    am = exact_lm_argmax(torch.empty(0, 8), w, valid_vocab=7)
    assert am.argmax.shape == (0,)
    ls = exact_state_lse(torch.empty(0, 8), w, valid_vocab=7)
    assert ls.lse.shape == (0,)


# ---------------------------------------------------------------------------
# CPU: exact parity vs S1/native — per-token NLL, LSE, trim/bias/softcap/BF16
# ---------------------------------------------------------------------------

def test_exact_token_nll_matches_s1_native_fp32():
    states, targets = exact_pairs_batch()
    w, b = make_weight()  # NaN pad rows [7, 11) must never be read
    hidden = torch.randn(4, 8, generator=torch.Generator().manual_seed(1))
    head = NativeHead(weight=w, bias=b, valid_vocab=7, compute_dtype=torch.float32,
                      output_dtype=torch.float32, softcap=None)
    res = exact_token_nll(hidden, w, states, targets, bias=b, valid_vocab=7)
    ref = token_nll(hidden, head, torch.stack([states, targets], dim=1))
    assert res.nll.dtype == torch.float32 and res.nll.shape == (8,)
    assert torch.allclose(res.nll, ref, atol=1e-6, rtol=1e-6)
    # one LSE per UNIQUE state, matching S1 exact_lse on exactly those states
    uniq = torch.unique(states)
    assert res.lse.shape == (int(uniq.numel()),)
    ref_lse = exact_lse(hidden[uniq], head)
    assert torch.allclose(res.lse, ref_lse, atol=1e-6, rtol=1e-6)
    # padded (NaN) rows never read -> finite outputs
    assert bool(torch.isfinite(res.nll).all()) and bool(torch.isfinite(res.logits).all())


@pytest.mark.parametrize("softcap", [30.0, 5.0])  # real nonzero softcap values
@pytest.mark.parametrize("compute", [torch.float32, torch.bfloat16])
def test_exact_trim_bias_softcap_bf16_vs_s1(softcap, compute):
    states, targets = exact_pairs_batch()
    w, b = make_weight(dtype=compute)  # NaN pad rows
    hidden = torch.randn(4, 8, generator=torch.Generator().manual_seed(2))
    head = NativeHead(weight=w, bias=b, valid_vocab=7, compute_dtype=compute,
                      output_dtype=torch.float32, softcap=softcap)
    res = exact_token_nll(hidden, w, states, targets, bias=b, valid_vocab=7,
                          compute_dtype=compute, output_dtype=torch.float32, softcap=softcap)
    ref = token_nll(hidden, head, torch.stack([states, targets], dim=1))
    tol = 1e-6 if compute == torch.float32 else 5e-2
    assert torch.allclose(res.nll, ref, atol=tol, rtol=tol)
    assert bool(torch.isfinite(res.nll).all())
    # real nonzero softcap semantics on the logits: |logit| <= softcap
    assert bool((res.logits.abs() <= softcap + 1e-3).all())
    assert res.plan.softcap == softcap and res.plan.has_bias and res.plan.valid_vocab == 7


def test_streamed_lse_and_argmax_chunk_invariance_vs_s1():
    """The streamed online LSE/argmax (mirror of the CUDA kernels) must not
    depend on the vocab chunk size and must match the S1 full-projection
    reference."""
    g = torch.Generator().manual_seed(9)
    U, d, V_pad, valid = 3, 8, 13, 11
    hidden = torch.randn(U, d, generator=g)
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=10)
    head = NativeHead(weight=w, bias=b, valid_vocab=valid, softcap=7.0)
    ref_lse = exact_lse(hidden, head)
    ref_am = lm_argmax(hidden, head)
    for chunk in (1, 3, 4096):
        lse = os_cuda._torch_state_lse(hidden, w, b, valid, 7.0, torch.float32, torch.float32, chunk=chunk)
        assert torch.allclose(lse, ref_lse, atol=1e-6, rtol=1e-6)
        am = os_cuda._torch_state_argmax(hidden, w, b, valid, 7.0, torch.float32, torch.float32, chunk=chunk)
        assert torch.equal(am, ref_am)


# ---------------------------------------------------------------------------
# CPU: shared-state LSE reuse + no full logsumexp
# ---------------------------------------------------------------------------

def test_exact_shared_state_lse_reuse(monkeypatch):
    """One question with 5 single-token candidates sharing ONE predictor
    state: exactly ONE LSE is executed and reused across all 5 targets (not
    repeated per expanded choice), via a streamed online reduction — no
    torch.logsumexp call."""
    def boom(*a, **k):
        raise AssertionError("torch.logsumexp must not be called: the LSE is streamed online")

    monkeypatch.setattr(torch, "logsumexp", boom)
    w, b = make_weight()
    hidden = torch.randn(2, 8, generator=torch.Generator().manual_seed(3))
    states = torch.tensor([1, 1, 1, 1, 1])  # all five candidates share state 1
    targets = torch.tensor([0, 2, 4, 6, 1])
    res = exact_token_nll(hidden, w, states, targets, bias=b, valid_vocab=7)
    assert res.lse.shape == (1,)  # one normalizer, reused for all 5 pairs
    assert res.logits.numel() == 5
    # nll[e] = lse[state[e]] - logit[e], all in the FP32 loss dtype
    assert torch.allclose(res.nll, res.lse[0] - res.logits, atol=1e-6)
    assert res.nll.dtype == torch.float32


# ---------------------------------------------------------------------------
# CPU: never cancel normalizers across differing states; winner + first ties
# ---------------------------------------------------------------------------

def test_exact_never_cancels_normalizers_across_states():
    """Counterexample: unnormalized target-logit ranking across DIFFERING
    states picks the wrong option; exact conditional NLL must not."""
    d, V_pad, valid = 4, 6, 6
    hidden = torch.zeros(2, d)
    hidden[0, 0] = 1.0
    hidden[1, 1] = 1.0
    w = torch.zeros(V_pad, d)
    w[0, 0] = 2.0    # logit(state0, target 0) = 2
    w[1, 1] = 5.0    # logit(state1, target 1) = 5  (> 2: unnormalized ranking picks option 1)
    w[5, 1] = 100.0  # huge logit on vocab 5 for state1 -> lse(state1) ~ 100
    b = torch.zeros(V_pad)
    head = NativeHead(weight=w, bias=b, valid_vocab=valid)
    states = torch.tensor([0, 1])
    targets = torch.tensor([0, 1])
    res = exact_token_nll(hidden, w, states, targets, bias=b, valid_vocab=valid)
    assert int(res.logits.argmax()) == 1  # unnormalized logits would pick option 1
    assert int(res.nll.argmin()) == 0     # exact NLL picks option 0 (normalizers differ)
    ref = token_nll(hidden, head, torch.stack([states, targets], dim=1))
    assert torch.allclose(res.nll, ref, atol=1e-6)
    q = [QuestionSpec(question_id="q0", options=(
        OptionEvents(option=0, events=torch.tensor([[0, 0]])),
        OptionEvents(option=1, events=torch.tensor([[1, 1]])),
    ))]
    s1 = score_questions(hidden, head, q, mode="exact")
    assert int(s1.winners[0]) == 0  # S1 exact agrees
    with pytest.raises(ScoringError):
        score_questions(hidden, head, q, mode="rank")  # rank mode refuses differing states


def test_exact_winner_first_tie_vs_s1():
    """Variable option counts incl. multi-token options; a duplicated weight
    row makes an exact tie -> the FIRST option wins; winners and per-event NLL
    agree with S1 exact mode."""
    g = torch.Generator().manual_seed(11)
    U, d, V_pad, valid = 4, 8, 9, 9
    hidden = torch.randn(U, d, generator=g)
    hidden[0] = torch.ones(d)  # make the crafted tie rows dominate for state 0
    w = torch.randn(V_pad, d, generator=g)
    w[1] = 0.5 * torch.ones(d)
    w[4] = w[1]              # duplicate row -> exact tie between targets 1 and 4
    w[2] = -0.5 * torch.ones(d)  # clearly worse than the tie
    b = torch.zeros(V_pad)
    head = NativeHead(weight=w, bias=b, valid_vocab=valid)
    q0 = QuestionSpec(question_id="q0", options=tuple(
        OptionEvents(option=j, events=torch.tensor([[0, t]])) for j, t in enumerate([1, 4, 2])
    ))
    q1 = QuestionSpec(question_id="q1", options=(
        OptionEvents(option=0, events=torch.tensor([[1, 0], [2, 3]])),  # multi-token option
        OptionEvents(option=1, events=torch.tensor([[2, 5], [3, 6]])),
    ))
    questions = [q0, q1]
    pairs = torch.cat([opt.events for q in questions for opt in q.options])
    states, targets = pairs[:, 0], pairs[:, 1]
    res = exact_token_nll(hidden, w, states, targets, bias=b, valid_vocab=valid)
    # reduce our per-event NLL to per-option means; argmin keeps the first on ties
    counts = torch.tensor([opt.events.shape[0] for q in questions for opt in q.options], dtype=torch.float32)
    slot = torch.repeat_interleave(torch.arange(len(counts)), counts.long())  # repeat counts as a tensor
    sums = torch.zeros(len(counts))
    sums.index_add_(0, slot, res.nll)
    means = sums / counts
    winners = []
    off = 0
    for q in questions:
        n = len(q.options)
        winners.append(int(means[off:off + n].argmin()))
        off += n
    s1 = score_questions(hidden, head, questions, mode="exact")
    assert winners == s1.winner_list()
    assert winners[0] == 0  # exact tie between options 0 and 1 -> first wins
    assert torch.allclose(res.nll, token_nll(hidden, head, pairs), atol=1e-6)


# ---------------------------------------------------------------------------
# CPU: LM argmax (no repeated transformer pass — consumes hidden states only)
# ---------------------------------------------------------------------------

def test_exact_lm_argmax_matches_s1_and_first_tie():
    g = torch.Generator().manual_seed(5)
    U, d, V_pad, valid = 3, 8, 10, 8
    hidden = torch.rand(U, d, generator=g) + 0.5  # positive rows
    w = 0.1 * torch.randn(V_pad, d, generator=g)
    w[8:] = float("nan")  # padded rows never read
    w[2] = 5.0 * torch.ones(d)
    w[6] = w[2]  # duplicate -> argmax tie between 2 and 6 -> FIRST (2) wins
    b = torch.zeros(V_pad)
    head = NativeHead(weight=w, bias=b, valid_vocab=valid, softcap=30.0)
    res = exact_lm_argmax(hidden, w, bias=b, valid_vocab=valid, softcap=30.0)
    ref = lm_argmax(hidden, head)
    assert res.argmax.dtype == torch.long and res.argmax.shape == (U,)
    assert torch.equal(res.argmax, ref)  # parity with the native projection argmax
    assert int(res.argmax[0]) == 2  # first index wins the exact tie


def test_exact_routing_cpu_uses_torch_mirror_never_loads_ext(monkeypatch):
    """CPU tensors route to the torch mirror (backend recorded); the CUDA
    extension is never loaded on this path; the S2a rank-only op is unchanged
    (still CUDA-only)."""
    monkeypatch.delenv("CORE_EVAL_OUTPUT_SCORING_SO", raising=False)

    def boom():
        raise AssertionError("extension must not be loaded on the torch (CPU) backend")

    monkeypatch.setattr(os_cuda, "_get_extension", boom)
    states, targets = exact_pairs_batch()
    w, b = make_weight()
    hidden = torch.randn(4, 8)
    res = exact_token_nll(hidden, w, states, targets, bias=b, valid_vocab=7)
    assert res.plan.backend == "torch" and res.nll.shape == (8,)
    am = exact_lm_argmax(hidden, w, bias=b, valid_vocab=7)
    assert am.plan.backend == "torch" and am.argmax.shape == (4,)
    ls = exact_state_lse(hidden, w, bias=b, valid_vocab=7)
    assert ls.plan.backend == "torch" and ls.lse.shape == (4,)
    # S2a rank-only op unchanged: CPU tensors still rejected, no dispatch
    with pytest.raises(UnsupportedBackendError, match="CUDA"):
        candidate_scores(hidden, w, states, targets, bias=b, valid_vocab=7)


# ---------------------------------------------------------------------------
# Prepared GPU tests — S2b exact ops — NOT executed here (no CUDA device/nvcc,
# no CUDA execution authorized).
# ---------------------------------------------------------------------------

@requires_cuda
def test_gpu_exact_token_nll_parity_one_lse_per_unique_state():
    ext = load_ext()
    g = torch.Generator(device="cuda").manual_seed(0)
    U, d, V_pad, valid, softcap = 6, 64, 20, 15, 30.0
    hidden = torch.randn(U, d, generator=g, device="cuda")
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=1, dtype=torch.bfloat16)  # NaN pad
    w, b = w.cuda(), b.cuda()
    head = NativeHead(weight=w, bias=b, valid_vocab=valid, compute_dtype=torch.bfloat16,
                      output_dtype=torch.float32, softcap=softcap)
    # 11 events over 5 unique states (state 0 shared by 3 candidates etc.)
    states = torch.tensor([0, 0, 0, 1, 1, 2, 3, 3, 4, 5, 5], device="cuda")
    targets = torch.tensor([0, 5, 2, 6, 14, 3, 4, 0, 9, 1, 7], device="cuda")
    res = exact_token_nll(hidden, w, states, targets, bias=b, valid_vocab=valid,
                          compute_dtype=torch.bfloat16, output_dtype=torch.float32, softcap=softcap)
    assert res.plan.backend == "cuda" and res.nll.device.type == "cuda"
    n_unique = int(torch.unique(states).numel())  # {0,1,2,3,4,5} -> 6
    assert n_unique == 6
    assert res.logits.numel() == states.numel() == 11
    assert res.lse.shape == (n_unique,)
    # parity vs S1/native per-token NLL (BF16 compute, FP32 loss, real softcap,
    # trimmed vocab with NaN pad rows never read); BF16 drift is measured, not
    # hidden (CPU mirror at d=64/V=33 measured max ~6.3e-2)
    ref = token_nll(hidden, head, torch.stack([states, targets], dim=1))
    assert torch.allclose(res.nll, ref, atol=2e-1, rtol=5e-2)
    assert bool(torch.isfinite(res.nll).all())
    ref_lse = exact_lse(hidden[torch.unique(states)], head)
    assert torch.allclose(res.lse, ref_lse, atol=2e-1, rtol=5e-2)
    # candidate winner parity vs S1 exact mode over shared-state questions
    soq = torch.tensor([0, 1, 2, 3, 4, 5], device="cuda")
    counts = torch.tensor([3, 2, 1, 2, 1, 2], device="cuda")
    tgt = torch.tensor([0, 5, 2, 6, 14, 3, 4, 0, 9, 1, 7], device="cuda")
    s2, t2 = build_candidate_pairs(soq, counts, tgt)
    res2 = exact_token_nll(hidden, w, s2, t2, bias=b, valid_vocab=valid,
                           compute_dtype=torch.bfloat16, output_dtype=torch.float32, softcap=softcap)
    questions = questions_from_pairs(soq.cpu(), counts.cpu(), tgt.cpu())
    s1 = score_questions(hidden, head, questions, mode="exact")
    ours = []
    off = 0
    for q in questions:
        n = len(q.options)
        ours.append(int(res2.nll[off:off + n].argmin()))  # argmin: first wins ties
        off += n
    assert ours == s1.winner_list()


@requires_cuda
@pytest.mark.parametrize("compute", [torch.float32, torch.bfloat16])
def test_gpu_exact_state_lse_parity_vs_s1(compute):
    ext = load_ext()
    U, d, V_pad, valid, softcap = 5, 48, 17, 12, 30.0
    g = torch.Generator(device="cuda").manual_seed(4)
    hidden = torch.randn(U, d, generator=g, device="cuda")
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=8, dtype=compute)
    w, b = w.cuda(), b.cuda()
    head = NativeHead(weight=w, bias=b, valid_vocab=valid, compute_dtype=compute,
                      output_dtype=torch.float32, softcap=softcap)
    res = exact_state_lse(hidden, w, bias=b, valid_vocab=valid, compute_dtype=compute,
                          output_dtype=torch.float32, softcap=softcap)
    ref = exact_lse(hidden, head)
    tol = 1e-6 if compute == torch.float32 else 5e-2
    assert torch.allclose(res.lse, ref, atol=tol, rtol=tol)
    assert res.plan.backend == "cuda" and res.lse.numel() == U
    assert bool(torch.isfinite(res.lse).all())  # NaN pad rows never read


@requires_cuda
def test_gpu_exact_lm_argmax_parity_and_first_tie():
    ext = load_ext()
    U, d, V_pad, valid = 4, 32, 10, 8
    g = torch.Generator(device="cuda").manual_seed(3)
    hidden = torch.rand(U, d, generator=g, device="cuda") + 0.5  # positive rows
    w = 0.1 * torch.randn(V_pad, d, generator=g, device="cuda")
    w[8:] = float("nan")
    w[2] = 5.0 * torch.ones(d, device="cuda")
    w[6] = w[2]  # duplicate row -> exact argmax tie between 2 and 6
    b = torch.zeros(V_pad, device="cuda")
    head = NativeHead(weight=w, bias=b, valid_vocab=valid, softcap=30.0)
    res = exact_lm_argmax(hidden, w, bias=b, valid_vocab=valid, softcap=30.0)
    ref = lm_argmax(hidden, head)
    assert torch.equal(res.argmax, ref)  # parity with the native projection argmax
    assert bool((res.argmax == 2).all())  # first (lowest) index wins the exact tie


@requires_cuda
def test_gpu_exact_bounds_error_flag_single_sync():
    ext = load_ext()
    U, d, V_pad, valid = 3, 16, 9, 6
    hidden = torch.randn(U, d, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0))
    w, b = make_weight(vocab_pad=V_pad, d=d, valid=valid, seed=6)
    w, b = w.cuda(), b.cuda()
    with pytest.raises(CandidateBoundsError):
        exact_token_nll(hidden, w, torch.tensor([0, U], device="cuda"),
                        torch.tensor([0, 1], device="cuda"), valid_vocab=valid)
    with pytest.raises(CandidateBoundsError, match="trimmed valid vocab"):
        exact_token_nll(hidden, w, torch.tensor([0, 1], device="cuda"),
                        torch.tensor([0, valid], device="cuda"), valid_vocab=valid)


def test_bf16_input_rounding_before_accumulation():
    hidden = torch.tensor([[1.003]])
    weight = torch.tensor([[1.0], [1.003]])
    result = os_cuda._torch_project_chunk(hidden, weight, None, None, torch.bfloat16, torch.float32)
    expected = torch.nn.functional.linear(hidden.bfloat16(), weight.bfloat16()).float()
    assert torch.equal(result, expected)
    candidate = os_cuda._torch_candidate_logits(
        hidden, weight, None, torch.tensor([0, 0]), torch.tensor([0, 1]),
        None, torch.bfloat16, torch.float32,
    )
    assert torch.equal(candidate, expected.flatten())
