"""CPU diagnostics for K1 mask-only and K2 sparse FA4 arms.

Full matrix comparisons retain independent scalar and L1 references across
unequal/one-token branches, unaligned boundaries, sibling/cross-question isolation,
windows and compact metadata reuse. Sparse diagnostics cover full/partial/skipped
tiles, padded tails, ascending/compact indices, SM90 tile sizes and GQA broadcast.
Malformed layouts, Q/K/V, scale/softcap/window and tampered metadata fail explicitly.

Captured-call diagnostics patch the device gate/loader only to inspect the ABI:
original Q/K/V views, native scale/softcap, mask and sparse arguments, aux scalars,
rejection before calls, and bound tensor identity. They provide no kernel parity
or performance evidence. Prepared GPU tests retain actual mask-only/sparse versus
L1 comparisons and require CUDA+FA4."""

from __future__ import annotations

from dataclasses import replace
from importlib import import_module
import sys

import pytest
import torch

from flash_core_eval.attention import build_visibility, shared_prefix_attn  # noqa: E402
from flash_core_eval.layout import Row, pack_shared_prefix  # noqa: E402
from flash_core_eval.attention import _import_fa4_glue

bm_module, sparse_attn = _import_fa4_glue()
package = import_module(sparse_attn.__package__)
sparse_tiles = import_module(f"{sparse_attn.__package__}.sparse_tiles")
NO_WINDOW = bm_module.NO_WINDOW
BranchMaskMetadata = bm_module.BranchMaskMetadata
branch_mask_mod = bm_module.branch_mask_mod
build_metadata = bm_module.build_metadata
expand_visibility = bm_module.expand_visibility
expand_visibility_from_metadata = bm_module.expand_visibility_from_metadata
fa4_available = bm_module.fa4_available
shared_prefix_attn_fa4 = bm_module.shared_prefix_attn_fa4
visibility_element = bm_module.visibility_element
window_scalar = bm_module.window_scalar
prepared_tile_metrics = sparse_attn.prepared_tile_metrics
shared_prefix_attn_fa4_sparse = sparse_attn.shared_prefix_attn_fa4_sparse
BlockSparseTensorsTorchView = sparse_tiles.BlockSparseTensorsTorchView
build_sparse_metadata = sparse_tiles.build_sparse_metadata
classify_tiles = sparse_tiles.classify_tiles
expand_sparse_visibility = sparse_tiles.expand_sparse_visibility
get_sparse_metadata = sparse_tiles.get_sparse_metadata
sm90_fwd_tile_size = sparse_tiles.sm90_fwd_tile_size
tile_stats = sparse_tiles.tile_stats
validate_sparse_metadata = sparse_tiles.validate_sparse_metadata

WINDOWS = [None, 1, 2, 3, 7, 100]


# ---------------------------------------------------------------------------
# Scenarios: realistic packed batches (via C3 pack_shared_prefix) plus
# hand-built adversarial segment tables (unaligned boundaries, one-token and
# unequal branches, positions that do NOT follow physical order).
# ---------------------------------------------------------------------------


def _rows_q1():
    # mc question, prompt [10,11,12,13]; all options share token 21 -> prefix 5
    p = [10, 11, 12, 13]
    return [
        Row("q1", 0, "mc", p + [21, 20], 4, 6, gold=0, task="t1"),
        Row("q1", 1, "mc", p + [21, 22], 4, 6, gold=0, task="t1"),
        Row("q1", 2, "mc", p + [21, 23, 24], 4, 7, gold=0, task="t1"),
    ]


def _rows_q2():
    # schema question with a ONE-TOKEN option
    p = [30, 31]
    return [
        Row("q2", 0, "schema", p + [40, 41], 2, 4, gold=1, task="t2"),
        Row("q2", 1, "schema", p + [42], 2, 3, gold=1, task="t2"),
    ]


def _row_q3():
    return Row("q3", 0, "lm", [50, 51, 52, 53, 54], 1, 5, gold=0, task="t3")


def _rows_q4():
    # empty answer span + short option
    p = [60, 61]
    return [
        Row("q4", 0, "mc", p, 1, 1, gold=0, task="t4"),
        Row("q4", 1, "mc", p + [62], 2, 3, gold=0, task="t4"),
    ]


def _batch_rows():
    # 4 rows per forward (laptop contract): one 3-branch mc question sharing a
    # prefix + one independent lm row from another question.
    return _rows_q1() + [_row_q3()]


def packed_scenarios():
    """(name, segments, positions) from real C3 packing (<=4 rows per batch)."""
    out = []
    b = pack_shared_prefix(_batch_rows())
    out.append(("packed-q1-3branches-plus-lm", b.segments, b.positions))
    b = pack_shared_prefix(_rows_q2() + _rows_q4())
    out.append(("packed-two-questions", b.segments, b.positions))
    b = pack_shared_prefix(_rows_q1())
    out.append(("packed-q1-only", b.segments, b.positions))
    b = pack_shared_prefix([_row_q3()])
    out.append(("packed-single-lm", b.segments, b.positions))
    b = pack_shared_prefix(_rows_q4())
    out.append(("packed-empty-span", b.segments, b.positions))
    return out


def hand_scenarios():
    """Adversarial hand-built (valid per C3/oracle) segment tables."""
    # unaligned boundaries: prefix 3, branches of len 1 / 2 / 4, one independent row
    segs = torch.tensor([[0, 3, 0], [3, 4, 3], [4, 6, 3], [6, 10, 3], [10, 12, 0]], dtype=torch.int32)
    pos = torch.tensor([0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 0, 1], dtype=torch.int32)
    a = ("hand-unaligned", segs, pos)
    # positions NOT in physical order / not starting at prefix_len (cropped-style
    # logical positions): predicate must follow positions, not packed indices
    segs = torch.tensor([[0, 2, 0], [2, 5, 2], [5, 8, 2]], dtype=torch.int32)
    pos = torch.tensor([0, 1, 7, 3, 9, 2, 0, 4], dtype=torch.int32)
    b = ("hand-odd-positions", segs, pos)
    # one-token branch next to a long sibling; single shared prefix
    segs = torch.tensor([[0, 1, 0], [1, 2, 1], [2, 9, 1]], dtype=torch.int32)
    pos = torch.tensor([0, 1, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
    c = ("hand-one-token-branch", segs, pos)
    # no shared prefix at all: two independent questions
    segs = torch.tensor([[0, 3, 0], [3, 6, 0]], dtype=torch.int32)
    pos = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int32)
    d = ("hand-no-prefix", segs, pos)
    return [a, b, c, d]


def all_scenarios():
    return packed_scenarios() + hand_scenarios()


# ---------------------------------------------------------------------------
# 1. Predicate parity vs the L1 oracle on full (T, T) matrices.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,segments,positions", all_scenarios())
@pytest.mark.parametrize("window", WINDOWS)
def test_expand_visibility_matches_oracle_full_matrix(name, segments, positions, window):
    got = expand_visibility(segments, positions, window=window)
    want = build_visibility(segments, positions, window=window)
    assert got.shape == want.shape == (int(positions.shape[0]),) * 2
    assert got.dtype == torch.bool and want.dtype == torch.bool
    assert torch.equal(got, want), f"predicate mismatch: scenario={name} window={window}"


def test_scalar_predicate_mirror_matches_vectorized_and_oracle():
    for name, segments, positions in all_scenarios():
        md = build_metadata(segments, positions)
        for window in WINDOWS:
            mat = expand_visibility_from_metadata(md, window)
            want = build_visibility(segments, positions, window=window)
            assert torch.equal(mat, want)
            w = window_scalar(window)
            T = md.T
            for q in range(T):
                for k in range(T):
                    assert visibility_element(
                        md.seg_id, md.seg_prefix_len, md.positions, w, q, k
                    ) == bool(mat[q, k]), (name, window, q, k)


# ---------------------------------------------------------------------------
# 2. Sibling + cross-question isolation in the expanded predicate.
# ---------------------------------------------------------------------------


def _seg_of(segments, T):
    seg_of = torch.full((T,), -1, dtype=torch.long)
    for s in range(segments.shape[0]):
        a, b = int(segments[s, 0]), int(segments[s, 1])
        if b > a:
            seg_of[a:b] = s
    return seg_of


@pytest.mark.parametrize("window", WINDOWS)
def test_sibling_and_cross_question_isolation_matrix(window):
    # packed batch with q1 (3 sibling branches sharing a prefix) + q3
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    T = int(pos.shape[0])
    vis = expand_visibility(segs, pos, window=window)
    seg_of = _seg_of(segs, T)
    pl_of_seg = segs[:, 2].long()
    # q1 group: row_segment for q1 rows are segments 1..3, prefix segment 0, pl=5
    q1_segs = [int(s) for s in b.row_segment[:3].tolist()]
    prefix_len = int(b.prefix_len)
    assert prefix_len > 0
    for q in range(T):
        sq = int(seg_of[q])
        pl_q = int(pl_of_seg[sq])
        for k in range(T):
            sk = int(seg_of[k])
            on_path = sk == sq or k < pl_q
            if not on_path:
                # sibling branch keys and other-question keys are never visible
                assert not bool(vis[q, k]), (q, k, sq, sk)
            else:
                causal = int(pos[k]) <= int(pos[q])
                win = window is None or (int(pos[q]) - int(pos[k])) < window
                assert bool(vis[q, k]) == (causal and win), (q, k)
    # explicit: for a query in q1 branch 0, every key of the sibling branches
    # (physical >= prefix_len, different segment) is masked
    q_in_b0 = int(segs[q1_segs[0], 0])
    for sib in q1_segs[1:]:
        a, bb = int(segs[sib, 0]), int(segs[sib, 1])
        assert not bool(vis[q_in_b0, a:bb].any())
    # ... while the shared prefix keys follow exactly causal+window on positions
    q0pos = int(pos[q_in_b0])
    want_prefix = [
        k for k in range(prefix_len)
        if int(pos[k]) <= q0pos and (window is None or q0pos - int(pos[k]) < window)
    ]
    assert [k for k in range(prefix_len) if bool(vis[q_in_b0, k])] == want_prefix
    # cross-question: q3 (independent row) sees only its own segment
    q3_seg = int(b.row_segment[-1])
    a, bb = int(segs[q3_seg, 0]), int(segs[q3_seg, 1])
    for q in range(a, bb):
        assert int(vis[q, a:bb].sum()) == sum(
            1 for k in range(a, bb) if int(pos[k]) <= int(pos[q]) and (window is None or int(pos[q]) - int(pos[k]) < window)
        )
        assert not bool(vis[q, :a].any()) and not bool(vis[q, bb:].any())


def test_perturbation_isolation_through_oracle():
    # GQA-shaped random tensors; perturbing V at keys invisible to a query must
    # not change that query's oracle output (bit-exact), while queries that do
    # see the perturbed keys must change.
    torch.manual_seed(0)
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    T = int(pos.shape[0])
    Hq, Hkv, D = 4, 2, 16  # GQA ratio 2
    q = torch.randn(T, Hq, D)
    k = torch.randn(T, Hkv, D)
    v = torch.randn(T, Hkv, D)
    for window in (None, 3):
        vis = expand_visibility(segs, pos, window=window)
        out0 = shared_prefix_attn(q, k, v, segments=segs, positions=pos, scale=0.31, softcap=30.0, window=window)
        seg_of = _seg_of(segs, T)
        q1_segs = [int(s) for s in b.row_segment[:3].tolist()]
        # a query in q1 branch 0: perturbing V at keys masked for q0 (sibling
        # branches + the other question) must not change q0's output (bit-exact)
        q0 = int(segs[q1_segs[0], 0])
        masked_for_q0 = torch.nonzero(~vis[q0]).flatten()
        assert masked_for_q0.numel() > 0
        v_pert = v.clone()
        v_pert[masked_for_q0] += 1000.0
        out1 = shared_prefix_attn(q, k, v_pert, segments=segs, positions=pos, scale=0.31, softcap=30.0, window=window)
        assert torch.equal(out0[q0], out1[q0]), "sibling/cross-question perturbation leaked into q0"
        # a query in q3 (independent row, other question) sees none of q1's keys;
        # perturbing keys masked for q3 (all of q1) must not change q3's output
        q3_seg = int(b.row_segment[-1])
        q3 = int(segs[q3_seg, 0])
        assert not bool(vis[q3, int(segs[q1_segs[0], 0]) : int(segs[q1_segs[-1], 1])].any())
        masked_for_q3 = torch.nonzero(~vis[q3]).flatten()
        v_pert3 = v.clone()
        v_pert3[masked_for_q3] += 1000.0
        out3 = shared_prefix_attn(q, k, v_pert3, segments=segs, positions=pos, scale=0.31, softcap=30.0, window=window)
        assert torch.equal(out0[q3], out3[q3]), "cross-question perturbation leaked into q3"
        # sanity: queries that DO see a q0-masked key change under the q0 perturbation
        changed = (out0 - out1).abs().amax(dim=(1, 2)) > 0
        assert bool(changed.any())


# ---------------------------------------------------------------------------
# 3. Metadata/aux tensors encode the same predicate; built once, reused.
# ---------------------------------------------------------------------------


def test_metadata_layout_and_predicate_encoding():
    for name, segments, positions in all_scenarios():
        md = build_metadata(segments, positions)
        T = int(positions.shape[0])
        assert isinstance(md, BranchMaskMetadata)
        assert md.T == T
        for t in (md.seg_id, md.seg_prefix_len, md.positions):
            assert t.dtype == torch.int32 and t.shape == (T,) and t.device.type == "cpu"
        assert len(md.aux_tensors()) == 3
        # aux slot contract
        seg = torch.as_tensor(segments).to(torch.long)
        seg_of = _seg_of(seg, T)
        assert torch.equal(md.seg_id.long(), seg_of.to(torch.int32).long())
        assert torch.equal(md.seg_prefix_len.long(), seg[:, 2][seg_of])
        assert torch.equal(md.positions.long(), torch.as_tensor(positions).to(torch.long))
        # metadata alone encodes the oracle predicate for every window
        for window in WINDOWS:
            got = expand_visibility_from_metadata(md, window)
            want = build_visibility(segments, positions, window=window)
            assert torch.equal(got, want), (name, window)


def test_metadata_reuse_across_layers_and_windows():
    b = pack_shared_prefix(_rows_q1() + [_row_q3()])
    md = build_metadata(b.segments, b.positions)  # once per batch
    ref_none = build_visibility(b.segments, b.positions, window=None)
    ref_w2 = build_visibility(b.segments, b.positions, window=2)
    assert torch.equal(expand_visibility_from_metadata(md, None), ref_none)
    assert torch.equal(expand_visibility_from_metadata(md, 2), ref_w2)
    # window travels as an int aux scalar, not baked into metadata
    assert window_scalar(None) == NO_WINDOW
    assert window_scalar(5) == 5
    # device move keeps the encoding (cpu->cpu here; gpu in the parity plan)
    md2 = build_metadata(b.segments, b.positions, device=torch.device("cpu"))
    assert torch.equal(expand_visibility_from_metadata(md2, None), ref_none)


# ---------------------------------------------------------------------------
# 4. Explicit rejection of missing semantics.
# ---------------------------------------------------------------------------


def test_rejects_bad_layouts():
    T = 6
    good_pos = torch.arange(T, dtype=torch.int32)
    bad_segments = [
        torch.tensor([[0, 3, 0], [4, 6, 0]], dtype=torch.int32),  # gap
        torch.tensor([[0, 4, 0], [3, 6, 0]], dtype=torch.int32),  # overlap
        torch.tensor([[1, 6, 0]], dtype=torch.int32),  # does not start at 0
        torch.tensor([[0, 6, 0]], dtype=torch.int32)[:, :2],  # wrong width
        torch.tensor([[0, 3, 3], [3, 6, 3]], dtype=torch.int32),  # root must have pl=0
        torch.tensor([[0, 2, 0], [2, 4, 2], [4, 6, 3]], dtype=torch.int32),  # unequal pl
        torch.tensor([[0, 3, 0], [2, 6, 3]], dtype=torch.int32),  # branch starts before prefix
    ]
    for seg in bad_segments:
        with pytest.raises(ValueError):
            expand_visibility(seg, good_pos)
        with pytest.raises(ValueError):
            build_visibility(seg, good_pos)  # oracle rejects the same inputs
    with pytest.raises(ValueError):
        expand_visibility(torch.tensor([[0, 6, 0]], dtype=torch.int32), torch.tensor([0, 1, -1, 3, 4, 5], dtype=torch.int32))
    with pytest.raises(ValueError):
        expand_visibility(torch.tensor([[0, 6, 0]], dtype=torch.int32), torch.arange(5, dtype=torch.int32))
    with pytest.raises(ValueError):
        expand_visibility(torch.tensor([[0, 6, 0]], dtype=torch.int32), torch.arange(6, dtype=torch.float32))


@pytest.mark.parametrize("bad_window", [0, -1, True, 1.5, "3"])
def test_rejects_bad_window(bad_window):
    seg = torch.tensor([[0, 4, 0]], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    with pytest.raises(ValueError):
        expand_visibility(seg, pos, window=bad_window)
    with pytest.raises(ValueError):
        build_visibility(seg, pos, window=bad_window)
    with pytest.raises(ValueError):
        window_scalar(bad_window)


def test_rejects_bad_qkv_and_layer_config():
    T, Hq, Hkv, D = 5, 4, 2, 16
    q = torch.randn(T, Hq, D)
    k = torch.randn(T, Hkv, D)
    v = torch.randn(T, Hkv, D)
    seg = torch.tensor([[0, T, 0]], dtype=torch.int32)
    pos = torch.arange(T, dtype=torch.int32)
    # shape / GQA / dtype mismatches
    with pytest.raises(ValueError):
        shared_prefix_attn_fa4(q[:, :3], k, v, segments=seg, positions=pos)  # Hq%Hkv!=0
    with pytest.raises(ValueError):
        shared_prefix_attn_fa4(q, k[:, :, :8], v, segments=seg, positions=pos)  # head dim mismatch
    with pytest.raises(ValueError):
        shared_prefix_attn_fa4(q, k[: T - 1], v, segments=seg, positions=pos)  # T mismatch
    with pytest.raises(ValueError):
        shared_prefix_attn_fa4(q, k, v.float(), segments=seg, positions=pos)  # dtype mismatch... (v fp32)
    with pytest.raises((ValueError, TypeError)):
        shared_prefix_attn_fa4(q, k, v.to(torch.float32), segments=seg, positions=pos)
    # fp32 on the FA4 path is rejected explicitly (bf16/fp16 only)
    with pytest.raises(ValueError, match="bf16/fp16"):
        shared_prefix_attn_fa4(
            q.float(), k.float(), v.float(), segments=seg, positions=pos
        )
    # bad head dim (not multiple of 8)
    with pytest.raises(ValueError, match="head_dim"):
        shared_prefix_attn_fa4(
            torch.randn(T, Hq, 12, dtype=torch.bfloat16),
            torch.randn(T, Hkv, 12, dtype=torch.bfloat16),
            torch.randn(T, Hkv, 12, dtype=torch.bfloat16),
            segments=seg,
            positions=pos,
        )
    # invalid scale / softcap
    for bad in (0, -1.0, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            shared_prefix_attn_fa4(q, k, v, segments=seg, positions=pos, scale=bad)
        with pytest.raises(ValueError):
            shared_prefix_attn_fa4(q, k, v, segments=seg, positions=pos, softcap=bad)
    # bad window
    with pytest.raises(ValueError):
        shared_prefix_attn_fa4(q, k, v, segments=seg, positions=pos, window=0)


def test_cute_can_resolve_branch_mask_validation():
    # CuTe replays "from . import _validation" via the parent package.
    assert package._validation is bm_module._validation
    if bm_module._HAVE_FA4_DSL:
        from cutlass.base_dsl.ast_preprocessor import DSLPreprocessor

        preprocessor = DSLPreprocessor(["cutlass"])
        scope = {}
        preprocessor.exec_imports(preprocessor._get_module_imports(branch_mask_mod), scope)
        assert scope["_validation"] is bm_module._validation


def test_fa4_entry_requires_cuda_and_install():
    # On this CPU-only box the FA4 entry must reject explicitly (no fake path).
    T, Hq, Hkv, D = 5, 2, 1, 64
    q = torch.randn(T, Hq, D, dtype=torch.bfloat16)
    k = torch.randn(T, Hkv, D, dtype=torch.bfloat16)
    v = torch.randn(T, Hkv, D, dtype=torch.bfloat16)
    seg = torch.tensor([[0, T, 0]], dtype=torch.int32)
    pos = torch.arange(T, dtype=torch.int32)
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            shared_prefix_attn_fa4(q, k, v, segments=seg, positions=pos)
    assert not fa4_available() or torch.cuda.is_available()
    # the DSL callback is not a fake Python mask: without the DSL it raises
    if not fa4_available():
        with pytest.raises(RuntimeError, match="CuTe-DSL"):
            branch_mask_mod(0, 0, 0, 0, None, [], (NO_WINDOW,))


def test_empty_T():
    seg = torch.zeros((0, 3), dtype=torch.int32)
    pos = torch.zeros((0,), dtype=torch.int32)
    assert expand_visibility(seg, pos).shape == (0, 0)
    assert torch.equal(expand_visibility(seg, pos), build_visibility(seg, pos))


# ---------------------------------------------------------------------------
# 5. Prepared (NOT executed here) GPU parity vs the pinned FA4 callable.
# ---------------------------------------------------------------------------

requires_fa4_gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and fa4_available()),
    reason="PREPARED isolated GPU parity (H100/SM90, pinned FA4 callable) — not executed in this CPU-only task",
)


@requires_fa4_gpu
def test_fa4_gpu_parity_prepared():
    """Prepared parity: pinned FA4 mask-only op vs L1 oracle on GPU.

    Runs only where CUDA + the pinned FA4 DSL exist (see gpu_parity_plan.md):
    BF16, head dims 64/128, MHA (Hq=Hkv=2) and GQA (Hq=2, Hkv=1 / Hq=4, Hkv=2),
    actual scale/softcap/window, sibling perturbation isolation.
    """
    torch.manual_seed(0)
    b = pack_shared_prefix(_batch_rows())
    T = int(b.positions.shape[0])
    for D in (64, 128):
        for Hq, Hkv in ((2, 2), (2, 1), (4, 2)):
            q = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
            for window in (None, 3):
                for softcap in (None, 30.0):
                    out_fa4 = shared_prefix_attn_fa4(
                        q, k, v,
                        segments=b.segments, positions=b.positions,
                        scale=0.17, softcap=softcap, window=window,
                    )
                    out_ref = shared_prefix_attn(
                        q.float(), k.float(), v.float(),
                        segments=b.segments, positions=b.positions,
                        scale=0.17, softcap=softcap, window=window,
                    )
                    assert out_fa4.shape == (T, Hq, D)
                    assert torch.allclose(out_fa4.float(), out_ref, atol=2e-2, rtol=2e-2), (
                        D, Hq, Hkv, window, softcap, (out_fa4.float() - out_ref).abs().max().item()
                    )
    # sibling perturbation isolation on GPU: perturb V at keys masked for q0
    vis = expand_visibility(b.segments, b.positions, window=None)
    q0 = int(b.segments[int(b.row_segment[0]), 0])
    masked = torch.nonzero(~vis[q0]).flatten().cpu()
    D, Hq, Hkv = 64, 2, 1
    q = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
    out0 = shared_prefix_attn_fa4(q, k, v, segments=b.segments, positions=b.positions)
    v2 = v.clone()
    v2[masked.to("cuda")] += 1000.0
    out1 = shared_prefix_attn_fa4(q, k, v2, segments=b.segments, positions=b.positions)
    assert torch.allclose(out0[q0], out1[q0], atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# K2a — sparse tile metadata (CPU-verifiable, matches BlockSparseTensorsTorch).
# ---------------------------------------------------------------------------

TILE_SIZES = [(1, 1), (2, 3), (3, 2), (4, 4), (5, 7), (8, 8), (16, 16), (192, 128), (128, 144)]


def test_sm90_tile_size_mapping():
    # mirror of interface.py::_tile_size_fwd_sm90, arch 9.x, causal=local=False
    # (mask_mod forces them off), head_dim_v == head_dim
    expected = {
        8: (192, 128),
        64: (192, 128),
        96: (192, 144),
        128: (128, 128),
        136: (128, 112),
        192: (128, 112),
        256: (128, 80),
    }
    for D, want in expected.items():
        got = sm90_fwd_tile_size(D)
        assert got == want, (D, got, want)
        # self-consistency with the block_size[0] feedback into the heuristic
        assert sm90_fwd_tile_size(D, sparse_block_size_q=got[0]) == got
    for bad in (0, 7, 12, 264, True, 64.0, "64"):
        with pytest.raises(ValueError):
            sm90_fwd_tile_size(bad)


@pytest.mark.parametrize("name,segments,positions", all_scenarios())
@pytest.mark.parametrize("window", WINDOWS)
@pytest.mark.parametrize("tile_m,tile_n", TILE_SIZES)
def test_sparse_expansion_exactly_equals_token_level_oracle(name, segments, positions, window, tile_m, tile_n):
    meta = build_sparse_metadata(segments, positions, tile_m=tile_m, tile_n=tile_n, window=window)
    # structural interface validation passes (also re-run explicitly)
    validate_sparse_metadata(meta, segments, positions, window=window)
    T = int(torch.as_tensor(positions).shape[0])
    got = expand_sparse_visibility(meta, segments=segments, positions=positions, window=window)
    want_oracle = build_visibility(segments, positions, window=window)  # L1 independent
    want_k1 = expand_visibility(segments, positions, window=window)  # K1 predicate
    assert torch.equal(want_oracle, want_k1)
    assert got.shape == (T, T) and got.dtype == torch.bool
    assert torch.equal(got, want_oracle), (
        f"sparse expansion mismatch: scenario={name} window={window} tile=({tile_m},{tile_n}) "
        f"diff={(got ^ want_oracle).sum().item()}"
    )
    # no allowed pair skipped / no forbidden pair admitted, at tile granularity:
    full_lists, mask_lists = meta.tile_lists()
    for m in range(meta.num_m_blocks):
        q0, q1 = m * tile_m, min((m + 1) * tile_m, T)
        seen = set(full_lists[m]) | set(mask_lists[m])
        for n in range(meta.num_n_blocks):
            k0, k1 = n * tile_n, min((n + 1) * tile_n, T)
            sub = want_oracle[q0:q1, k0:k1]
            if n in full_lists[m]:
                assert bool(sub.all()), ("full tile admits a forbidden pair", name, window, m, n)
            elif n in mask_lists[m]:
                assert 0 < int(sub.sum()) < sub.numel(), ("partial tile degenerate", name, window, m, n)
            else:
                assert not bool(sub.any()), ("skipped tile hides an allowed pair", name, window, m, n)
            if bool(sub.any()):
                assert n in seen, ("allowed pair in a skipped tile", name, window, m, n)


def test_sparse_metadata_structure_block_size_and_interface_view():
    for name, segments, positions in all_scenarios():
        for window in (None, 3):
            meta = build_sparse_metadata(segments, positions, tile_m=4, tile_n=3, window=window)
            T = int(torch.as_tensor(positions).shape[0])
            M = (T + 3) // 4
            N = (T + 2) // 3
            assert meta.block_size == (4, 3)
            assert meta.num_m_blocks == M and meta.num_n_blocks == N
            # fixed-length interface shapes: (B=1, H=1 broadcast, M[, E]) int32
            assert meta.mask_block_cnt.shape == (1, 1, M) and meta.mask_block_cnt.dtype == torch.int32
            assert meta.mask_block_idx.shape[:3] == (1, 1, M) and meta.mask_block_idx.dtype == torch.int32
            assert 1 <= meta.mask_block_idx.shape[3] <= N  # compact E allowed (<= N)
            assert meta.full_block_cnt.shape == (1, 1, M)
            assert meta.full_block_idx.shape[:3] == (1, 1, M) and 1 <= meta.full_block_idx.shape[3] <= N
            # head dim 1: broadcast; required for pack_gqa (GQA), harmless for MHA
            assert meta.mask_block_cnt.shape[1] == 1 and meta.mask_block_idx.shape[1] == 1
            # varlen-only fields stay None on the single packed sequence path
            assert meta.cu_total_m_blocks is None and meta.cu_block_idx_offsets is None
            view = meta.as_block_sparse_tensors_torch()
            assert view.mask_block_cnt is meta.mask_block_cnt
            assert view.full_block_idx is meta.full_block_idx
            assert view.block_size == (4, 3)
            assert view.cu_total_m_blocks is None and view.spt is None
            # field names/order match upstream BlockSparseTensorsTorch
            assert type(view).__name__ == "BlockSparseTensorsTorchView"
            assert view._fields[:7] == (
                "mask_block_cnt", "mask_block_idx", "full_block_cnt", "full_block_idx",
                "cu_total_m_blocks", "cu_block_idx_offsets", "block_size",
            )
            # device move keeps values (cpu->cpu here)
            meta2 = meta.to(torch.device("cpu"))
            assert torch.equal(meta2.mask_block_idx, meta.mask_block_idx)
            assert expand_sparse_visibility(meta2, segments=segments, positions=positions) .shape == (T, T)


def test_tile_stats_counts_and_metadata_compact_vs_dense():
    # multi-question packed batch: tiles spanning questions/siblings exist
    b = pack_shared_prefix(_rows_q2() + _rows_q4())
    meta = build_sparse_metadata(b.segments, b.positions, tile_m=3, tile_n=3, window=2)
    st = tile_stats(meta)
    assert st["total_tiles"] == st["num_m_blocks"] * st["num_n_blocks"]
    assert st["executed_tiles"] == st["full_tiles"] + st["partial_tiles"]
    assert st["skipped_tiles"] == st["total_tiles"] - st["executed_tiles"]
    # cross-question tiles are skipped or partial, never full
    assert st["skipped_tiles"] > 0 and st["partial_tiles"] > 0
    # compact: metadata int32 entries far below a dense (T,T) mask
    assert st["metadata_int32_entries"] < st["dense_mask_entries"]
    # larger synthetic layout: 10 independent rows of length 10 (T=100)
    segs = torch.tensor([[10 * i, 10 * i + 10, 0] for i in range(10)], dtype=torch.int32)
    pos = torch.tensor([j for _ in range(10) for j in range(10)], dtype=torch.int32)
    meta = build_sparse_metadata(segs, pos, tile_m=16, tile_n=16, window=None)
    st = tile_stats(meta)
    assert st["T"] == 100 and st["total_tiles"] == 7 * 7
    assert torch.equal(
        expand_sparse_visibility(meta, segments=segs, positions=pos),
        build_visibility(segs, pos),
    )
    # causal-only: roughly half the tiles execute; metadata stays O(tiles), not O(T^2)
    assert st["executed_tiles"] < st["total_tiles"]
    assert st["metadata_int32_entries"] < st["dense_mask_entries"] // 10


def test_head_dim_mapping_and_config_errors():
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    for D, want in ((64, (192, 128)), (96, (192, 144)), (128, (128, 128))):
        meta = build_sparse_metadata(segs, pos, head_dim=D, window=2)
        assert meta.block_size == want
        assert torch.equal(
            expand_sparse_visibility(meta, segments=segs, positions=pos, window=2),
            build_visibility(segs, pos, window=2),
        )
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos, head_dim=64, tile_m=4, tile_n=4)  # both forms
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos)  # neither form
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos, tile_m=0, tile_n=4)
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos, tile_m=4, tile_n=-2)
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos, tile_m=2.5, tile_n=4)
    with pytest.raises(ValueError):
        build_sparse_metadata(segs, pos, head_dim=12)  # not multiple of 8
    for bad_window in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            build_sparse_metadata(segs, pos, tile_m=4, tile_n=4, window=bad_window)


def test_gqa_head_broadcast_metadata_is_head_independent():
    # visibility is head-independent -> a single (1,1,M,...) set broadcasts over
    # all heads; with pack_gqa the interface requires head dim == 1
    b = pack_shared_prefix(_batch_rows())
    meta = build_sparse_metadata(b.segments, b.positions, tile_m=4, tile_n=4, window=None)
    assert meta.mask_block_cnt.shape[1] == 1 and meta.mask_block_idx.shape[1] == 1
    assert torch.equal(
        expand_sparse_visibility(meta, segments=b.segments, positions=b.positions),
        build_visibility(b.segments, b.positions),
    )
    # and it drives the GQA oracle identically (Hq=4, Hkv=2)
    torch.manual_seed(1)
    T = int(b.positions.shape[0])
    q = torch.randn(T, 4, 16)
    k = torch.randn(T, 2, 16)
    v = torch.randn(T, 2, 16)
    out = shared_prefix_attn(q, k, v, segments=b.segments, positions=b.positions, scale=0.5)
    assert out.shape == (T, 4, 16)


def test_diagnostics_cannot_mutate_another_schedule(captured_fa4_call):
    seg, pos = _sparse_sibling_tile_layout()
    original = pos.clone()
    md = package.build_metadata(seg, pos)
    tiles = package.get_sparse_metadata(seg, pos, head_dim=128)
    md.positions.zero_()
    assert torch.equal(pos, original)
    tiles.mask_block_cnt.zero_()
    fresh = package.get_sparse_metadata(seg, pos, head_dim=128)
    assert torch.equal(expand_sparse_visibility(fresh, segments=seg, positions=pos),
                       build_visibility(seg, pos))
    package.shared_prefix_attention(*_bf16_qkv(len(pos), 2, 1, 128), segments=seg, positions=pos)
    kw = captured_fa4_call["kwargs"]
    assert torch.equal(kw["aux_tensors"][2], pos)
    assert torch.equal(kw["block_sparse_tensors"].mask_block_cnt, fresh.mask_block_cnt)


def test_validate_rejects_tampered_metadata():
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    meta = build_sparse_metadata(segs, pos, tile_m=4, tile_n=4, window=2)
    validate_sparse_metadata(meta, segs, pos, window=2)

    def tampered(**kw):
        m = replace(meta, **kw)
        with pytest.raises(ValueError):
            validate_sparse_metadata(m, segs, pos, window=2)

    # count beyond E
    cnt = meta.mask_block_cnt.clone()
    cnt[0, 0, 0] = meta.mask_block_idx.shape[3] + 1
    tampered(mask_block_cnt=cnt)
    # out-of-range n_block
    idx = meta.mask_block_idx.clone()
    idx[0, 0, 0, 0] = meta.num_n_blocks + 5
    tampered(mask_block_idx=idx)
    # unsorted list (tail block must be last for mask_seqlen)
    idx = meta.mask_block_idx.clone()
    c = int(meta.mask_block_cnt[0, 0, 0])
    if c >= 2:
        idx[0, 0, 0, 0], idx[0, 0, 0, 1] = idx[0, 0, 0, 1], idx[0, 0, 0, 0]
        tampered(mask_block_idx=idx)
    # nonzero padding past cnt
    idx = meta.mask_block_idx.clone()
    idx[0, 0, 0, -1] = 1 if int(meta.mask_block_cnt[0, 0, 0]) < idx.shape[3] else 0
    if int(meta.mask_block_cnt[0, 0, 0]) < idx.shape[3]:
        tampered(mask_block_idx=idx)
    # same n_block in full and mask lists
    fc = int(meta.full_block_cnt[0, 0, 0])
    mc = int(meta.mask_block_cnt[0, 0, 0])
    if fc > 0 and mc > 0:
        fidx = meta.full_block_idx.clone()
        midx = meta.mask_block_idx.clone()
        fidx[0, 0, 0, 0] = midx[0, 0, 0, 0]
        tampered(full_block_idx=fidx)
    # wrong window baked in
    tampered(window=None)
    # varlen fields set on the fixed-length path
    tampered(cu_total_m_blocks=torch.tensor([0, meta.num_m_blocks], dtype=torch.int32))
    # wrong block_size
    tampered(block_size=(4, 8))
    # fp32 tensors
    tampered(mask_block_cnt=meta.mask_block_cnt.float())


def test_sparse_invocation_requires_sm90_tiles_and_broadcast_heads():
    seg, pos = _sparse_sibling_tile_layout()
    meta = build_sparse_metadata(seg, pos, head_dim=128)
    for invalid, match in (
        (replace(meta, block_size=(128, 64)), "tile_n"),
        (replace(meta, block_size=(64, 128)), "tile_m"),
        (replace(meta, mask_block_cnt=meta.mask_block_cnt.expand(1, 2, -1)), "head dim"),
        (replace(meta, mask_block_idx=meta.mask_block_idx.to("meta")), "device"),
    ):
        with pytest.raises(ValueError, match=match):
            sparse_attn.validate_sparse_for_invocation(
                invalid, seg, pos, T=len(pos), head_dim=128, device="cpu"
            )


def test_sparse_empty_and_single_token():
    seg = torch.zeros((0, 3), dtype=torch.int32)
    pos = torch.zeros((0,), dtype=torch.int32)
    meta = build_sparse_metadata(seg, pos, tile_m=4, tile_n=4)
    assert meta.num_m_blocks == 0 and meta.mask_block_cnt.shape == (1, 1, 0)
    assert expand_sparse_visibility(meta, segments=seg, positions=pos).shape == (0, 0)
    assert torch.equal(
        expand_sparse_visibility(meta, segments=seg, positions=pos), build_visibility(seg, pos)
    )
    # single token, standalone row
    seg = torch.tensor([[0, 1, 0]], dtype=torch.int32)
    pos = torch.tensor([0], dtype=torch.int32)
    for tm, tn in ((1, 1), (128, 128)):
        meta = build_sparse_metadata(seg, pos, tile_m=tm, tile_n=tn, window=1)
        assert tile_stats(meta)["executed_tiles"] == 1
        assert torch.equal(
            expand_sparse_visibility(meta, segments=seg, positions=pos, window=1),
            build_visibility(seg, pos, window=1),
        )


def test_window_turns_diagonal_tiles_partial():
    # one standalone row of length 8; tile (2,2): without window all causal
    # tiles are full except the diagonal ones; with window=2 the diagonal
    # tiles stay partial and far-left tiles may become skipped
    seg = torch.tensor([[0, 8, 0]], dtype=torch.int32)
    pos = torch.arange(8, dtype=torch.int32)
    full_none = build_sparse_metadata(seg, pos, tile_m=2, tile_n=2, window=None)
    full_w2 = build_sparse_metadata(seg, pos, tile_m=2, tile_n=2, window=2)
    st_none, st_w2 = tile_stats(full_none), tile_stats(full_w2)
    assert st_none["partial_tiles"] > 0  # diagonal tiles need the element mask
    assert st_w2["skipped_tiles"] > st_none["skipped_tiles"]  # window skips far tiles
    for meta, w in ((full_none, None), (full_w2, 2)):
        assert torch.equal(
            expand_sparse_visibility(meta, segments=seg, positions=pos, window=w),
            build_visibility(seg, pos, window=w),
        )


# ---------------------------------------------------------------------------
# K2b — sparse execution connected to the pinned FA4 op (CPU routing tests +
# PREPARED GPU parity).  The capturing fake below is NOT a fake kernel: it only
# records the exact call the entry point makes to the pinned flash_attn_func.
# ---------------------------------------------------------------------------


@pytest.fixture
def captured_fa4_call(monkeypatch):
    """Patch the FA4 device gate + loader with a capturing fake (CPU routing).

    Proves on CPU which arguments/kwargs the entry points pass to the pinned
    ``flash_attn.cute.interface.flash_attn_func``; the real numerical GPU
    parity stays in the PREPARED skip-marked test below.
    """
    from types import SimpleNamespace

    class Int32(int):
        pass

    captured = {"called": False, "calls": 0, "scalar_type": Int32}
    monkeypatch.setattr(bm_module, "cutlass", SimpleNamespace(Int32=Int32))

    def fake_flash_attn_func(q_, k_, v_, **kwargs):
        captured["called"] = True
        captured["calls"] += 1
        captured["q"] = q_
        captured["k"] = k_
        captured["v"] = v_
        captured["kwargs"] = kwargs
        return q_  # (1, T, H, D) view; the entry point squeezes it back

    monkeypatch.setattr(bm_module, "_require_sm90_cuda", lambda q: None)
    monkeypatch.setattr(bm_module, "_load_fa4_flash_attn_func", lambda: fake_flash_attn_func)
    monkeypatch.setattr(bm_module, "_softcap_with_aux_scalars", lambda cap: cap)
    return captured


def _bf16_qkv(T, Hq, Hkv, D, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(T, Hq, D, generator=g).to(torch.bfloat16)
    k = torch.randn(T, Hkv, D, generator=g).to(torch.bfloat16)
    v = torch.randn(T, Hkv, D, generator=g).to(torch.bfloat16)
    return q, k, v


@pytest.mark.parametrize("Hq,Hkv", [(2, 2), (2, 1), (4, 2)])
def test_k2b_sparse_invocation_selects_block_sparse_tensors_plus_mask_mod(captured_fa4_call, Hq, Hkv):
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    T = int(pos.shape[0])
    D = 64  # SM90 tile (192, 128)
    q, k, v = _bf16_qkv(T, Hq, Hkv, D)
    out = shared_prefix_attn_fa4_sparse(
        q, k, v, segments=segs, positions=pos, scale=0.17, softcap=30.0, window=3
    )
    assert out.shape == (T, Hq, D)
    cap = captured_fa4_call
    assert cap["called"]
    # original contiguous unique Q/K/V passed as (1, T, H, D) views — no copy
    assert cap["q"].shape == (1, T, Hq, D) and cap["q"].data_ptr() == q.data_ptr()
    assert cap["k"].shape == (1, T, Hkv, D) and cap["k"].data_ptr() == k.data_ptr()
    assert cap["v"].shape == (1, T, Hkv, D) and cap["v"].data_ptr() == v.data_ptr()
    kw = cap["kwargs"]
    # sparse scheduling metadata AND the element mask mod are both passed
    bst = kw["block_sparse_tensors"]
    assert isinstance(bst, BlockSparseTensorsTorchView)
    meta = get_sparse_metadata(segs, pos, head_dim=D, window=3)
    tile_m, tile_n = sm90_fwd_tile_size(D)
    assert bst.block_size == (tile_m, tile_n)  # SM90: block_size[1]==tile_n, block_size[0] % tile_m == 0
    assert torch.equal(bst.mask_block_cnt, meta.mask_block_cnt)
    assert torch.equal(bst.mask_block_idx, meta.mask_block_idx)
    assert torch.equal(bst.full_block_cnt, meta.full_block_cnt)
    assert torch.equal(bst.full_block_idx, meta.full_block_idx)
    assert bst.cu_total_m_blocks is None and bst.cu_block_idx_offsets is None
    assert kw["mask_mod"] is bm_module.branch_mask_mod
    # native parameters preserved
    assert kw["causal"] is False and kw["pack_gqa"] is None
    assert kw["softmax_scale"] == 0.17 and kw["softcap"] is None and kw["score_mod"] == 30.0
    # K1 batch aux tensors + per-layer window aux scalar
    md = build_metadata(segs, pos)
    assert len(kw["aux_tensors"]) == 3
    for got, want in zip(kw["aux_tensors"], md.aux_tensors()):
        assert torch.equal(got, want)
    assert tuple(kw["aux_scalars"]) == (window_scalar(3),)
    assert type(kw["aux_scalars"][0]) is captured_fa4_call["scalar_type"]


def test_k2b_mask_only_arm_shares_path_without_block_sparse_tensors(captured_fa4_call):
    # the K1 mask-only hypothesis is preserved as a separate arm: same shared
    # invocation path, but NO block_sparse_tensors (masked tiles still execute)
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    T = int(pos.shape[0])
    q, k, v = _bf16_qkv(T, 2, 1, 64)
    out = shared_prefix_attn_fa4(
        q, k, v, segments=segs, positions=pos, scale=0.17, softcap=30.0, window=3
    )
    assert out.shape == q.shape
    kw = captured_fa4_call["kwargs"]
    assert captured_fa4_call["called"]
    assert "block_sparse_tensors" not in kw
    assert kw["mask_mod"] is bm_module.branch_mask_mod
    assert kw["causal"] is False and kw["pack_gqa"] is None
    assert kw["softmax_scale"] == 0.17 and kw["softcap"] is None and kw["score_mod"] == 30.0
    assert tuple(kw["aux_scalars"]) == (window_scalar(3),)
    assert type(kw["aux_scalars"][0]) is captured_fa4_call["scalar_type"]
    assert len(kw["aux_tensors"]) == 3


def test_k2b_invocation_rejects_bad_input_before_any_call(captured_fa4_call):
    b = pack_shared_prefix(_batch_rows())
    segs, pos = b.segments, b.positions
    T = int(pos.shape[0])
    D = 64
    q, k, v = _bf16_qkv(T, 2, 1, D)

    def assert_rejects(exc, match, **call_kw):
        captured_fa4_call["called"] = False
        with pytest.raises(exc, match=match):
            shared_prefix_attn_fa4_sparse(q, k, v, segments=segs, positions=pos, **call_kw)
        assert not captured_fa4_call["called"], "rejected input must not reach the FA4 callable"

    base = dict(scale=0.17, window=3)
    # bad Q/K/V / layer config still rejected on the sparse path
    captured_fa4_call["called"] = False
    with pytest.raises(ValueError, match="bf16/fp16"):
        shared_prefix_attn_fa4_sparse(
            q.float(), k.float(), v.float(), segments=segs, positions=pos
        )
    assert not captured_fa4_call["called"]
    assert_rejects(ValueError, "scale", **{**base, "scale": 0})
    assert_rejects(ValueError, "window", **{**base, "window": 0})
    with pytest.raises(ValueError, match="head_dim"):
        q12 = torch.randn(T, 2, 12, dtype=torch.bfloat16)
        shared_prefix_attn_fa4_sparse(
            q12, torch.randn(T, 1, 12, dtype=torch.bfloat16), torch.randn(T, 1, 12, dtype=torch.bfloat16),
            segments=segs, positions=pos,
        )
    assert not captured_fa4_call["called"]
    # sanity: the valid call DOES reach the callable
    shared_prefix_attn_fa4_sparse(q, k, v, segments=segs, positions=pos, scale=0.17, window=3)
    assert captured_fa4_call["called"]


def _two_root_layout():
    seg = [[0, 3, 0, -1], [3, 5, 3, 0], [5, 8, 3, 0],
           [8, 12, 0, -1], [12, 15, 4, 3], [15, 17, 4, 3]]
    pos = [0, 1, 2, 3, 4, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 4, 5]
    return torch.tensor(seg), torch.tensor(pos)


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("left", [None, 0, 2])
def test_public_shapes_share_one_sparse_call(captured_fa4_call, fixed, left):
    seg, pos = _two_root_layout()
    if fixed:
        # Two complete 8-token rows. The varlen case keeps the ninth token.
        seg[-1, 1] -= 1
        pos = pos[:-1]
    qkv = _bf16_qkv(len(pos), 2, 1, 128)
    opts = dict(segments=seg, softmax_scale=0.17,
                window_size=(None, None) if left is None else (left, 0))
    if fixed:
        inputs = [x.view(2, 8, *x.shape[1:]) for x in qkv]
        out = package.shared_prefix_attn_func(*inputs, positions=pos.view(2, 8), **opts)
    else:
        inputs = qkv
        cu = torch.tensor([0, 8, 17], dtype=torch.int32)
        out = package.shared_prefix_attn_varlen_func(*inputs, cu, positions=pos, **opts)
    assert torch.equal(out, inputs[0]) and out.data_ptr() == inputs[0].data_ptr()
    assert captured_fa4_call["calls"] == 1
    for name, x in zip(("q", "k", "v"), qkv):
        view = captured_fa4_call[name]
        assert view.shape == (1, *x.shape) and view.data_ptr() == x.data_ptr()
    kw = captured_fa4_call["kwargs"]
    assert kw["softmax_scale"] == 0.17 and kw["softcap"] is None
    assert kw["mask_mod"] is branch_mask_mod and "score_mod" not in kw
    window = None if left is None else left + 1
    assert kw["aux_scalars"] == (window_scalar(window),)
    assert torch.equal(_captured_visibility(kw), build_visibility(seg, pos, window=window))


def _captured_visibility(kw):
    window, = kw["aux_scalars"]
    window = None if window == NO_WINDOW else int(window)
    ids, prefix, logical, roots = kw["aux_tensors"]
    md = BranchMaskMetadata(ids, prefix, logical, len(ids), roots)
    blocks = kw["block_sparse_tensors"]
    assert blocks.cu_total_m_blocks is blocks.cu_block_idx_offsets is None
    meta = sparse_tiles.SparseTileMetadata(*blocks[:4], blocks.block_size, len(ids), window)
    return expand_sparse_visibility(meta, md)


@pytest.mark.parametrize("hkv,left,cap", [(2, None, 0.0), (1, 2, 1.5)])
def test_public_numerics_match_compact_attention(captured_fa4_call, monkeypatch, hkv, left, cap):
    """CPU arithmetic with the actual sparse lists and mask inputs, outside CuTe."""
    def cpu_attention(q, k, v, **kw):
        visible = _captured_visibility(kw)
        q, k, v = (x.float().transpose(1, 2) for x in (q, k, v))
        logits = q @ k.transpose(-2, -1) * kw["softmax_scale"]
        if "score_mod" in kw:  # capture fixture returns the requested softcap
            c = kw["score_mod"]
            logits = c * torch.tanh(logits / c)
        weights = logits.masked_fill(~visible, -torch.inf).softmax(-1)
        return (weights @ v).transpose(1, 2).contiguous()

    monkeypatch.setattr(bm_module, "_load_fa4_flash_attn_func", lambda: cpu_attention)
    seg, pos = _two_root_layout()
    seg[-1, 1] = 16
    pos = pos[:16]
    qkv = _bf16_qkv(16, 2, hkv, 128)
    old = dict(scale=0.17, window=None if left is None else left + 1, softcap=cap or None)
    new = dict(segments=seg, softmax_scale=0.17, softcap=cap,
               window_size=(None, None) if left is None else (left, 0))
    bound = package.bind_shared_prefix_attn(seg, pos, device="cpu", sparse=True)
    direct = shared_prefix_attn_fa4_sparse(*qkv, segments=seg, positions=pos, **old)
    fixed = package.shared_prefix_attn_func(
        *(x.view(2, 8, *x.shape[1:]) for x in qkv), positions=pos.view(2, 8), **new)
    cu = torch.tensor([0, 8, 16], dtype=torch.int32)
    varlen = package.shared_prefix_attn_varlen_func(*qkv, cu, positions=pos, **new)
    assert torch.equal(fixed.flatten(0, 1), direct) and torch.equal(varlen, direct)
    assert torch.equal(bound(*qkv, **old), direct)
    ref = shared_prefix_attn(*(x.float() for x in qkv), segments=seg, positions=pos, **old)
    torch.testing.assert_close(direct, ref)


@pytest.mark.parametrize("fixed", [False, True])
def test_batch_boundaries_reject_crossing_segments_and_links(captured_fa4_call, fixed):
    qkv = _bf16_qkv(8, 2, 2, 128)
    if fixed:
        entry = package.shared_prefix_attn_func
        args = [x.view(2, 4, 2, 128) for x in qkv]
        pos = torch.arange(8).view(2, 4)
    else:
        entry = package.shared_prefix_attn_varlen_func
        args = (*qkv, torch.tensor([0, 4, 8], dtype=torch.int32))
        pos = torch.arange(8)
    for seg in ([[0, 8, 0, -1]], [[0, 4, 0, -1], [4, 8, 4, 0]]):
        with pytest.raises(ValueError, match="batch boundary"):
            entry(*args, segments=seg, positions=pos)
    with pytest.raises(TypeError, match="mask_metadata"):
        entry(*args, segments=[[0, 4, 0, -1], [4, 8, 0, -1]], positions=pos, mask_metadata=None)
    assert not captured_fa4_call["called"]


def test_public_interfaces_reject_ambiguous_layouts(captured_fa4_call):
    seg, pos = _two_root_layout()
    q, k, v = _bf16_qkv(len(pos), 2, 1, 128)
    cu = torch.tensor([0, 8, 17], dtype=torch.int32)
    entry = package.shared_prefix_attn_varlen_func
    for bad in (cu.long(), cu[1:], cu[:-1], cu[:, None], cu[[0, 2, 1, 2]]):
        with pytest.raises(ValueError, match="cu_seqlens"):
            entry(q, k, v, bad, segments=seg, positions=pos)
    with pytest.raises(ValueError, match="contiguous"):
        entry(q.transpose(1, 2), k, v, cu, segments=seg, positions=pos)
    with pytest.raises(ValueError, match="segments"):
        entry(q, k, v, cu, segments=seg[:, :3], positions=pos)
    with pytest.raises(ValueError, match="window_size"):
        entry(q, k, v, cu, segments=seg, positions=pos, window_size=(2, 1))
    with pytest.raises(ValueError, match="positions"):
        package.shared_prefix_attn_func(q[None], k[None], v[None], segments=seg, positions=pos)
    assert not captured_fa4_call["called"]


def test_direct_entries_reject_stale_metadata_before_dispatch(captured_fa4_call):
    # A full lower-left tile in one sequence would expose an entire unrelated root.
    seg = [[0, 128, 0, -1], [128, 256, 0, -1]]
    pos = torch.arange(128).repeat(2)
    stale = get_sparse_metadata([[0, 256, 0, -1]], torch.arange(256), head_dim=128)
    leaked = expand_sparse_visibility(stale, segments=seg, positions=pos)
    assert (leaked & ~build_visibility(seg, pos)).sum() == 128**2
    for entry in (package.shared_prefix_attention, package.shared_prefix_attn_fa4_sparse):
        with pytest.raises(TypeError, match="sparse_metadata"):
            entry(*_bf16_qkv(256, 2, 1, 128), segments=seg, positions=pos, sparse_metadata=stale)

    # Same T, wrong token ownership for both roots and siblings.
    seg, pos = _two_root_layout()
    stale = build_metadata([[0, 17, 0, -1]], torch.arange(17))
    assert (expand_visibility_from_metadata(stale) & ~build_visibility(seg, pos)).sum() == 84
    for entry, key in ((package.shared_prefix_attn_fa4, "metadata"),
                       (package.shared_prefix_attn_fa4_sparse, "mask_metadata")):
        with pytest.raises(TypeError, match=key):
            entry(*_bf16_qkv(17, 2, 1, 128), segments=seg, positions=pos, **{key: stale})
    assert not captured_fa4_call["called"]


def test_position_range_checked_before_narrowing_and_reuse(captured_fa4_call):
    seg = [[0, 2, 0, -1]]
    qkv = _bf16_qkv(2, 2, 1, 128)
    pos = [0, NO_WINDOW - 1]
    assert expand_visibility(seg, pos)[1, 0]
    assert not expand_visibility(seg, pos, window=NO_WINDOW - 1)[1, 0]
    with pytest.raises(ValueError):
        window_scalar(NO_WINDOW)
    get_sparse_metadata(seg, [0, 0], head_dim=128)
    for bad in (-1, NO_WINDOW, 2**31, 2**32):
        with pytest.raises(ValueError, match="positions"):
            get_sparse_metadata(seg, [0, bad], head_dim=128)
        with pytest.raises(ValueError, match="positions"):
            package.bind_shared_prefix_attn(seg, [0, bad], device="cpu")
        for entry in (package.shared_prefix_attn_fa4, package.shared_prefix_attn_fa4_sparse):
            with pytest.raises(ValueError, match="positions"):
                entry(*qkv, segments=seg, positions=[0, bad])
    assert not captured_fa4_call["called"]


@pytest.mark.parametrize("name,segments,positions", all_scenarios())
@pytest.mark.parametrize("window", [None, 2, 3])
@pytest.mark.parametrize("tile_m,tile_n", [(4, 4), (8, 8)])
def test_k2b_prepared_tile_metrics_executed_vs_allowed_pairs(name, segments, positions, window, tile_m, tile_n):
    meta = build_sparse_metadata(segments, positions, tile_m=tile_m, tile_n=tile_n, window=window)
    m = prepared_tile_metrics(meta, segments, positions, window=window)
    vis = build_visibility(segments, positions, window=window)  # L1 independent oracle
    # theoretical allowed pairs = exact visible (q, k) pairs
    assert m["theoretical_allowed_pairs"] == int(vis.sum())
    assert m["total_pairs"] == meta.T * meta.T
    # executed = full + partial; skipped tiles contain zero allowed pairs and
    # every allowed pair sits in an executed tile (exact expansion equality)
    assert m["executed_tiles"] == m["full_tiles"] + m["partial_tiles"]
    assert m["skipped_tiles"] == m["total_tiles"] - m["executed_tiles"]
    assert torch.equal(
        expand_sparse_visibility(meta, segments=segments, positions=positions, window=window), vis
    )
    # padded executed-tile pair upper bound covers all allowed pairs
    assert m["executed_tile_pairs"] >= m["theoretical_allowed_pairs"]
    # metadata stays compact vs a dense (T, T) mask
    assert m["metadata_int32_entries"] <= m["dense_mask_entries"]
    if m["theoretical_allowed_pairs"] > 0:
        assert m["executed_tile_pairs_over_allowed"] >= 1.0
    # PREPARED metric line for the report (visible with pytest -s)
    print(
        f"\nK2b PREPARED metrics scenario={name} window={window} tile=({tile_m},{tile_n}) "
        f"T={m['T']} total_tiles={m['total_tiles']} executed={m['executed_tiles']} "
        f"(full={m['full_tiles']} partial={m['partial_tiles']}) skipped={m['skipped_tiles']} "
        f"allowed_pairs={m['theoretical_allowed_pairs']} executed_tile_pairs={m['executed_tile_pairs']} "
        f"metadata_int32={m['metadata_int32_entries']} dense={m['dense_mask_entries']}"
    )


def test_k2b_prepared_metrics_sm90_head_dim_tiles():
    # SM90-realistic configs (tile from head_dim via _tile_size_fwd_sm90):
    # with T below one tile everything is a single partial tile; use a bigger
    # synthetic multi-question layout so skipping is visible at SM90 tiles.
    segs = torch.tensor([[16 * i, 16 * i + 16, 0] for i in range(16)], dtype=torch.int32)  # 16 independent rows, T=256
    pos = torch.tensor([j for _ in range(16) for j in range(16)], dtype=torch.int32)
    for D, (tm, tn) in ((64, (192, 128)), (128, (128, 128))):
        meta = build_sparse_metadata(segs, pos, head_dim=D, window=None)
        assert meta.block_size == (tm, tn)
        m = prepared_tile_metrics(meta, segs, pos, window=None)
        assert m["executed_tiles"] < m["total_tiles"]  # cross-row tiles skipped
        assert torch.equal(
            expand_sparse_visibility(meta, segments=segs, positions=pos),
            build_visibility(segs, pos),
        )
        print(f"\nK2b PREPARED metrics SM90 head_dim={D} tile=({tm},{tn}): {m}")


@requires_fa4_gpu
def test_fa4_sparse_gpu_parity_prepared():
    """PREPARED three-way parity on the same Q/K/V (H100/SM90, pinned FA4):

    sparse (:func:`shared_prefix_attn_fa4_sparse`, block_sparse_tensors +
    mask_mod) vs mask-only (:func:`shared_prefix_attn_fa4`) vs the L1 Torch
    oracle, BF16, head dims 64/128, MHA + GQA, actual scale/softcap/window,
    plus sibling-perturbation isolation on the sparse arm and the executed
    tile counts vs theoretical allowed pairs.  Runs only where CUDA + the
    pinned FA4 DSL exist (see gpu_parity_plan.md).
    """
    torch.manual_seed(0)
    segs, pos = _sparse_sibling_tile_layout()
    T = int(pos.shape[0])
    for D in (64, 128):
        for Hq, Hkv in ((2, 2), (2, 1)):
            q = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
            for window in (None, 3):
                for softcap in (None, 30.0):
                    out_sparse = shared_prefix_attn_fa4_sparse(
                        q, k, v, segments=segs, positions=pos, scale=0.17, softcap=softcap,
                        window=window,
                    )
                    out_mask = shared_prefix_attn_fa4(
                        q, k, v, segments=segs, positions=pos, scale=0.17, softcap=softcap,
                        window=window,
                    )
                    out_ref = shared_prefix_attn(
                        q.float(), k.float(), v.float(), segments=segs, positions=pos,
                        scale=0.17, softcap=softcap, window=window,
                    )
                    assert out_sparse.shape == (T, Hq, D) == out_mask.shape
                    assert torch.allclose(out_sparse.float(), out_ref, atol=2e-2, rtol=2e-2), (
                        "sparse vs oracle", D, Hq, Hkv, window, softcap,
                        (out_sparse.float() - out_ref).abs().max().item(),
                    )
                    assert torch.allclose(out_mask.float(), out_ref, atol=2e-2, rtol=2e-2), (
                        "mask-only vs oracle", D, Hq, Hkv, window, softcap,
                    )
                    assert torch.allclose(out_sparse.float(), out_mask.float(), atol=1e-2, rtol=1e-2), (
                        "sparse vs mask-only", D, Hq, Hkv, window, softcap,
                        (out_sparse.float() - out_mask.float()).abs().max().item(),
                    )
    # PREPARED metrics on GPU config: executed tiles vs theoretical allowed pairs
    meta = build_sparse_metadata(segs, pos, head_dim=64, window=None)
    print("\nK2b PREPARED tile metrics (256-token-two-sibling-layout, head_dim=64):",
          prepared_tile_metrics(meta, segs, pos, window=None))
    # sibling perturbation isolation on the sparse arm: perturb V at keys
    # masked for a q1-branch query -> that query's sparse output unchanged
    vis = expand_visibility(segs, pos, window=None)
    q0 = int(segs[1, 0])
    masked = torch.nonzero(~vis[q0]).flatten().cpu()
    D, Hq, Hkv = 64, 2, 1
    q = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(T, Hkv, D, device="cuda", dtype=torch.bfloat16)
    out0 = shared_prefix_attn_fa4_sparse(q, k, v, segments=segs, positions=pos)
    v2 = v.clone()
    v2[masked.to("cuda")] += 1000.0
    out1 = shared_prefix_attn_fa4_sparse(q, k, v2, segments=segs, positions=pos)
    assert torch.allclose(out0[q0], out1[q0], atol=1e-5, rtol=1e-5)


def test_softcap_callback_accepts_mask_aux_scalars(monkeypatch):
    import types

    def native_factory(cap):
        def native(scores, batch, head, q_idx, kv_idx, seqlen, aux_tensors):
            return cap * torch.tanh(scores / cap)
        return native

    utils = types.ModuleType("flash_attn.cute.utils")
    utils.create_softcap_scoremod = native_factory
    monkeypatch.setitem(sys.modules, "flash_attn.cute.utils", utils)
    monkeypatch.setattr(bm_module, "cute", types.SimpleNamespace(jit=lambda fn: fn), raising=False)
    scores = torch.tensor([-2., 0., 3.])
    callback = bm_module._softcap_with_aux_scalars(2.)
    assert torch.equal(callback(scores, 0, 0, 0, 0, None, [], (7,)),
                       native_factory(2.)(scores, 0, 0, 0, 0, None, []))


def _sparse_sibling_tile_layout():
    segments = torch.tensor([[0, 1, 0], [1, 128, 1], [128, 256, 1]], dtype=torch.int32)
    positions = torch.tensor([0] + list(range(1, 128)) + list(range(1, 129)), dtype=torch.int32)
    return segments, positions


def test_sparse_sibling_tile_layout():
    segments, positions = _sparse_sibling_tile_layout()
    metadata = build_sparse_metadata(segments, positions, head_dim=128)
    assert (metadata.tile_m, metadata.tile_n) == (128, 128)
    full_count = int(metadata.full_block_cnt[0, 0, 0])
    mask_count = int(metadata.mask_block_cnt[0, 0, 0])
    assert 1 not in metadata.full_block_idx[0, 0, 0, :full_count]
    assert 1 not in metadata.mask_block_idx[0, 0, 0, :mask_count]
    visibility = expand_visibility(segments, positions)
    assert not visibility[1:128, 128:256].any()


def test_sparse_scheduler_excludes_position_gaps_even_when_bounds_overlap():
    segments = torch.tensor([[0, 2, 0], [2, 4, 2]])
    positions = torch.tensor([3, 4, 0, 7])
    meta = build_sparse_metadata(segments, positions, tile_m=2, tile_n=2, window=2)
    full, masked = meta.tile_lists()
    assert 0 not in full[1] and 0 not in masked[1]
    assert torch.equal(
        expand_sparse_visibility(meta, segments=segments, positions=positions),
        build_visibility(segments, positions, window=2),
    )


@pytest.mark.parametrize("sparse", [False, True])
def test_bound_batch_owns_layout_and_reuses_validated_metadata(captured_fa4_call, monkeypatch, sparse):
    batch = pack_shared_prefix(_batch_rows())
    seg, pos = batch.segments.clone(), batch.positions.clone()
    q, k, v = _bf16_qkv(len(pos), 2, 1, 64)
    standalone = shared_prefix_attn_fa4_sparse if sparse else shared_prefix_attn_fa4
    standalone(q, k, v, segments=seg, positions=pos, window=3)
    expected = [tensor.clone() for tensor in captured_fa4_call["kwargs"]["aux_tensors"]]
    schedules = []

    def track(*args, **kwargs):
        schedules.append((kwargs["head_dim"], kwargs["window"]))
        return build_sparse_metadata(*args, **kwargs)

    monkeypatch.setattr(sparse_attn, "build_sparse_metadata", track)
    operation = sparse_attn.bind_shared_prefix_attn(seg, pos, device="cpu", sparse=sparse)
    assert not schedules
    seg.zero_()
    pos.zero_()  # caller mutation cannot change the bound layout
    operation(q, k, v, window=3)
    first = captured_fa4_call["kwargs"]
    assert all(torch.equal(a, b) for a, b in zip(expected, first["aux_tensors"]))

    operation(q, k, v, window=1)
    if sparse:
        assert captured_fa4_call["kwargs"]["block_sparse_tensors"] is not first["block_sparse_tensors"]

    def forbidden(*args, **kwargs):
        pytest.fail("a repeated layer revalidated layout or sparse device metadata")

    monkeypatch.setattr(sparse_attn, "validate_layout", forbidden)
    monkeypatch.setattr(sparse_attn, "validate_sparse_for_invocation", forbidden)
    operation(q, k, v, window=3, scale=0.9)
    second = captured_fa4_call["kwargs"]
    assert all(a is b for a, b in zip(first["aux_tensors"], second["aux_tensors"]))
    if sparse:
        assert first["block_sparse_tensors"] is second["block_sparse_tensors"]
    assert schedules == ([(64, 3), (64, 1)] if sparse else [])
    assert captured_fa4_call["calls"] == 4  # one direct call and three bound layers
    assert second["softmax_scale"] == 0.9
    with pytest.raises(ValueError):
        operation(q[:-1], k[:-1], v[:-1], window=3)
    with pytest.raises(ValueError):
        operation(q, k, v, window=0)


def test_bound_batch_rejects_malformed_layout():
    with pytest.raises(ValueError):
        sparse_attn.bind_shared_prefix_attn([[0, 3, 0]], [0, 1], device="cpu")


@pytest.mark.parametrize("window", [None, 2])
def test_two_prefix_roots_isolate_branches_across_tile_boundaries(window):
    segments = torch.tensor([[0, 3, 0, -1], [3, 4, 3, 0], [4, 6, 3, 0],
                             [6, 8, 0, -1], [8, 10, 2, 3], [10, 11, 2, 3]])
    positions = torch.tensor([0, 1, 2, 3, 3, 4, 0, 1, 2, 3, 2])
    paths = [[0, 1, 2, 3], [0, 1, 2, 4, 5], [6, 7, 8, 9], [6, 7, 10]]
    want = torch.zeros((11, 11), dtype=torch.bool)
    for path in paths:
        for i, query in enumerate(path):
            for key in path[max(0, i + 1 - window) if window else 0:i + 1]:
                want[query, key] = True
    assert torch.equal(build_visibility(segments, positions, window=window), want)
    md = build_metadata(segments, positions)
    assert len(md.aux_tensors()) == 4
    assert torch.equal(expand_visibility_from_metadata(md, window=window), want)
    tiles = build_sparse_metadata(segments, positions, tile_m=3, tile_n=4, window=window)
    assert torch.equal(sparse_tiles.expand_sparse_visibility(tiles, segments=segments, positions=positions), want)
    segments[4, 3] = 2  # matching length, but segment 2 is itself a branch
    with pytest.raises(ValueError, match="root must be independent"):
        build_metadata(segments, positions)
    with pytest.raises(ValueError, match="root must be independent"):
        build_visibility(segments, positions)


@pytest.mark.parametrize("sparse,hkv", [(False, 2), (True, 1)])
def test_native_root_varlen_binding(captured_fa4_call, monkeypatch, sparse, hkv):
    from types import SimpleNamespace
    from flash_core_eval import attention

    native = package.root_varlen
    calls = []

    def dispatch(q, k, v, **kw):
        calls.append((q, k, v, kw))
        return q, None

    def select_tile(dim, dim_v, is_causal, is_local, sparse_block_size_q):
        assert dim == dim_v and not is_causal and not is_local and sparse_block_size_q is None
        return dim, dim // 2, True, True

    monkeypatch.setattr(native, "_provider", lambda device: dispatch)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.config", SimpleNamespace(select_sm90_tile=select_tile))
    monkeypatch.setitem(sys.modules, "flash_attn.cute.block_sparsity",
                        SimpleNamespace(BlockSparseTensorsTorch=SimpleNamespace))
    monkeypatch.setattr(attention, "_fa4_device_gate", lambda device: None)
    monkeypatch.setattr(attention, "_fa4_varlen_interface", lambda: SimpleNamespace(flash_attn_varlen_func=dispatch))
    monkeypatch.setattr(bm_module, "fa4_available", lambda: True)
    monkeypatch.delenv("CORE_EVAL_LOCAL_KERNELS", raising=False)
    seg, pos = _two_root_layout()
    qkv = _bf16_qkv(len(pos), 2, hkv, 16)
    name = "fa4-varlen-sparse" if sparse else "fa4-varlen-mask"
    backend = attention.get_attention_backend(name, device="cpu", dtype=torch.bfloat16)
    op = backend.op_for_batch(segments=seg, positions=pos, n_rows=1, row_width=len(pos))
    for window in (3, 3, None):
        out = op(*qkv, segments=seg, positions=pos, scale=.25, window=window)
        assert out is qkv[0]
    assert len(calls) == 3
    for i, (q, k, v, kw) in enumerate(calls):
        assert all(got is original for got, original in zip((q, k, v), qkv))
        assert kw["cu_seqlens_k"] is kw["cu_seqlens_q"] is calls[0][3]["cu_seqlens_q"]
        assert kw["cu_seqlens_q"].tolist() == [0, 8, 17]
        assert kw["max_seqlen_q"] == kw["max_seqlen_k"] == 9
        assert not kw["causal"] and kw["mask_mod"] is branch_mask_mod and kw["pack_gqa"] is None
        assert kw["num_splits"] == 1 and kw["aux_tensors"] is calls[0][3]["aux_tensors"]
        assert (kw["block_sparse_tensors"] is not None) == sparse
        md = BranchMaskMetadata(*kw["aux_tensors"][:3], len(pos), kw["aux_tensors"][3])
        window = 3 if i < 2 else None
        assert torch.equal(expand_visibility_from_metadata(md, window), build_visibility(seg, pos, window=window))
    assert calls[0][3]["block_sparse_tensors"] is calls[1][3]["block_sparse_tensors"]
    cu = torch.tensor([0, 8, 17], dtype=torch.int32)
    package.shared_prefix_attn_varlen_func(*qkv, cu, segments=seg, positions=pos,
                                          native_varlen=True, window_size=(2, 0))
    assert len(calls) == 4 and calls[-1][3]["aux_scalars"] == (3,)
    assert calls[-1][3]["block_sparse_tensors"].block_size == (16, 8)
    with pytest.raises(ValueError, match="one complete tree"):
        package.shared_prefix_attn_varlen_func(*qkv, cu[::2].contiguous(), segments=seg,
                                              positions=pos, native_varlen=True)
    with pytest.raises(ValueError, match="contiguous BF16"):
        op(*(t.half() for t in qkv), segments=seg, positions=pos, scale=.25)
    assert len(calls) == 4
    if sparse:
        op(*_bf16_qkv(len(pos), 2, hkv, 32), segments=seg, positions=pos, scale=.25, window=3)
        assert calls[-1][3]["block_sparse_tensors"].block_size == (32, 16)


def test_native_root_varlen_unpacked_block_rows_and_boundaries():
    native = package.root_varlen
    seg = torch.tensor([[0, 129, 0, -1], [129, 132, 0, -1]])
    pos = torch.cat((torch.arange(129), torch.arange(3)))
    md = build_metadata(seg, pos)
    fields = native.sparse_fields(md, [0, 129, 132], None, (128, 128))
    assert fields["cu_total_m_blocks"].tolist() == [0, 2, 3]
    assert fields["cu_block_idx_offsets"].tolist() == [0, 4, 5]
    assert fields["mask_block_cnt"].tolist() == [[1, 0, 1]]
    assert fields["full_block_cnt"].tolist() == [[0, 2, 0]]
    assert fields["full_block_idx"].tolist() == [[0, 0, 0, 1, 0]]
    assert fields["mask_block_idx"][0, 4] == 0
    fields = native.sparse_fields(md, [0, 129, 132], None, (128, 64))
    assert fields["cu_total_m_blocks"].tolist() == [0, 2, 3]
    assert fields["cu_block_idx_offsets"].tolist() == [0, 6, 7]
    assert fields["full_block_idx"].tolist() == [[0, 0, 0, 0, 1, 2, 0]]
    assert fields["mask_block_cnt"].tolist() == [[2, 0, 1]]
    with pytest.raises(ValueError, match="interleaved"):
        package.bind_shared_prefix_attn([[0, 1, 0, -1], [1, 2, 0, -1], [2, 3, 1, 0]],
                                        [0, 0, 1], device="cpu", native_varlen=True)
    with pytest.raises(RuntimeError, match="SM90"):
        package.bind_shared_prefix_attn(seg, pos, device="cpu", native_varlen=True)
