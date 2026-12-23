"""Deterministic small CPU tests for L1: layout (C3) + Torch attention oracle (C5).

Packing is proven independently of its own metadata: expected token/position/
segment/score maps are constructed directly from the original rows in this file
and compared against the packed batch.  Attention outputs are compared, for
every segment, against an independently computed full causal row over the
original sequence.
"""

from __future__ import annotations

import math

import pytest
import torch

from flash_core_eval.attention import build_visibility, shared_prefix_attn
from flash_core_eval.layout import (
    LayoutError,
    PackedTooWide,
    Row,
    pack_shared_prefix,
    plan_ordinary,
    plan_packed,
    question_row_index,
)


# --------------------------------------------------------------------------
# Fixtures: flattened rows across questions (mc / schema / lm), with
# empty, one-token, short and unequal answers.
# --------------------------------------------------------------------------

def q1_rows():
    # mc question; prompt [10,11,12,13]; all options start with token 21, so the
    # shared prefix includes the *scored* token 21 (index 4).
    p = [10, 11, 12, 13]
    return [
        Row("q1", 0, "mc", p + [21, 20], 4, 6, gold=0, task="t1"),
        Row("q1", 1, "mc", p + [21, 22], 4, 6, gold=0, task="t1"),
        Row("q1", 2, "mc", p + [21, 23, 24], 4, 7, gold=0, task="t1"),
    ]


def q2_rows():
    # schema question; one-token option whose predictor is the final prompt token.
    p = [30, 31]
    return [
        Row("q2", 0, "schema", p + [40, 41], 2, 4, gold=1, task="t2"),
        Row("q2", 1, "schema", p + [42], 2, 3, gold=1, task="t2"),
    ]


def q3_row():
    # lm row; valid span starts at >= 1.
    return Row("q3", 0, "lm", [50, 51, 52, 53, 54], 1, 5, gold=0, task="t3")


def q4_rows():
    # mc question with an empty answer option (span (1,1)) and a short one.
    p = [60, 61]
    return [
        Row("q4", 0, "mc", p, 1, 1, gold=0, task="t4"),
        Row("q4", 1, "mc", p + [62], 2, 3, gold=0, task="t4"),
    ]


def all_rows():
    return q1_rows() + q2_rows() + [q3_row()] + q4_rows()


# --------------------------------------------------------------------------
# Independent expectation built directly from the original rows.
# --------------------------------------------------------------------------

def common_prefix(seqs):
    pl = 0
    for toks in zip(*seqs):
        if len(set(toks)) == 1:
            pl += 1
        else:
            break
    return pl


def expected_group_pack(rows):
    """Expected packed layout for rows of ONE question, computed by hand."""
    pl = common_prefix([r.token_ids for r in rows])
    ids, pos, segs, sm, row_seg = [], [], [], [], []
    if pl:
        segs.append([0, pl, 0])
        ids.extend(rows[0].token_ids[:pl])
        pos.extend(range(pl))
    off = pl
    for r in rows:
        branch = r.token_ids[pl:]
        start, end = off, off + len(branch)
        segs.append([start, end, pl])
        ids.extend(branch)
        pos.extend(range(pl, pl + len(branch)))
        off = end
        row_seg.append(len(segs) - 1)

        def m(j, start=start):
            return j if j < pl else start + (j - pl)

        sm.append([[m(t - 1), m(t)] for t in range(r.score_start, r.score_end)])
    return {"ids": ids, "pos": pos, "segs": segs, "sm": sm, "row_seg": row_seg, "pl": pl}


def expected_mixed_pack(group_rows, indep_rows):
    exp = expected_group_pack(group_rows)
    off = len(exp["ids"])
    for r in indep_rows:
        exp["segs"].append([off, off + r.length, 0])
        exp["ids"].extend(r.token_ids)
        exp["pos"].extend(range(r.length))
        exp["row_seg"].append(len(exp["segs"]) - 1)
        exp["sm"].append([[off + t - 1, off + t] for t in range(r.score_start, r.score_end)])
        off += r.length
    return exp


def row_token_indices(rows, exp, row_i):
    """Packed indices of original row ``row_i``'s tokens, from the expected map."""
    pl = exp["pl"]
    r = rows[row_i]
    if exp["segs"][exp["row_seg"][row_i]][2] == pl and pl > 0:
        start = exp["segs"][exp["row_seg"][row_i]][0]
        return [j if j < pl else start + (j - pl) for j in range(r.length)]
    start = exp["segs"][exp["row_seg"][row_i]][0]
    return list(range(start, start + r.length))


# --------------------------------------------------------------------------
# Independent full-causal-row reference attention (float64, plain causal).
# --------------------------------------------------------------------------

def ref_attn(q, k, v, scale, softcap=None, window=None):
    L, Hq, D = q.shape
    Hkv = k.shape[1]
    g = Hq // Hkv
    p = torch.arange(L, dtype=torch.float64)
    allow = p.view(1, L) <= p.view(L, 1)
    if window is not None:
        allow = allow & ((p.view(L, 1) - p.view(1, L)) < window)
    out = torch.zeros(L, Hq, D, dtype=torch.float64)
    for h in range(Hq):
        s = (q[:, h].double() @ k[:, h // g].double().T) * scale
        if softcap is not None:
            s = softcap * torch.tanh(s / softcap)
        s = s.masked_fill(~allow, float("-inf"))
        out[:, h] = torch.softmax(s, dim=-1) @ v[:, h // g].double()
    return out


def make_qkv(T, Hq, Hkv, D, seed=0):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(T, Hq, D, generator=gen, dtype=torch.float32)
    k = torch.randn(T, Hkv, D, generator=gen, dtype=torch.float32)
    v = torch.randn(T, Hkv, D, generator=gen, dtype=torch.float32)
    return q, k, v


def assert_batch_matches_expected(batch, exp, n_rows):
    assert batch.input_ids.dtype == torch.int32 and batch.input_ids.dim() == 1
    assert batch.positions.dtype == torch.int32 and batch.positions.dim() == 1
    assert batch.segments.dtype == torch.int32 and batch.segments.dim() == 2
    assert batch.input_ids.tolist() == exp["ids"]
    assert batch.positions.tolist() == exp["pos"]
    assert batch.segments.tolist() == exp["segs"]
    assert batch.row_segment.tolist() == exp["row_seg"]
    assert batch.prefix_len == exp["pl"]
    assert batch.n_rows == n_rows
    assert len(batch.score_map) == n_rows
    for got, want in zip(batch.score_map, exp["sm"]):
        assert got.dtype == torch.int32 and got.dim() == 2 and got.shape[1] == 2
        assert got.tolist() == want
    # predictor of token i is i-1 in row coordinates; position 0 never predicts
    # a negative index: every packed predictor must be >= 0.
    for sm in batch.score_map:
        assert (sm[:, 0] >= 0).all()
    assert batch.physical_width == len(exp["ids"])
    assert batch.logical_context == (max(exp["pos"]) + 1 if exp["pos"] else 0)


# --------------------------------------------------------------------------
# Layout tests
# --------------------------------------------------------------------------

def test_ordinary_planning_limits_padding_and_row_map():
    rows = all_rows()
    batches = plan_ordinary(rows, max_rows=2, max_tokens=12)
    assert [b.n_rows for b in batches] == [2, 2, 2, 2]
    seen = []
    for b in batches:
        assert b.n_rows <= 2
        assert b.logical_tokens <= 12
        assert b.width <= 12  # padded physical width bounded and recorded separately
        seen.extend(b.row_map)
    # flattened row -> (question, option) map preserves all rows in order
    assert seen == [(r.question_id, r.option) for r in rows]
    # right padding cannot alter valid causal positions
    src_of = {(r.question_id, r.option): r for r in rows}
    for b in batches:
        for i, m in enumerate(b.row_meta):
            src = src_of[(m.question_id, m.option)]
            L = src.length
            assert b.input_ids[i, :L].tolist() == list(src.token_ids)
            assert (b.input_ids[i, L:] == b.pad_token_id).all()
            assert b.positions[i, :L].tolist() == list(range(L))
            assert b.attention_mask[i, :L].all() and not b.attention_mask[i, L:].any()
            assert b.score_spans[i].tolist() == [src.score_start, src.score_end]
            # pad positions sit past the last valid position -> never causally visible
            assert b.positions[i, L:].tolist() == list(range(L, b.width))
    # empty / short / unequal / lm spans survive ordinary batching
    spans = {k: v for b in batches for k, v in zip(b.row_map, b.score_spans.tolist())}
    assert spans[("q4", 0)] == [1, 1]  # empty answer
    assert spans[("q2", 1)] == [2, 3]  # one-token option
    assert spans[("q3", 0)] == [1, 5]  # lm span starts at >= 1
    assert spans[("q1", 2)] == [4, 7]  # unequal answer length


def test_ordinary_crop_is_recorded_not_silent():
    row = Row("big", 0, "mc", list(range(10)), 8, 10, gold=0)
    (b,) = plan_ordinary([row], max_rows=4, max_tokens=100, max_context=4)
    m = b.row_meta[0]
    assert m.cropped and m.original_length == 10
    assert b.input_ids[0].tolist() == [6, 7, 8, 9]  # tail kept
    assert m.score_start == 2 and m.score_end == 4  # span shifted, predictor >= 1 kept
    assert b.score_spans[0].tolist() == [2, 4]
    assert b.positions[0].tolist() == [0, 1, 2, 3]
    assert b.width == 4 and b.logical_tokens == 4


def test_crop_losing_first_predictor_empties_whole_span():
    row = Row("lm", 0, "lm", [1, 2, 3, 4, 5, 6], 2, 6)
    (ordinary,) = plan_ordinary([row], max_context=3)
    (packed,) = plan_packed([row], max_context=3)
    assert ordinary.input_ids[0].tolist() == packed.input_ids.tolist() == [4, 5, 6]
    assert ordinary.score_spans[0].tolist() == [1, 1]
    assert ordinary.row_meta[0].cropped and packed.row_meta[0].cropped
    assert (packed.row_meta[0].score_start, packed.row_meta[0].score_end) == (1, 1)
    assert packed.score_map[0].numel() == 0


def test_ordinary_positions_continue_through_two_pads():
    rows = [Row("short", 0, "lm", [1, 2], 1, 2),
            Row("long", 0, "lm", [1, 2, 3, 4], 1, 4)]
    (batch,) = plan_ordinary(rows)
    assert batch.positions.tolist() == [[0, 1, 2, 3], [0, 1, 2, 3]]
    assert batch.attention_mask.tolist() == [[True, True, False, False], [True] * 4]


@pytest.mark.parametrize("max_width", [8, 12])
def test_packed_retry_retains_token_budget(max_width):
    rows = [Row("q", i, "mc", [1] + [10 + i] * 5, 1, 6, gold=0) for i in range(2)]
    batches = plan_packed(rows, max_tokens=8, max_width=max_width)
    assert len(batches) == 2
    assert [entry for b in batches for entry in b.row_map] == [("q", 0), ("q", 1)]
    for batch in batches:
        assert sum(m.original_length for m in batch.row_meta) <= 8
        assert batch.physical_width <= min(8, max_width)
        assert batch.input_ids.tolist() == list(rows[batch.row_map[0][1]].token_ids)


def test_pack_matches_independent_expectation_single_question():
    rows = q1_rows()
    batch = pack_shared_prefix(rows)
    exp = expected_group_pack(rows)
    assert_batch_matches_expected(batch, exp, n_rows=3)
    # shared prefix stored exactly once: [10,11,12,13,21] appears once
    assert batch.input_ids[:5].tolist() == [10, 11, 12, 13, 21]
    assert batch.input_ids.tolist().count(21) == 1
    assert batch.physical_width == 5 + 1 + 1 + 2  # prefix + branch lengths
    # shared scored token 21 (packed idx 4) is the predictor of several targets
    preds = torch.cat(batch.score_map)[:, 0]
    tgts = torch.cat(batch.score_map)[:, 1]
    assert (preds == 4).sum() >= 3 and set(tgts[preds == 4].tolist()) == {5, 6, 7}


def test_pack_matches_independent_expectation_mixed_questions():
    rows = q1_rows() + [q3_row()]
    batch = pack_shared_prefix(rows)
    exp = expected_mixed_pack(q1_rows(), [q3_row()])
    assert_batch_matches_expected(batch, exp, n_rows=4)
    # q3 (different question) is an independent row: prefix_len 0, isolated
    q3_seg = batch.segments[batch.row_segment[3]].tolist()
    assert q3_seg[2] == 0 and q3_seg[0] == 9
    # lm span maps to packed positions with predictor >= 0
    assert batch.score_map[3].tolist() == [[9, 10], [10, 11], [11, 12], [12, 13]]


def test_pack_empty_and_one_token_branches():
    rows = q4_rows()
    batch = pack_shared_prefix(rows)
    exp = expected_group_pack(rows)
    assert_batch_matches_expected(batch, exp, n_rows=2)
    # empty answer -> empty score map, branch segment is empty [2,2,2)
    assert batch.score_map[0].shape == (0, 2)
    assert batch.segments[batch.row_segment[0]].tolist() == [2, 2, 2]
    # one-token answer: predictor is the final shared-prefix token (packed 1)
    assert batch.score_map[1].tolist() == [[1, 2]]
    root = pack_shared_prefix([Row("root", i, "mc", [7, 8], 1, 1) for i in range(2)], max_width=2)
    assert root.input_ids.tolist() == [7, 8]
    assert root.segments.tolist() == [[0, 2, 0], [2, 2, 2], [2, 2, 2]]
    assert root.physical_width == root.logical_context == 2
    empty = pack_shared_prefix([])
    assert empty.physical_width == empty.logical_context == 0


def test_pack_schema_question_shares_prefix():
    rows = q2_rows()
    batch = pack_shared_prefix(rows)
    exp = expected_group_pack(rows)
    assert_batch_matches_expected(batch, exp, n_rows=2)
    assert batch.prefix_len == 2
    # one-token option [42] sits at packed 4 (after opt0's branch [40,41] at 2,3);
    # its predictor is packed 1, the final prompt token
    assert batch.score_map[1].tolist() == [[1, 4]]


def test_pack_rejects_too_many_rows_and_width(monkeypatch):
    with pytest.raises(LayoutError):
        pack_shared_prefix(q1_rows() + q2_rows(), max_rows=4)
    monkeypatch.setattr(torch, "tensor", lambda *a, **k: pytest.fail("oversize pack allocated tensors"))
    with pytest.raises(PackedTooWide):
        pack_shared_prefix(q1_rows(), max_width=8)  # T == 9


def test_plan_packed_limits_and_microbatch_reassembly():
    # oversize question: 6 options, max_rows=4 -> split across microbatches
    p = [70, 71]
    big = [Row("big", i, "mc", p + [80 + i, 90 + i], 2, 4, gold=0) for i in range(6)]
    batches = plan_packed(big, max_rows=4, max_width=4096)
    assert all(b.n_rows <= 4 for b in batches)
    assert sum(b.n_rows for b in batches) == 6
    idx = question_row_index(batches)
    entries = idx["big"]
    assert len(entries) == 6
    options = sorted(batches[b].row_map[r][1] for b, r in entries)
    assert options == [0, 1, 2, 3, 4, 5]  # reassembly covers every option
    for b in batches:
        assert b.physical_width == b.input_ids.shape[0]
        assert b.physical_width <= b.max_width
        assert b.logical_context <= 258
        assert b.input_ids.dtype == torch.int32


def test_plan_packed_cross_question_batching():
    batches = plan_packed(all_rows(), max_rows=4)
    maps = [b.row_map for b in batches]
    assert maps[0] == [("q1", 0), ("q1", 1), ("q1", 2)]
    assert maps[1] == [("q2", 0), ("q2", 1)]
    assert maps[2] == [("q4", 0), ("q4", 1), ("q3", 0)]  # cross-question packed batch (shared group first)
    # in the q4+q3 batch, q4 shares its prefix and q3 stays an independent row
    b = batches[2]
    assert b.prefix_len == 2
    assert b.segments[0].tolist() == [0, 2, 0]
    q3_seg = b.segments[b.row_segment[2]].tolist()
    assert q3_seg[2] == 0
    assert b.physical_width == b.input_ids.shape[0]


def test_plan_packed_respects_small_width():
    batches = plan_packed(all_rows(), max_rows=4, max_width=8)
    assert all(b.physical_width <= 8 for b in batches)
    idx = question_row_index(batches)
    assert sorted(idx) == ["q1", "q2", "q3", "q4"]
    assert sum(len(v) for v in idx.values()) == 8


def test_row_validation():
    with pytest.raises(LayoutError):
        Row("x", 0, "mc", [1, 2, 3], 0, 2)  # score_start must be >= 1
    with pytest.raises(LayoutError):
        Row("x", 0, "mc", [1, 2, 3], 1, 4)  # span beyond row
    with pytest.raises(LayoutError):
        Row("x", 0, "mc", [], 1, 1)  # empty row
    with pytest.raises(LayoutError):
        Row("x", 0, "weird", [1], 1, 1)


# --------------------------------------------------------------------------
# Attention oracle tests
# --------------------------------------------------------------------------

def run_oracle_on_batch(batch, rows_for_map, exp, Hq, Hkv, D, scale, softcap=None, window=None, seed=0):
    T = batch.physical_width
    q, k, v = make_qkv(T, Hq, Hkv, D, seed=seed)
    out = shared_prefix_attn(
        q, k, v,
        segments=batch.segments,
        positions=batch.positions,
        scale=scale,
        softcap=softcap,
        window=window,
    )
    assert out.shape == (T, Hq, D) and out.dtype == q.dtype
    return q, k, v, out


def check_parity(batch, rows, exp, Hq, Hkv, D, scale, softcap=None, window=None, seed=0):
    q, k, v, out = run_oracle_on_batch(batch, rows, exp, Hq, Hkv, D, scale, softcap, window, seed)
    eff_scale = (1.0 / math.sqrt(D)) if scale is None else scale
    # for every segment (row), outputs equal an independently computed full
    # causal row over the original sequence
    for i, r in enumerate(rows):
        idx = row_token_indices(rows, exp, i)
        ref = ref_attn(q[idx], k[idx], v[idx], eff_scale, softcap=softcap, window=window)
        got = out[idx].double()
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-4)
    # the shared root itself is a plain causal row over the prefix
    if exp["pl"] > 0:
        pl = exp["pl"]
        ref = ref_attn(q[:pl], k[:pl], v[:pl], eff_scale, softcap=softcap, window=window)
        torch.testing.assert_close(out[:pl].double(), ref, atol=1e-5, rtol=1e-4)
    return q, k, v, out


def test_attention_parity_default_and_nondefault_params():
    rows = q1_rows() + [q3_row()]
    batch = pack_shared_prefix(rows)
    exp = expected_mixed_pack(q1_rows(), [q3_row()])
    # default scale (1/sqrt(D)), no softcap/window, GQA Hq=2 Hkv=1
    check_parity(batch, rows, exp, Hq=2, Hkv=1, D=8, scale=None)
    # MHA
    check_parity(batch, rows, exp, Hq=2, Hkv=2, D=8, scale=1.0 / math.sqrt(8))
    # nondefault native scale, softcap before softmax, logical sliding window
    check_parity(batch, rows, exp, Hq=2, Hkv=1, D=8, scale=0.37, softcap=15.0, window=3)
    check_parity(batch, rows, exp, Hq=2, Hkv=1, D=16, scale=2.5, softcap=30.0, window=None, seed=7)


def test_attention_parity_schema_and_empty_branch():
    rows = q2_rows() + q4_rows()
    batch = pack_shared_prefix(rows)
    # expected layout: q2 group first, then q4 group as independent rows
    exp = expected_group_pack(q2_rows())
    exp2 = expected_group_pack(q4_rows())
    off = len(exp["ids"])
    # q4 has its own shared prefix, but in a mixed pack only ONE group can share
    # (anchor at 0); pack_shared_prefix picks q2 (first largest group), so q4
    # rows are independent. Recompute expectation accordingly:
    for r in q4_rows():
        exp["segs"].append([off, off + r.length, 0])
        exp["ids"].extend(r.token_ids)
        exp["pos"].extend(range(r.length))
        exp["row_seg"].append(len(exp["segs"]) - 1)
        exp["sm"].append([[off + t - 1, off + t] for t in range(r.score_start, r.score_end)])
        off += r.length
    assert_batch_matches_expected(batch, exp, n_rows=4)
    check_parity(batch, rows, exp, Hq=2, Hkv=1, D=8, scale=0.5, softcap=10.0, window=4)


def test_visibility_structure():
    rows = q1_rows()
    batch = pack_shared_prefix(rows)
    vis = build_visibility(batch.segments, batch.positions)
    # branch token 5 sees the whole shared prefix [0,5) but not siblings 6,7,8
    assert vis[5, :5].all()
    assert not vis[5, 6:].any()
    # branch starts (packed 5, 6, 7) are siblings: mutually masked
    assert not vis[5, 6] and not vis[6, 5] and not vis[5, 7] and not vis[7, 5] and not vis[6, 7]
    # root never sees branches
    assert not vis[0, 5:].any() and not vis[4, 5:].any()
    # causal within a segment (branch of row2 occupies packed 7,8)
    assert vis[8, 7] and not vis[7, 8]
    # every query sees itself
    assert vis.diagonal().all()


def test_sibling_and_cross_question_isolation():
    rows = q1_rows() + [q3_row()]
    batch = pack_shared_prefix(rows)
    exp = expected_mixed_pack(q1_rows(), [q3_row()])
    Hq, Hkv, D = 2, 1, 8
    T = batch.physical_width  # 14
    q, k, v = make_qkv(T, Hq, Hkv, D, seed=3)
    base = shared_prefix_attn(q, k, v, segments=batch.segments, positions=batch.positions, scale=0.9)

    def diff_mask(out, keep):
        d = (out - base).abs().amax(dim=(1, 2))
        return d[keep].max().item()

    all_idx = torch.arange(T)
    # perturb a sibling branch's queries (row1 token at packed 6)
    q2 = q.clone()
    q2[6] += 1.0
    out = shared_prefix_attn(q2, k, v, segments=batch.segments, positions=batch.positions, scale=0.9)
    keep = all_idx != 6
    assert diff_mask(out, keep) == 0.0
    # perturb a sibling branch's keys/values (branch of row2 at packed 7,8)
    k2 = k.clone()
    v2 = v.clone()
    k2[7:9] += 1.0
    v2[7:9] -= 2.0
    out = shared_prefix_attn(q, k2, v2, segments=batch.segments, positions=batch.positions, scale=0.9)
    keep = ~torch.isin(all_idx, torch.tensor([7, 8]))
    assert diff_mask(out, keep) == 0.0
    # perturb the other question (q3, packed 9..13)
    q3p = q.clone()
    q3p[9:14] += 1.0
    out = shared_prefix_attn(q3p, k, v, segments=batch.segments, positions=batch.positions, scale=0.9)
    assert diff_mask(out, all_idx < 9) == 0.0
    k3 = k.clone()
    k3[9:14] += 1.0
    out = shared_prefix_attn(q, k3, v, segments=batch.segments, positions=batch.positions, scale=0.9)
    assert diff_mask(out, all_idx < 9) == 0.0


def test_attention_rejections():
    rows = q1_rows()
    batch = pack_shared_prefix(rows)
    T = batch.physical_width
    q, k, v = make_qkv(T, 2, 1, 8)
    kw = dict(segments=batch.segments, positions=batch.positions, scale=1.0)
    with pytest.raises(ValueError):
        shared_prefix_attn(q, k, v, **kw, window=0)
    with pytest.raises(ValueError):
        shared_prefix_attn(q, k, v, **kw, window=2.5)
    with pytest.raises(ValueError):
        shared_prefix_attn(q, k, v, **kw, softcap=-1.0)
    with pytest.raises(ValueError):
        shared_prefix_attn(q, k, v, segments=batch.segments, positions=batch.positions, scale=0.0)
    bad_pos = batch.positions.clone()
    bad_pos[0] = -1
    with pytest.raises(ValueError):
        shared_prefix_attn(q, k, v, segments=batch.segments, positions=bad_pos, scale=1.0)
    # GQA head mapping must divide evenly
    with pytest.raises(ValueError):
        shared_prefix_attn(torch.randn(T, 3, 8), torch.randn(T, 2, 8), torch.randn(T, 2, 8),
                            segments=batch.segments, positions=batch.positions, scale=1.0)
    # no batch dim allowed
    with pytest.raises(ValueError):
        shared_prefix_attn(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                            segments=batch.segments, positions=batch.positions, scale=1.0)
    # segments must partition [0, T)
    with pytest.raises(ValueError):
        shared_prefix_attn(q, k, v, segments=torch.tensor([[0, 3, 0]]), positions=batch.positions, scale=1.0)
    # two different positive prefix_len values are rejected
    bad_seg = batch.segments.clone()
    bad_seg[2, 2] = 3
    with pytest.raises(ValueError):
        shared_prefix_attn(q, k, v, segments=bad_seg, positions=batch.positions, scale=1.0)
    # mismatched T / head dim / dtype
    with pytest.raises(ValueError):
        shared_prefix_attn(q[:-1], k, v, **kw)
    with pytest.raises(ValueError):
        shared_prefix_attn(q, k[:, :, :4], v, **kw)
    with pytest.raises(ValueError):
        shared_prefix_attn(q.double(), k, v, **kw)


@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("window", [None, 2])
def test_cpu_bf16_oracle_matches_native_sdpa(kv_heads, window):
    generator = torch.Generator().manual_seed(125)
    q = torch.randn(7, 2, 8, generator=generator).bfloat16()
    k = torch.randn(7, kv_heads, 8, generator=generator).bfloat16()
    v = torch.randn(7, kv_heads, 8, generator=generator).bfloat16()
    segments = torch.tensor([[0, 3, 0], [3, 5, 3], [5, 7, 3]], dtype=torch.int32)
    positions = torch.tensor([0, 1, 2, 3, 4, 3, 4], dtype=torch.int32)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        attn_mask=build_visibility(segments, positions, window=window),
        scale=0.17, enable_gqa=kv_heads != 2,
    ).squeeze(0).transpose(0, 1)
    actual = shared_prefix_attn(q, k, v, segments=segments, positions=positions,
                                scale=0.17, window=window)
    assert torch.equal(actual, expected)
