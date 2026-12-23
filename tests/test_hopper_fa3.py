import pytest
from flash_core_eval import _direct_fa3 as direct

schedule, visible = direct.schedule, direct.visible


@pytest.mark.parametrize('ratio', [1, 5, 7, 8])
def test_folded_queries_preserve_visibility(ratio):
    layout = [(0, 3, 0, -1), (3, 6, 3, 0), (6, 8, 3, 0)]
    original = schedule(layout, heads=2*ratio, kv_heads=2, head_dim=128)
    folded = schedule(layout, heads=2*ratio, kv_heads=2, head_dim=128, folded=True)
    def expand(fs):
        return {(f.query(r), window): visible(f, r, window=window)
                for f in fs for r in range(f.query_start, f.query_stop)
                for window in (None, 1, 2, 4)}
    assert expand(original) == expand(folded)
    for f in folded:
        for r in range(f.query_start, f.query_stop):
            p, _ = f.query(r)
            assert visible(f, r, window=1) == (p,)
            if p >= 6:
                assert not set(visible(f, r)) & {3, 4, 5}


def test_bad_ancestry_rejected():
    with pytest.raises(ValueError, match='earlier root'):
        schedule([(0, 2, 0, -1), (2, 3, 2, 1)], heads=1, kv_heads=1, head_dim=64)


@pytest.mark.parametrize("ratio", [1, 5, 7, 8])
def test_every_schedule_owns_each_query_once(ratio):
    DESIGNS, worklists = direct.DESIGNS, direct.worklists
    from collections import Counter

    rows = [(0, 3, 0, -1), (3, 3, 3, 0), (3, 22, 3, 0),
            (22, 98, 3, 0), (98, 103, 3, 0), (103, 258, 0, -1)]
    for name in DESIGNS:
        work, packed, scratch = worklists(rows, ratio*2, 2, 128, name)
        for jobs, tokens in [(work, range(258)), (packed, range(3, 103) if scratch else [])]:
            seen = Counter()
            for job in jobs:
                for part in (job[:8], job[8:16]):
                    start, root, prefix, h, fold, first, n, slot = part
                    for i in range(first, first+n):
                        token, head = start+i//fold, h+i%fold
                        if prefix:
                            assert root == 0 and prefix == 3
                            if scratch:
                                assert slot + i//fold == token-3
                        seen[token, head] += 1
            assert seen == Counter((t, h) for t in tokens for h in range(2*ratio))


@pytest.mark.skipif(__import__('os').getenv('CORE_EVAL_TEST_SM90') != '1',
                    reason='requires explicit SM90 qualification')
@pytest.mark.parametrize('ratio,dim', [(1, 64), (5, 128), (7, 128), (8, 128)])
def test_direct_vs_expanded_paths(ratio, dim):
    import torch
    bind, DESIGNS = direct.bind, direct.DESIGNS

    torch.manual_seed(7)
    rows = torch.tensor([[0, 129, 0, -1], [129, 130, 129, 0], [130, 195, 129, 0],
                         [195, 222, 129, 0], [222, 258, 0, -1]], dtype=torch.int32)
    scale = dim ** -0.5
    from unittest.mock import patch
    with torch.inference_mode(), patch.object(torch.backends.cuda.matmul, 'allow_tf32', False):
        for dtype in (torch.bfloat16,):
            q, k, v = (torch.randn(258, h, dim, device='cuda', dtype=dtype) for h in (ratio, 1, 1))
            for left, cap in ((None, None), (21, 2.0)):
                ref = torch.empty_like(q, dtype=torch.float)
                for a, b, prefix, _ in rows.tolist():
                    ids = list(range(prefix)) + list(range(a, b))
                    pos = torch.arange(len(ids), device=q.device)
                    dist = pos[prefix:, None] - pos
                    logits = (q[a:b].transpose(0, 1).float() @ k[ids, 0].float().T) * scale
                    if cap:
                        logits = cap * (logits / cap).tanh()
                    valid = (dist >= 0) & (dist < (258 if left is None else left))
                    probs = logits.masked_fill(~valid, -torch.inf).softmax(-1)
                    ref[a:b] = (probs @ v[ids, 0].float()).transpose(0, 1)
                for name in DESIGNS:
                    if left is not None and name == 'split packed prefix':
                        continue
                    op = bind(rows, heads=ratio, kv_heads=1, head_dim=dim, device=q.device, design=name)
                    out = op(q, k, v, scale=scale, window=left, softcap=cap)
                    torch.testing.assert_close(out.float(), ref, atol=0.025, rtol=0.025)
                    other = v.clone()
                    other[130:195] *= -1
                    alt = op(q, k, other, scale=scale, window=left, softcap=cap)
                    assert torch.equal(out[:130], alt[:130]) and torch.equal(out[195:], alt[195:])


def check_uniform_values(name, dim, device):
    """Two exactly representable BF16 fields jointly identify (token, KV head, channel)."""
    import torch

    segments = torch.tensor([[0, 129, 0, -1], [129, 194, 129, 0],
                             [194, 240, 129, 0], [240, 256, 0, -1]], dtype=torch.int32)
    ratio = 1 if dim == 64 else 5
    k = torch.zeros(256, 2, dim, device=device, dtype=torch.bfloat16)
    q = k.repeat_interleave(ratio, dim=1)
    op = direct.bind(segments, heads=q.size(1), kv_heads=2, head_dim=dim, device=device,
                     design=name, dtype=k.dtype)
    for field in (torch.arange(256, device=device)[:, None, None] - 128,
                  torch.arange(2*dim, device=device).reshape(1, 2, dim) - dim):
        v = field.expand_as(k).to(k.dtype).contiguous()
        out = op(q, k, v, scale=dim**-0.5)
        for start, end, prefix, _ in segments.tolist():
            # Zero scores give the arithmetic mean of the root and the causal suffix.
            path = torch.cat((v[:prefix], v[start:end])).float()
            counts = torch.arange(1, len(path)+1, device=device)[:, None, None]
            means = (path.cumsum(0)/counts)[prefix:].repeat_interleave(ratio, dim=1)
            if not prefix:
                assert torch.equal(out[start], means[0].to(out.dtype))
            torch.testing.assert_close(out[start:end].float(), means, atol=0.251, rtol=0)
        changed = v.clone()
        changed[129:194].neg_()
        other = op(q, k, changed, scale=dim**-0.5)
        assert torch.equal(out[:129], other[:129]) and torch.equal(out[194:], other[194:])
        assert not torch.equal(out[129:194], other[129:194])


@pytest.mark.skipif(__import__('os').getenv('CORE_EVAL_TEST_SM90') != '1',
                    reason='requires explicit SM90 qualification')
@pytest.mark.parametrize('name', direct.DESIGNS)
@pytest.mark.parametrize('dim', [64, 128])
def test_uniform_value_tiles(name, dim):
    check_uniform_values(name, dim, 'cuda')


def test_direct_positions_match_cropped_independent_paths():
    from flash_core_eval.attention import _implicit_segments
    from flash_core_eval.layout import Row, _plan_multi_prefix

    rows = [Row("a", 0, "mc", [9, 1, 2, 3, 4, 5], 3, 6),
            Row("a", 1, "mc", [1, 2, 6], 2, 3),
            Row("b", 0, "schema", [7, 8, 2, 3], 3, 4),
            Row("b", 1, "schema", [7, 4, 5], 2, 3)]
    batch, = _plan_multi_prefix(rows, max_context=5, max_rows=4, max_width=20, omit_suffix=False)
    segments = _implicit_segments(batch).tolist()
    paths = [[0, 1, 2, 3, 4], [0, 1, 5], [6, 7, 8, 9], [6, 10, 11]]
    for path in paths:
        assert batch.positions[path].tolist() == list(range(len(path)))
    for design in direct.DESIGNS:
        jobs, _, _ = direct.worklists(segments, 2, 1, 64, design)
        for job in jobs:
            for start, _, prefix, _, fold, first, n, _ in (job[:8], job[8:16]):
                for i in range(first, first + n):
                    assert batch.positions[start + i // fold] == prefix + i // fold
    for fragment in schedule(segments, heads=2, kv_heads=1, head_dim=64):
        for i in range(fragment.query_start, fragment.query_stop):
            position, _ = fragment.query(i)
            path = next(p for p in paths if position in p)
            assert visible(fragment, i, window=2) == tuple(path[:path.index(position)+1][-2:])
    batch.positions[5] = 5
    with pytest.raises(ValueError, match="RoPE"):
        _implicit_segments(batch)
