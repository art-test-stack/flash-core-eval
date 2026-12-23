"""FA4 LSE composition controls for one multi-root batch, including all gathers and KV storage."""
from collections import defaultdict
from itertools import accumulate

import torch


def merge(local, local_lse, cross, prefix_lse):
    left, right = local_lse.T.unsqueeze(-1), prefix_lse.T.unsqueeze(-1)
    total = torch.logaddexp(left, right)
    return (local.float() * (left-total).exp() + cross.float() * (right-total).exp()).to(local.dtype)


@torch.no_grad()
def prefix_hidden(adapter, batch, *, cache_bytes=None):
    """Run the full trunk once or split prefill and branches with a bounded per-call cache."""
    from flash_core_eval.attention import get_attention_backend
    device = adapter.device
    flash = get_attention_backend("fa4-varlen", device=device, dtype=adapter.compute_dtype).forward
    ids = batch.input_ids.reshape(1, -1).to(device)
    positions = batch.positions.reshape(1, -1)
    table = batch.segments.tolist()
    roots, children = [], defaultdict(list)
    for i, (start, end, prefix, parent) in enumerate(table):
        if start == end:
            continue
        if parent == -1:
            roots.append(i)
        elif parent in roots and prefix == table[parent][1] - table[parent][0]:
            children[parent].append(i)
        else:
            raise ValueError("requires complete, preceding prefix roots")
    if not children or adapter.capabilities.sliding_window:
        raise ValueError("requires shared branches and full causal attention")

    def indices(parts):
        return torch.tensor([j for i in parts for j in range(*table[i][:2])])

    def offsets(groups):
        lengths = [sum(table[i][1]-table[i][0] for i in group) for group in groups]
        cu = list(accumulate(lengths, initial=0))
        return torch.tensor(cu, dtype=torch.int32, device=device), max(lengths)

    def call(q, k, v, shape, scale, softcap, keys=None, lse=True):
        return flash(q, k, v, cu_seqlens_q=shape[0], cu_seqlens_k=(keys or shape)[0],
                     max_seqlen_q=shape[1], max_seqlen_k=(keys or shape)[1],
                     causal=keys is None, softmax_scale=scale, softcap=softcap or 0., return_lse=lse)

    branches = [i for group in children.values() for i in group]
    query = offsets(children.values())
    keys = offsets([[i] for i in children])
    suffix = indices(branches).to(device)
    root = indices(children).to(device)
    if cache_bytes is None:
        shape = offsets([[i] for i, (a,b,*_) in enumerate(table) if b > a])

        def decomposed(q, k, v, *, scale, softcap=None, **_):
            local, lse = call(q, k, v, shape, scale, softcap)
            cross, other = call(q[suffix], k[root], v[root], query, scale, softcap, keys)
            local[suffix] = merge(local[suffix], lse[:, suffix], cross, other)
            return local

        return adapter.forward_hidden(ids, positions=positions, segments=batch.segments,
                                      attention_op=decomposed).hidden

    prefill = indices(roots).to(device)
    local_root = torch.searchsorted(prefill, root)
    cache, used = [], 0
    pre_shape = offsets([[i] for i in roots])
    answer_shape = offsets([[i] for i in branches])

    def save(q, k, v, *, scale, softcap=None, **_):
        nonlocal used
        used += len(root) * sum(t[0].numel()*t.element_size() for t in (k, v))
        if used > cache_bytes:
            raise ValueError("KV cache budget exceeded")
        cache.append((k[local_root], v[local_root]))
        return call(q, k, v, pre_shape, scale, softcap, lse=False)[0]

    def answer(q, k, v, *, scale, softcap=None, **_):
        pk, pv = next(layers)
        local, lse = call(q, k, v, answer_shape, scale, softcap)
        cross, other = call(q, pk, pv, query, scale, softcap, keys)
        return merge(local, lse, cross, other)

    def stage(part, operation):
        segments = torch.tensor([[0, len(part), 0, -1]])
        return adapter.forward_hidden(ids[:, part], positions=positions[:, part.cpu()],
                                      segments=segments, attention_op=operation).hidden

    left = stage(prefill, save)
    layers = iter(cache)
    right = stage(suffix, answer)
    if next(layers, None) is not None:
        raise ValueError("inconsistent prefill and answer layers")
    return torch.cat((left, right), dim=1)[:, torch.cat((prefill, suffix)).argsort()]
