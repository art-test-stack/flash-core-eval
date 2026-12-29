"""SM90 native FA4 varlen over complete, contiguous question trees."""
from importlib.metadata import version
from itertools import accumulate, pairwise

import torch

from . import branch_mask as bm, sparse_tiles

INT_MAX = 2**31 - 1


def root_offsets(seg, total):
    """Derive FA4 boundaries only after validating the complete host layout."""
    if seg.shape[1] != 4 or not 0 < total <= INT_MAX:
        raise ValueError("native varlen requires nonempty four-column trees and int32 token offsets")
    root = None
    offsets = []
    for i, (start, end, _, parent) in enumerate(seg.tolist()):
        if parent == -1:
            if start == end:
                raise ValueError("empty root")
            offsets.append(start)
            root = i
        elif parent != root:
            raise ValueError("interleaved trees or cross-tree reference")
    offsets.append(total)
    return offsets


def sparse_fields(md, offsets, window, block_size):
    """CPU tensor fields for the pinned BlockSparseTensorsTorch varlen ABI."""
    tile_m, tile_n = block_size
    sizes = [(sparse_tiles.ceildiv(b - a, tile_m), sparse_tiles.ceildiv(b - a, tile_n))
             for a, b in pairwise(offsets)]
    rows = list(accumulate((m for m, _ in sizes), initial=0))
    slots = list(accumulate((m * n for m, n in sizes), initial=0))
    if slots[-1] > INT_MAX:
        raise ValueError("int32 sparse index allocation exceeded")
    fields = dict(cu_total_m_blocks=torch.tensor(rows, dtype=torch.int32),
                  cu_block_idx_offsets=torch.tensor(slots, dtype=torch.int32))
    for kind in ("mask", "full"):
        fields[kind + "_block_cnt"] = torch.empty((1, rows[-1]), dtype=torch.int32)
        fields[kind + "_block_idx"] = torch.zeros((1, slots[-1]), dtype=torch.int32)
    for i, (a, b) in enumerate(pairwise(offsets)):
        # Preserve global segment IDs and parent links. Only tile indices restart.
        local = bm.BranchMaskMetadata(
            md.seg_id[a:b], md.seg_prefix_len[a:b], md.positions[a:b], b-a, md.root_segment[a:b])
        full, partial = sparse_tiles.classify_tiles(local, window, tile_m=tile_m, tile_n=tile_n)
        nrows, stride = sizes[i]
        for kind, lists in (("mask", partial), ("full", full)):
            if len(lists) != nrows:
                raise ValueError("unpacked query-block count mismatch")
            counts, indices = fields[kind + "_block_cnt"], fields[kind + "_block_idx"]
            for m, keys in enumerate(lists):
                counts[0, rows[i]+m] = len(keys)
                if keys:
                    start = slots[i] + m * stride
                    indices[0, start:start+len(keys)] = torch.tensor(keys, dtype=torch.int32)
    return fields


def schedule(md, offsets, window, device, dim):
    from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
    from flash_attn.cute.config import select_sm90_tile

    # FA4 delegates both causality and the window to mask_mod.
    block_size = select_sm90_tile(dim, dim, is_causal=False, is_local=False, sparse_block_size_q=None)[:2]
    fields = sparse_fields(md, offsets, window, block_size)
    return BlockSparseTensorsTorch(**{k: t.to(device) for k, t in fields.items()}, block_size=block_size)


def _provider(device):
    if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError("native FA4 varlen requires CUDA SM90")
    if version("flash-attn-4") != bm.FA4_VERSION:
        raise RuntimeError(f"native FA4 varlen requires flash-attn-4=={bm.FA4_VERSION}")
    from flash_attn.cute import flash_attn_varlen_func
    return flash_attn_varlen_func


def bind(seg, pos, device, sparse, cu_seqlens=None):
    offsets = root_offsets(seg, pos.numel())
    if cu_seqlens is not None and offsets != cu_seqlens.tolist():
        raise ValueError("native varlen requires one complete tree per cu_seqlens interval")
    dispatch = _provider(device)
    md = bm.build_metadata(seg, pos)
    cu = torch.tensor(offsets, dtype=torch.int32, device=device)
    aux = [t.to(device) for t in md.aux_tensors()]
    longest = max(b - a for a, b in pairwise(offsets))
    cache = {}

    def operation(q, k, v, *, scale=None, softcap=None, window=None):
        total, dim, scale, softcap = bm._validate_fa4_inputs(q, k, v, scale, softcap, window)
        if (total != md.T or q.device != cu.device or q.shape[1] == 0
                or q.dtype != torch.bfloat16 or not all(t.is_contiguous() for t in (q, k, v))):
            raise ValueError("native varlen requires contiguous BF16 [T,H,D] on the bound device and layout")
        scalar = bm.window_scalar(window)
        key = (dim, scalar)
        if sparse and key not in cache:
            cache[key] = schedule(md, offsets, window, device, dim)
        result = dispatch(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=longest, max_seqlen_k=longest,
            softmax_scale=scale, softcap=None, causal=False, pack_gqa=None, num_splits=1,
            score_mod=None if softcap is None else bm._softcap_with_aux_scalars(softcap),
            mask_mod=bm.branch_mask_mod, aux_tensors=aux, aux_scalars=(bm.cutlass.Int32(scalar),),
            block_sparse_tensors=cache.get(key))
        out = result[0] if isinstance(result, (tuple, list)) else result
        if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
            raise RuntimeError("unexpected result from native FA4 varlen")
        return out

    return operation
