"""Experimental SM90 vocabulary projection with bounded intermediate storage.

A program projects 16 states against four 128-row vocabulary tiles. Exact
scoring keeps online LSE summaries and extracts targets from the same logits.
LM keeps maxima and lowest winning IDs only. Neither arm stores U x V logits.
The pinned Triton dependency is optional for CPU inspection and tests.
"""
from functools import cache

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None


def _target_nll(normalizers,pairs,targets):
    return normalizers[pairs[:,0]] - targets


def _target_order(pairs, vocab, tile_owned=False):
    """Keep state CSR while optionally sorting target IDs inside each state."""
    keys=pairs[:,0]*vocab+pairs[:,1] if tile_owned else pairs[:,0]
    return keys.argsort(stable=True)


def prepare_targets(pairs, n_states, vocab, *, tile_owned=False):
    """Immutable owned CSR metadata, reusable with changing model weights."""
    pairs=pairs.clone().contiguous()
    if pairs.dtype!=torch.long or pairs.ndim!=2 or pairs.shape[1]!=2:
        raise ValueError("int64 target pairs required")
    if not bool(((pairs[:,0]>=0)&(pairs[:,0]<n_states)&(pairs[:,1]>=0)&(pairs[:,1]<vocab)).all()):
        raise ValueError("target pair outside state or vocabulary bounds")
    order=_target_order(pairs,vocab,tile_owned)
    offsets=torch.cat((torch.zeros(1,device=pairs.device,dtype=torch.long),pairs[:,0].bincount(minlength=n_states).cumsum(0)))
    _validate_target_plan(pairs,order,offsets,n_states,vocab)
    return pairs,order,offsets


def _validate_target_plan(pairs,order,offsets,u,v):
    if (len(offsets) != u+1 or int(offsets[0]) != 0 or int(offsets[-1]) != len(pairs)
            or not torch.equal(order.sort().values,torch.arange(len(pairs),device=order.device))
            or not bool((offsets[1:] >= offsets[:-1]).all())):
        raise ValueError("tiled target offsets must cover every original event once")
    states = pairs[order,0]
    expected = torch.repeat_interleave(torch.arange(u,device=order.device),offsets[1:]-offsets[:-1])
    targets = pairs[:,1]
    tile = targets//128
    if (not torch.equal(states,expected) or not bool(((targets >= 0) & (targets < v)).all())
            or not bool(((tile//4)*512+(tile%4)*128 <= targets).all())
            or not bool((targets < (tile//4)*512+(tile%4+1)*128).all())):
        raise ValueError("each target must have one state owner and one valid vocabulary tile")


@cache
def _check_tensor_cores(kernel):
    ptx = kernel.asm["ptx"]
    if "mma.sync" not in ptx and "wgmma.mma_async" not in ptx:
        raise RuntimeError("tiled vocabulary projection emitted no Tensor Core MMA instructions")


if triton is not None:
    @triton.jit(do_not_specialize=["U"])
    def _project_tiles(H, W, B, Pairs, Order, Offsets, Target, Max, Sum, Best, Bad,
                       U, D: tl.constexpr, V: tl.constexpr,
                       HS0: tl.constexpr, HS1: tl.constexpr,
                       WS0: tl.constexpr, WS1: tl.constexpr, BS: tl.constexpr,
                       C: tl.constexpr, SC: tl.constexpr, BIAS: tl.constexpr,
                       EXACT: tl.constexpr, BM: tl.constexpr = 16,
                       BN: tl.constexpr = 128, BK: tl.constexpr = 32, STRIP: tl.constexpr = 4, GROUPED: tl.constexpr = False, COMPACT: tl.constexpr = False, TILE_TARGETS: tl.constexpr = False):
        state_block = tl.program_id(0)
        chunk = tl.program_id(1)
        if GROUPED:
            linear = state_block * C + chunk
            state_block = linear % tl.cdiv(U, BM)
            chunk = linear // tl.cdiv(U, BM)
        rows = state_block * BM + tl.arange(0, BM)
        ks = tl.arange(0, BK)
        running_max = tl.full((BM,), -float("inf"), tl.float32)
        running_sum = tl.full((BM,), 0, tl.float32)
        running_best = tl.full((BM,), 2147483647, tl.int32)
        bad = tl.full((BM,), 0, tl.int32)
        if EXACT:
            starts = tl.load(Offsets + rows, rows < U, 0)
            ends = tl.load(Offsets + rows + 1, rows < U, 0)
        for tile in range(STRIP):
            tile_start = chunk * (STRIP * BN) + tile * BN
            cols = tile_start + tl.arange(0, BN)
            # The last chunk may contain empty tiles. They have no reduction work.
            if chunk * (STRIP * BN) + tile * BN < V:
                acc = tl.zeros((BM, BN), tl.float32)
                for k in range(tl.cdiv(D, BK)):
                    kvals = k * BK + ks
                    a = tl.load(H + rows[:, None] * HS0 + kvals[None, :] * HS1,
                                (rows[:, None] < U) & (kvals[None, :] < D), 0)
                    b = tl.load(W + cols[None, :] * WS0 + kvals[:, None] * WS1,
                                (cols[None, :] < V) & (kvals[:, None] < D), 0)
                    acc = tl.dot(a, b, acc)
                if BIAS:
                    acc += tl.load(B + cols * BS, cols < V, 0)[None, :].to(tl.float32)
                dtype = H.dtype.element_ty
                x = acc.to(dtype).to(tl.float32)
                bad += tl.sum(((~((x < float("inf")) & (x > -float("inf"))))
                               & (cols[None, :] < V)).to(tl.int32), 1)
                if SC > 0:
                    x = (x / SC).to(dtype).to(tl.float32)
                    x = libdevice.tanh(x).to(dtype).to(tl.float32)
                    x = (x * SC).to(dtype).to(tl.float32)
                finite = (x < float("inf")) & (x > -float("inf"))
                bad += tl.sum(((~finite) & (cols[None, :] < V)).to(tl.int32), 1)
                x = tl.where(cols[None, :] < V, x, -float("inf"))
                tile_max = tl.max(x, 1)
                tile_best = tl.min(tl.where(x == tile_max[:, None], cols[None, :],
                                            2147483647), 1)
                new_max = tl.maximum(running_max, tile_max)
                if EXACT:
                    running_sum = (running_sum * tl.exp(running_max - new_max)
                                   + tl.sum(tl.exp(x - new_max[:, None]), 1))
                    event_starts, event_ends = starts, ends
                    if TILE_TARGETS:
                        # Sorted per-state target IDs let this tile visit only owned events.
                        left, right = starts, ends
                        while tl.max(right - left, 0) > 0:
                            mid = (left + right) // 2
                            active = (rows < U) & (left < right)
                            original = tl.load(Order + mid, active, 0)
                            target = tl.load(Pairs + original * 2 + 1, active, 0)
                            before = target < tile_start
                            left = tl.where(active & before, mid + 1, left)
                            right = tl.where(active & ~before, mid, right)
                        event_starts = left
                        left, right = event_starts, ends
                        while tl.max(right - left, 0) > 0:
                            mid = (left + right) // 2
                            active = (rows < U) & (left < right)
                            original = tl.load(Order + mid, active, 0)
                            target = tl.load(Pairs + original * 2 + 1, active, 0)
                            before = target < tile_start + BN
                            left = tl.where(active & before, mid + 1, left)
                            right = tl.where(active & ~before, mid, right)
                        event_ends = left
                    for event in range(tl.max(event_ends - event_starts, 0)):
                        index = event_starts + event
                        present = (rows < U) & (index < event_ends)
                        original = tl.load(Order + index, present, 0)
                        target = tl.load(Pairs + original * 2 + 1, present, 0)
                        here = present & (target >= tile_start) & (target < tile_start + BN)
                        value = tl.sum(tl.where(cols[None, :] == target[:, None], x, 0.), 1)
                        tl.store(Target + original, value, here)
                running_best = tl.where(tile_max > running_max, tile_best,
                                        tl.where(tile_max == running_max,
                                                 tl.minimum(running_best, tile_best), running_best))
                running_max = new_max
        out = rows * C + chunk
        if COMPACT:
            # A NaN sentinel carries invalidity in the existing maximum summary.
            tl.store(Max + out, tl.where(bad == 0, running_max, float("nan")), rows < U)
        else:
            tl.store(Max + out, running_max, rows < U)
        if EXACT:
            tl.store(Sum + out, running_sum, rows < U)
        else:
            tl.store(Best + out, running_best, rows < U)
        if not COMPACT:
            tl.store(Bad + out, bad, rows < U)

    @triton.jit
    def _finish(Max, Sum, Best, Bad, Result, Valid, C: tl.constexpr,
                NC: tl.constexpr, EXACT: tl.constexpr, COMPACT: tl.constexpr = False):
        row = tl.program_id(0)
        cols = tl.arange(0, NC)
        maxima = tl.load(Max + row * C + cols, cols < C, -float("inf"))
        maximum = tl.max(maxima, 0)
        if EXACT:
            sums = tl.load(Sum + row * C + cols, cols < C, 0.)
            value = maximum + tl.log(tl.sum(sums * tl.exp(maxima - maximum), 0))
        else:
            ids = tl.load(Best + row * C + cols, cols < C, 2147483647)
            value = tl.min(tl.where(maxima == maximum, ids, 2147483647), 0)
        if COMPACT:
            bad = ((cols < C) & ~((maxima < float("inf")) & (maxima > -float("inf")))).to(tl.int32)
        else:
            bad = tl.load(Bad + row * C + cols, cols < C, 0)
        tl.store(Valid + row, tl.sum(bad, 0) == 0)
        tl.store(Result + row, value)


    @triton.jit
    def _logits_nll(Logits, Pairs, Order, Offsets, Result, Valid,
                    V: tl.constexpr, LS0: tl.constexpr, LS1: tl.constexpr,
                    BLOCK: tl.constexpr = 1024):
        row=tl.program_id(0)
        cols=tl.arange(0,BLOCK)
        maximum=tl.full((),-float("inf"),tl.float32)
        mass=tl.full((),0.,tl.float32)
        valid=tl.full((),True,tl.int1)
        for start in range(tl.cdiv(V,BLOCK)):
            index=start*BLOCK+cols
            values=tl.load(Logits+row*LS0+index*LS1,index<V,-float("inf")).to(tl.float32)
            valid &= tl.sum(((index<V)&~((values<float("inf"))&(values>-float("inf")))).to(tl.int32),0)==0
            current=tl.maximum(maximum,tl.max(values,0))
            mass=mass*tl.exp(maximum-current)+tl.sum(tl.exp(values-current),0)
            maximum=current
        lse=maximum+tl.log(mass)
        start=tl.load(Offsets+row)
        end=tl.load(Offsets+row+1)
        for event in range(start,end):
            original=tl.load(Order+event)
            target=tl.load(Pairs+original*2+1)
            value=tl.load(Logits+row*LS0+target*LS1).to(tl.float32)
            tl.store(Result+original,lse-value)
        tl.store(Valid+row,valid)


def fused_logit_nll(logits, pairs):
    """One fused full-vocabulary reduction and target extraction per state."""
    if triton is None or not logits.is_cuda or torch.cuda.get_device_capability(logits.device)!=(9,0):
        raise RuntimeError("fused logit reduction requires SM90 and pinned Triton")
    if logits.ndim!=2 or not torch.is_floating_point(logits) or pairs.device!=logits.device:
        raise ValueError("logits and pairs must share the device")
    u,v=logits.shape
    pairs,order,offsets=prepare_targets(pairs,u,v)
    result=torch.empty(len(pairs),device=logits.device,dtype=torch.float32)
    valid=torch.empty(u,device=logits.device,dtype=torch.bool)
    _logits_nll[(u,)](logits,pairs,order,offsets,result,valid,v,*logits.stride(),num_warps=4)
    if not bool(valid.all()) or not bool(torch.isfinite(result).all()):
        raise ValueError("nonfinite fused logit reduction")
    return result


def _reduce(hidden, head, pairs, *, verify_targets=False, tile=(16,32,4),
            grouped=False, compact=False, tile_targets=False, target_plan=None):
    head.validate()
    if (hidden.ndim != 2 or not torch.is_floating_point(hidden)
            or hidden.shape[1] != head.head_dim or hidden.device != head.weight.device
            or (head.bias is not None and head.bias.device != hidden.device)):
        raise ValueError("hidden and head must share a device and head dimension")
    if (head.compute_dtype != torch.bfloat16
            or head.output_dtype != torch.float32):
        raise ValueError("tiled projection supports BF16 compute and FP32 output")
    if hidden.device.type != "cuda" or triton is None:
        raise RuntimeError("tiled projection requires CUDA and pinned Triton; no fallback")
    if torch.cuda.get_device_capability(hidden.device) != (9, 0):
        raise RuntimeError("tiled projection experiment requires SM90")
    if tile not in ((16,32,4),(32,32,4),(64,32,4),(16,64,4),(16,32,2),(16,32,8)):
        raise ValueError("unsupported scoring tile")
    bm,bk,strip = tile
    exact = pairs is not None
    u, d = hidden.shape
    if not u:
        return torch.empty(0, device=hidden.device,
                           dtype=torch.float32 if exact else torch.long)
    hidden = hidden.to(head.compute_dtype)
    weight = head.weight[:head.vocab_size].to(head.compute_dtype)
    bias = head.bias[:head.vocab_size].to(head.compute_dtype) if head.bias is not None else hidden
    if tile_targets and not exact:
        raise ValueError("tile-owned extraction requires conditional scoring")
    c = triton.cdiv(head.vocab_size, strip*128)
    maxima = torch.empty((u, c), device=hidden.device, dtype=torch.float32)
    sums = torch.empty_like(maxima) if exact else maxima
    best = torch.empty((u, c), device=hidden.device, dtype=torch.int32) if not exact else maxima
    bad = maxima if compact else torch.empty((u, c), device=hidden.device, dtype=torch.int32)
    if exact:
        if target_plan is None:
            order=_target_order(pairs,head.vocab_size,tile_targets)
            offsets=torch.cat((torch.zeros(1,device=hidden.device,dtype=torch.long),pairs[:,0].bincount(minlength=u).cumsum(0)))
        else:
            bound_pairs,order,offsets=target_plan
            if bound_pairs.shape!=pairs.shape or bound_pairs.device!=hidden.device:
                raise ValueError("prebound target plan shape or device differs")
            if verify_targets and not torch.equal(bound_pairs,pairs):
                raise ValueError("prebound targets changed")
            pairs=bound_pairs
        if verify_targets:
            _validate_target_plan(pairs,order,offsets,u,head.vocab_size)
            targets = torch.full((len(pairs),),float("nan"),device=hidden.device,dtype=torch.float32)
        else:
            targets = torch.empty(len(pairs), device=hidden.device, dtype=torch.float32)
    else:
        pairs = order = offsets = targets = hidden
    result = torch.empty(u, device=hidden.device, dtype=torch.float32 if exact else torch.long)
    valid = torch.empty(u, device=hidden.device, dtype=torch.bool)
    arguments = (hidden, weight, bias, pairs, order, offsets, targets, maxima, sums, best, bad,
        u, d, head.vocab_size, *hidden.stride(), *weight.stride(), bias.stride(0), c,
        float(head.softcap or 0), head.bias is not None, exact)
    final_arguments = (maxima,sums,best,bad,result,valid,c,triton.next_power_of_2(c),exact)
    kernel = _project_tiles[(triton.cdiv(u,bm),c)](*arguments,num_warps=4,enable_fp_fusion=False, BM=bm,BK=bk,STRIP=strip,GROUPED=grouped,COMPACT=compact,TILE_TARGETS=tile_targets)
    _check_tensor_cores(kernel)
    _finish[(u,)](*final_arguments,num_warps=4,enable_fp_fusion=False,COMPACT=compact)
    if not bool(valid.all()):
        raise ValueError("nonfinite tiled vocabulary projection")
    if exact and verify_targets:
        if not bool(torch.isfinite(targets).all()):
            raise ValueError("tiled target sentinel was not overwritten with a finite logit")
    return result if not exact else _target_nll(result,pairs,targets)


def tiled_argmax(hidden, head):
    """One vocabulary traversal, zero LSE, lowest vocabulary ID wins a tie."""
    return _reduce(hidden, head, None)


def tiled_nll(hidden, head, pairs, *, verify_targets=False, target_plan=None):
    """One full-vocabulary normalization per state, reused by target events."""
    from flash_core_eval.scoring import _as_pairs
    if target_plan is None:
        pairs = _as_pairs(pairs, len(hidden), head).to(hidden.device).contiguous()
    if not len(pairs):
        return torch.empty(0, device=hidden.device, dtype=torch.float32)
    result = _reduce(hidden, head, pairs, verify_targets=verify_targets, target_plan=target_plan)
    if not bool(torch.isfinite(result).all()):
        raise ValueError("nonfinite tiled conditional NLL")
    return result
