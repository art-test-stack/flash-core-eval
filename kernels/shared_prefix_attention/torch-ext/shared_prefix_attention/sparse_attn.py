"""K2b sparse execution over the pinned FA4 op, sharing K1's _fa4_invoke.

Pins/version come from branch_mask.py. The original contiguous unique (T,H,D)
Q/K/V become batch-1 unsqueeze views; no copied/expanded/gathered/paged K/V.
block_sparse_tensors supplies K2a metadata and mask_mod supplies K1's predicate.
Full-list blocks bypass mask_mod, partial blocks use it, invisible tiles are
skipped. K1 mask-only passes no sparse tensors and remains a separate comparator.
Native online softmax, MMA and scheduling arithmetic stay upstream.

Pinned SM90 constraints: block_size[1]==tile_n, block_size[0] a multiple of
q_stage*tile_m (q_stage=1), with block-size feedback into the tile heuristic.
GQA requires head dimension 1 in sparse metadata, broadcast over native heads.
Ascending lists put tail masking on the last stored entry. A custom mask forces
causal=False/local=False; logical causality/window come from aux tensors/scalars.
See sparse_tiles.py for the fixed-length ABI and upstream source locations.

Only bound operations retain device metadata. Each binding owns the layout
and builds its sparse schedules lazily per (head_dim, window)."""

from __future__ import annotations

import torch

from . import root_varlen
from .branch_mask import (
    DAO_FLASH_ATTENTION_PIN,
    FA4_HUB_REV,
    FA4_VERSION,
    KERNELS_COMMUNITY_PIN,
    _fa4_invoke,
    _validate_fa4_inputs,
    branch_mask_mod,
    build_metadata,
    expand_visibility_from_metadata,
    validate_layout,
    window_scalar,
)
from .sparse_tiles import (
    SparseTileMetadata,
    build_sparse_metadata,
    expand_sparse_visibility,
    sm90_fwd_tile_size,
    tile_stats,
    validate_sparse_metadata,
)

__all__ = [
    "KERNELS_COMMUNITY_PIN",
    "DAO_FLASH_ATTENTION_PIN",
    "FA4_VERSION",
    "FA4_HUB_REV",
    "bind_shared_prefix_attn",
    "shared_prefix_attn_func",
    "shared_prefix_attn_varlen_func",
    "validate_sparse_for_invocation",
    "shared_prefix_attn_fa4_sparse",
    "prepared_tile_metrics",
]


# ---------------------------------------------------------------------------
# Invocation-time validation of the sparse metadata against the pinned SM90
# interface rules — every check raises BEFORE any kernel call.
# ---------------------------------------------------------------------------


def validate_sparse_for_invocation(
    meta,
    segments,
    positions,
    *,
    T: int,
    head_dim: int,
    window=None,
    device=None,
) -> SparseTileMetadata:
    """Validate K2a sparse metadata for the pinned FA4 SM90 invocation.

    Enforces, in order (all ``ValueError``/``TypeError``, before any call):
    type; ``meta.T == T``; all four index/count tensors on ``device``; head dim
    1 (broadcast — required with ``pack_gqa``); SM90 ``block_size`` constraints
    against :func:`sm90_fwd_tile_size` for this ``head_dim`` (``block_size[1] ==
    tile_n``, ``block_size[0]`` a multiple of ``tile_m``, self-consistent with
    the ``block_size[0]`` feedback into the tile heuristic); then the full
    structural validation of :func:`sparse_tiles.validate_sparse_metadata`
    (shapes/dtypes, ascending compact lists, disjoint full/mask, varlen fields
    ``None`` on the fixed-length path, window match).  Returns ``meta``.
    """
    if not isinstance(meta, SparseTileMetadata):
        raise TypeError(f"sparse_metadata must be a SparseTileMetadata, got {type(meta).__name__}")
    if meta.T != T:
        raise ValueError(f"sparse metadata T={meta.T} does not match q T={T} (same batch required)")
    for name in ("mask_block_cnt", "mask_block_idx", "full_block_cnt", "full_block_idx"):
        t = getattr(meta, name)
        if device is not None and t.device != torch.device(device):
            raise ValueError(
                f"sparse metadata {name} device {t.device} != expected device {torch.device(device)}"
            )
    if (
        meta.mask_block_cnt.dim() != 3
        or meta.mask_block_idx.dim() != 4
        or meta.mask_block_cnt.shape[1] != 1
        or meta.mask_block_idx.shape[1] != 1
    ):
        raise ValueError(
            "block-sparse head dim must be 1 (broadcast over heads; required with pack_gqa), got "
            f"cnt {tuple(meta.mask_block_cnt.shape)} / idx {tuple(meta.mask_block_idx.shape)}"
        )
    # SM90 constraints (normalize_block_sparse_config at the pin): with
    # allow_kv_subtile=False on SM90, block_size[1] == tile_n; block_size[0] a
    # multiple of q_stage*tile_m (q_stage==1 on SM90 fwd).  tile_m/tile_n come
    # from _tile_size_fwd_sm90 with the block_size[0] feedback, mirrored by
    # sm90_fwd_tile_size(head_dim, sparse_block_size_q=block_size[0]).
    bs_m, bs_n = meta.block_size
    tile_m, tile_n = sm90_fwd_tile_size(head_dim, sparse_block_size_q=bs_m)
    if bs_n != tile_n:
        raise ValueError(
            f"SM90 requires block_size[1] == tile_n: got block_size={meta.block_size}, "
            f"tile_n={tile_n} for head_dim={head_dim} (allow_kv_subtile=False on SM90)"
        )
    if bs_m % tile_m != 0:
        raise ValueError(
            f"SM90 requires block_size[0] to be a multiple of tile_m: got block_size[0]={bs_m}, "
            f"tile_m={tile_m} for head_dim={head_dim}"
        )
    # full structural validation (also checks the window matches)
    return validate_sparse_metadata(meta, segments, positions, window=window)


# ---------------------------------------------------------------------------
# Entry point: sparse FA4 shared-prefix attention over original Q/K/V.
# ---------------------------------------------------------------------------


def shared_prefix_attn_fa4_sparse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    segments,
    positions,
    scale=None,
    softcap=None,
    window=None,
) -> torch.Tensor:
    """Run sparse attention once using a private snapshot of the supplied layout."""
    if not isinstance(q, torch.Tensor):
        raise TypeError("q must be a torch.Tensor")
    op = bind_shared_prefix_attn(segments, positions, device=q.device, sparse=True)
    return op(q, k, v, scale=scale, softcap=softcap, window=window)


def bind_shared_prefix_attn(segments, positions, *, device, sparse=False, native_varlen=False):
    """Own one validated batch; reuse private device metadata across layers.

    This callable accepts only Q/K/V and layer settings: callers cannot replace
    its layout or supply raw metadata. Bind again for a different layout.
    """
    device = torch.device(device)
    if type(native_varlen) is not bool:
        raise TypeError("native_varlen must be bool")
    if native_varlen and any(torch.as_tensor(x).device.type != "cpu" for x in (segments, positions)):
        raise ValueError("native varlen requires host segment and position metadata")
    pos = torch.as_tensor(positions).cpu().clone()
    seg, pos = validate_layout(torch.as_tensor(segments).cpu().clone(), pos, pos.numel())
    if native_varlen:
        return root_varlen.bind(seg, pos, device, sparse)
    return _bind_validated(seg, pos, device, sparse)


def _bind_validated(seg, pos, device, sparse):
    md = build_metadata(seg, pos, device=device)
    device = md.seg_id.device
    sparse_configs = {}

    def operation(q, k, v, *, scale=None, softcap=None, window=None):
        T, D, scale_, softcap_ = _validate_fa4_inputs(q, k, v, scale, softcap, window)
        if T != md.T or q.device != device:
            raise ValueError(f"bound FA4 batch requires T={md.T}, device={device}; got T={T}, device={q.device}")
        if T == 0:
            return q.clone()
        blocks = None
        if sparse:
            key = (D, window)
            if key not in sparse_configs:
                # Validate host lists before upload, never read device lists back.
                meta = build_sparse_metadata(seg, pos, head_dim=D, window=window)
                validate_sparse_for_invocation(meta, seg, pos, T=T, head_dim=D,
                                               window=window, device="cpu")
                sparse_configs[key] = meta.to(device).as_block_sparse_tensors_torch()
            blocks = sparse_configs[key]
        return _fa4_invoke(q, k, v, scale=scale_, softcap=softcap_,
                          mask_mod=branch_mask_mod, aux_tensors=md.aux_tensors(),
                          aux_scalars=(window_scalar(window),), block_sparse_tensors=blocks)

    return operation


bind_shared_prefix_attn.segment_columns = 4
bind_shared_prefix_attn.native_varlen = True


def shared_prefix_attn_func(q, k, v, *, segments, positions, softmax_scale=None,
                            softcap=0.0, window_size=(None, None)):
    """Sparse causal attention on contiguous [B,T,H,D]. All T slots are real.

    Host positions are [B,T]. Segment offsets and root IDs are global across
    rows. Each row is independent, even when it contains multiple trees.
    """
    if any(not isinstance(x, torch.Tensor) or x.ndim != 4 or not x.is_contiguous()
           for x in (q, k, v)):
        raise ValueError("q, k, v must be contiguous [B,T,H,D] tensors")
    B, T = q.shape[:2]
    if k.shape[:2] != (B, T) or v.shape[:2] != (B, T):
        raise ValueError("q, k, v must share B and T")
    pos = torch.as_tensor(positions)
    if pos.device.type != "cpu" or pos.shape != (B, T):
        raise ValueError("positions must be a host [B,T] tensor")
    offsets = torch.arange(B + 1, device="cpu", dtype=torch.int32) * T
    out = shared_prefix_attn_varlen_func(
        q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), offsets,
        segments=segments, positions=pos.reshape(-1), softmax_scale=softmax_scale,
        softcap=softcap, window_size=window_size,
    )
    return out.view_as(q)


def shared_prefix_attn_varlen_func(q, k, v, cu_seqlens, *, segments, positions,
                                   softmax_scale=None, softcap=0.0, window_size=(None, None),
                                   native_varlen=False):
    """Sparse causal attention on contiguous [T_total,H,D] in input order.

    Host int32 offsets delimit independent sequences. The default is flattened.
    Native varlen requires one contiguous tree per sequence on SM90, BF16, D=128. A finite (left, 0)
    window includes the key at logical distance left.
    """
    if any(not isinstance(x, torch.Tensor) or x.ndim != 3 or not x.is_contiguous()
           for x in (q, k, v)):
        raise ValueError("q, k, v must be contiguous [T_total,H,D] tensors")
    cu = torch.as_tensor(cu_seqlens)
    if (cu.device.type != "cpu" or cu.dtype != torch.int32 or cu.ndim != 1
            or not cu.is_contiguous() or cu.numel() < 2 or cu[0] != 0
            or int(cu[-1]) != len(q) or (cu[1:] < cu[:-1]).any()):
        raise ValueError("cu_seqlens must be contiguous host int32 [B+1], nondecreasing from 0 to T_total")
    seg, pos = torch.as_tensor(segments), torch.as_tensor(positions)
    if seg.device.type != "cpu" or pos.device.type != "cpu" or seg.ndim != 2 or seg.shape[1] != 4:
        raise ValueError("expected host segments [S,4] and host positions [T_total]")
    seg, pos = validate_layout(seg.clone(), pos.clone(), len(q))
    # Locate each exclusive end in the first sequence ending there or later.
    # Its earliest possible key (including its root) must be in that sequence.
    starts = cu[torch.searchsorted(cu[1:], seg[:, 1].contiguous())]
    roots = seg[:, 3]
    earliest = torch.where(roots >= 0, seg[roots, 0], seg[:, 0])
    if (earliest < starts).any():
        raise ValueError("segment or root crosses a batch boundary")

    left, right = window_size
    if left is None and right is None:
        window = None
    elif type(left) is int and left >= 0 and type(right) is int and right == 0:
        window = left + 1
    else:
        raise ValueError("window_size must be (None, None) or (nonnegative left, 0)")
    if type(softcap) in (float, int) and softcap == 0:
        softcap = None
    if type(native_varlen) is not bool:
        raise TypeError("native_varlen must be bool")
    op = (root_varlen.bind(seg, pos, q.device, True, cu) if native_varlen
          else _bind_validated(seg, pos, q.device, sparse=True))
    return op(q, k, v, scale=softmax_scale, softcap=softcap, window=window)


# ---------------------------------------------------------------------------
# PREPARED metrics: executed tile counts vs theoretical allowed pairs.
# Oracle/reporting helper ONLY — the kernel path never expands a dense mask.
# ---------------------------------------------------------------------------


def prepared_tile_metrics(meta: SparseTileMetadata, segments=None, positions=None, *, window=None) -> dict:
    """Executed tile counts vs theoretical allowed pairs for one config.

    PREPARED metric for the K2b comparison report (and the prepared GPU test);
    expands the tiny dense predicate on CPU purely to count allowed pairs —
    never used on the kernel path.  ``theoretical_allowed_pairs`` is the exact
    number of visible ``(q, k)`` pairs (K1 predicate = L1 oracle);
    ``executed_tile_pairs`` is the padded upper bound ``executed_tiles *
    tile_m * tile_n`` of pairs the kernel may touch (full + partial tiles).
    """
    if segments is None or positions is None:
        raise ValueError("provide segments and positions for the metrics expansion")
    md = build_metadata(segments, positions)
    if md.T != meta.T:
        raise ValueError(f"metadata T={meta.T} != batch T={md.T}")
    if window is None:
        window = meta.window
    vis = expand_visibility_from_metadata(md, window)
    st = tile_stats(meta)
    allowed = int(vis.sum())
    executed_tile_pairs = st["executed_tiles"] * meta.tile_m * meta.tile_n
    # exactness cross-check (oracle only): the sparse expansion equals the
    # token-level predicate, so every allowed pair sits in an executed tile.
    assert torch.equal(expand_sparse_visibility(meta, md, window=window), vis)
    out = dict(st)
    out.update(
        theoretical_allowed_pairs=allowed,
        total_pairs=meta.T * meta.T,
        executed_tile_pairs=executed_tile_pairs,
        executed_tile_pairs_over_allowed=(executed_tile_pairs / allowed) if allowed else None,
        skip_ratio=(st["skipped_tiles"] / st["total_tiles"]) if st["total_tiles"] else None,
    )
    return out
