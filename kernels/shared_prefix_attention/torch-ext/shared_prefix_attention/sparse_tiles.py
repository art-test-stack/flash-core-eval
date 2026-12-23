"""CPU classification of compact K2a FA4 sparse tile metadata.

Uses the K1 pins and aux vectors from branch_mask.py. Classification
keeps per-tile segment fragments and visits only same-segment or prefix tiles.
O(M×max_entries) int32 metadata reaches the kernel.
The dense expansion is a diagnostic checked against the independent L1 oracle.

Pinned flash_attn/cute contracts:
* block_sparsity.py::BlockSparseTensorsTorch uses cnt(B,H,M), idx(B,H,M,E),
  optional full lists, block_size and optional varlen fields. Fixed-length counts
  are 3D, indices 4D, and E<=N. Readers use entries before cnt. Batch/head dimensions
  may broadcast. The single packed batch emits (1,1,M,...) for native GQA;
  cu_total_m_blocks/cu_block_idx_offsets stay None on this fixed-length path.
* normalize_block_sparse_config requires block_size[1]==tile_n on SM90
  (allow_kv_subtile=False), and block_size[0] a multiple of q_stage*tile_m.
  Our q_stage is 1, with one sparse block per kernel tile.
* compute_block_sparsity.py::BlockSparsityKernel classifies real pairs only:
  all visible -> full list, some visible -> mask list, none -> skipped.
* block_sparse_utils.py::consume_block_sparse_loads runs full-list blocks with
  mask_mod=None and mask-list blocks with the K1 predicate. Lists are ascending:
  mask_seqlen applies to the first processed (last stored) block, ensuring the
  tail KV block masks padded lanes. Full therefore means all REAL pairs visible.
* interface.py::_tile_size_fwd_sm90 uses the non-causal rule because mask_mod
  forces causal=False/local=False. sm90_fwd_tile_size mirrors that rule with
  head_dim_v==head_dim and the sparse block-size feedback.

Original unique (T,H,D) Q/K/V remain one packed batch-1 sequence. Only the bound
attention callable retains schedules across layers."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby, product
from typing import NamedTuple, Optional

import torch

from .branch_mask import (
    DAO_FLASH_ATTENTION_PIN,
    FA4_HUB_REV,
    FA4_VERSION,
    KERNELS_COMMUNITY_PIN,
    BranchMaskMetadata,
    _visibility_chunk,
    build_metadata,
    validate_layout,
    window_scalar,
)

__all__ = [
    "KERNELS_COMMUNITY_PIN",
    "DAO_FLASH_ATTENTION_PIN",
    "FA4_VERSION",
    "FA4_HUB_REV",
    "BlockSparseTensorsTorchView",
    "SparseTileMetadata",
    "sm90_fwd_tile_size",
    "ceildiv",
    "classify_tiles",
    "build_sparse_metadata",
    "validate_sparse_metadata",
    "expand_sparse_visibility",
    "tile_stats",
    "get_sparse_metadata",
]


def ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def sm90_fwd_tile_size(head_dim: int, *, sparse_block_size_q: Optional[int] = None) -> tuple[int, int]:
    """SM90 forward ``(tile_m, tile_n)`` — mirror of ``interface.py::_tile_size_fwd_sm90``.

    arch 9.x, ``is_causal=False, is_local=False`` (a ``mask_mod`` forces both
    off via ``_resolve_causal_local_window``) and ``head_dim_v == head_dim``
    (K1 requires ``k.shape[2] == q.shape[2]``).  ``sparse_block_size_q`` mirrors
    the upstream feedback of ``block_size[0]`` into the tile heuristic.
    """
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim % 8 != 0 or not 8 <= head_dim <= 256:
        raise ValueError(f"head_dim must be a multiple of 8 in [8, 256], got {head_dim!r}")
    if head_dim <= 64:
        if sparse_block_size_q is not None and sparse_block_size_q % 192 != 0:
            return (128, 128)
        return (192, 128)
    if head_dim <= 96:
        if sparse_block_size_q is not None and sparse_block_size_q % 192 != 0:
            return (128, 128)
        return (192, 144)  # non-causal
    if head_dim <= 128:
        return (128, 128)
    if head_dim <= 192:
        return (128, 112)  # head_dim_v > 128
    return (128, 80)  # head_dim 256


class BlockSparseTensorsTorchView(NamedTuple):
    """Duck-typed mirror of ``block_sparsity.BlockSparseTensorsTorch``.

    Same fields in the same order, so it can be passed directly as
    ``block_sparse_tensors=`` to the pinned ``flash_attn_func`` (K2b); upstream
    only accesses attributes (``.mask_block_cnt`` etc.) and shapes.  Built
    without importing the CuTe DSL, so this module stays CPU-importable.
    """

    mask_block_cnt: torch.Tensor
    mask_block_idx: torch.Tensor
    full_block_cnt: Optional[torch.Tensor] = None
    full_block_idx: Optional[torch.Tensor] = None
    cu_total_m_blocks: Optional[torch.Tensor] = None
    cu_block_idx_offsets: Optional[torch.Tensor] = None
    block_size: Optional[tuple[int, int]] = None
    dq_write_order: Optional[torch.Tensor] = None
    dq_write_order_full: Optional[torch.Tensor] = None
    spt: Optional[bool] = None


@dataclass(frozen=True)
class SparseTileMetadata:
    """Compact FA4 block-sparse metadata for one packed batch + tile/window config.

    Fixed-length packing (batch size 1, ``cu_seqlens=None``): ``mask_block_cnt``
    is ``(1, 1, M)`` int32 and ``mask_block_idx`` is ``(1, 1, M, E_mask)`` int32
    (``E_mask = max(1, max_m cnt)``; only entries ``< cnt`` are read by FA4,
    padding is 0); likewise ``full_block_cnt``/``full_block_idx``.  The head
    dim is 1 and broadcasts (required for ``pack_gqa``, harmless for MHA):
    visibility is head-independent, so GQA needs no per-head metadata.
    ``block_size == (tile_m, tile_n)`` (one sparse block per kernel tile, as
    SM90 requires).  ``cu_total_m_blocks``/``cu_block_idx_offsets`` stay
    ``None`` — they are only required on the varlen path, which the C5 single
    packed sequence does not use.  Index lists are **ascending** in n_block so
    the tail KV block (the only one that may contain ``k >= T`` lanes) is the
    last stored entry of its list and receives the kernel's ``mask_seqlen``
    masking.
    """

    mask_block_cnt: torch.Tensor  # (1, 1, M) int32
    mask_block_idx: torch.Tensor  # (1, 1, M, E_mask) int32, ascending, 0-padded
    full_block_cnt: torch.Tensor  # (1, 1, M) int32
    full_block_idx: torch.Tensor  # (1, 1, M, E_full) int32, ascending, 0-padded
    block_size: tuple[int, int]  # (tile_m, tile_n)
    T: int
    window: Optional[int]  # logical sliding window as passed (None = no window)
    cu_total_m_blocks: Optional[torch.Tensor] = None
    cu_block_idx_offsets: Optional[torch.Tensor] = None

    @property
    def tile_m(self) -> int:
        return self.block_size[0]

    @property
    def tile_n(self) -> int:
        return self.block_size[1]

    @property
    def num_m_blocks(self) -> int:
        return ceildiv(self.T, self.tile_m)

    @property
    def num_n_blocks(self) -> int:
        return ceildiv(self.T, self.tile_n)

    def to(self, device) -> "SparseTileMetadata":
        return SparseTileMetadata(
            mask_block_cnt=self.mask_block_cnt.to(device),
            mask_block_idx=self.mask_block_idx.to(device),
            full_block_cnt=self.full_block_cnt.to(device),
            full_block_idx=self.full_block_idx.to(device),
            block_size=self.block_size,
            T=self.T,
            window=self.window,
            cu_total_m_blocks=None if self.cu_total_m_blocks is None else self.cu_total_m_blocks.to(device),
            cu_block_idx_offsets=None
            if self.cu_block_idx_offsets is None
            else self.cu_block_idx_offsets.to(device),
        )

    def as_block_sparse_tensors_torch(self) -> BlockSparseTensorsTorchView:
        """The pinned ``BlockSparseTensorsTorch`` interface (fixed-length path)."""
        return BlockSparseTensorsTorchView(
            mask_block_cnt=self.mask_block_cnt,
            mask_block_idx=self.mask_block_idx,
            full_block_cnt=self.full_block_cnt,
            full_block_idx=self.full_block_idx,
            cu_total_m_blocks=self.cu_total_m_blocks,
            cu_block_idx_offsets=self.cu_block_idx_offsets,
            block_size=self.block_size,
        )

    def tile_lists(self) -> tuple[list[list[int]], list[list[int]]]:
        """Per-m-block ``(full_lists, mask_lists)`` of ascending n-block indices."""
        full_lists, mask_lists = [], []
        for m in range(self.num_m_blocks):
            fc = int(self.full_block_cnt[0, 0, m])
            mc = int(self.mask_block_cnt[0, 0, m])
            full_lists.append([int(x) for x in self.full_block_idx[0, 0, m, :fc].tolist()])
            mask_lists.append([int(x) for x in self.mask_block_idx[0, 0, m, :mc].tolist()])
        return full_lists, mask_lists


def _check_tile_size(name: str, v) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError(f"{name} must be a positive int, got {v!r}")
    return v


def classify_tiles(
    md: BranchMaskMetadata,
    window=None,
    *,
    tile_m: int,
    tile_n: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Schedule only visible key tiles from segment fragments and position bounds.

    Each candidate tile is full when every real pair is visible and partial
    when only some pairs are visible. Tail padding is handled by FA4. Sorted
    key positions resolve partial logical-window intersections even when
    positions do not follow physical order.
    """
    tile_m = _check_tile_size("tile_m", tile_m)
    tile_n = _check_tile_size("tile_n", tile_n)
    w = window_scalar(window)
    segments = md.seg_id.tolist()
    roots = md.root_segment.tolist()
    positions = md.positions.tolist()

    def fragments(width):
        for start in range(0, md.T, width):
            groups = []
            for segment, indices in groupby(range(start, min(start + width, md.T)), segments.__getitem__):
                indices = list(indices)
                groups.append((segment, roots[indices[0]],
                               sorted(positions[index] for index in indices)))
            yield groups

    key_blocks = list(fragments(tile_n))
    blocks_by_segment = defaultdict(set)
    for n, keys in enumerate(key_blocks):
        for segment, _, _ in keys:
            blocks_by_segment[segment].add(n)

    full_lists, mask_lists = [], []
    for queries in fragments(tile_m):
        candidates = set()
        for segment, root, _ in queries:
            candidates.update(blocks_by_segment[segment])
            if root >= 0:
                candidates.update(blocks_by_segment[root])
        full, masked = [], []
        for n in sorted(candidates):
            all_pairs, any_pair = True, False
            for (qs, root, qpos), (ks, _, kpos) in product(queries, key_blocks[n]):
                allowed = ks in (qs, root)
                if allowed and kpos[-1] <= qpos[0] and kpos[0] > qpos[-1] - w:
                    any_pair = True
                    continue
                all_pairs = False
                if allowed and not any_pair and kpos[0] <= qpos[-1] and kpos[-1] > qpos[0] - w:
                    any_pair = any(bisect_right(kpos, q) > bisect_right(kpos, q - w) for q in qpos)
                if any_pair:
                    break
            if all_pairs:
                full.append(n)
            elif any_pair:
                masked.append(n)
        full_lists.append(full)
        mask_lists.append(masked)
    return full_lists, mask_lists


def build_sparse_metadata(
    segments,
    positions,
    *,
    head_dim: Optional[int] = None,
    tile_m: Optional[int] = None,
    tile_n: Optional[int] = None,
    window=None,
    device=None,
) -> SparseTileMetadata:
    """Build the compact FA4 block-sparse metadata for one packed batch.

    Tile dimensions come either from ``head_dim`` (production mapping:
    :func:`sm90_fwd_tile_size`, i.e. the SM90 kernel tiles for that head dim
    with ``mask_mod`` forcing causal/local off) or from explicit ``tile_m``/
    ``tile_n`` (CPU tests with small adversarial tiles).  Exactly one of the
    two forms must be given.  ``window`` is the per-layer logical sliding
    window; it is part of the metadata (and of the cache key), not baked into
    the batch aux tensors.
    """
    if head_dim is not None and (tile_m is not None or tile_n is not None):
        raise ValueError("pass either head_dim or explicit tile_m/tile_n, not both")
    if head_dim is not None:
        tile_m, tile_n = sm90_fwd_tile_size(head_dim)
        # Consistency with the upstream feedback of block_size[0] into the
        # tile heuristic (interface.py::get_fwd_config -> _tile_size_fwd_sm90).
        if sm90_fwd_tile_size(head_dim, sparse_block_size_q=tile_m) != (tile_m, tile_n):
            raise ValueError(
                f"block_size[0]={tile_m} is not self-consistent for head_dim={head_dim}"
            )
    else:
        if tile_m is None or tile_n is None:
            raise ValueError("provide head_dim or both tile_m and tile_n")
        tile_m = _check_tile_size("tile_m", tile_m)
        tile_n = _check_tile_size("tile_n", tile_n)

    md = build_metadata(segments, positions)  # validates the C3 layout
    T = md.T
    w = window_scalar(window)
    M, N = ceildiv(T, tile_m), ceildiv(T, tile_n)
    full_lists, mask_lists = classify_tiles(md, window, tile_m=tile_m, tile_n=tile_n)

    e_mask = max([1] + [len(l) for l in mask_lists])
    e_full = max([1] + [len(l) for l in full_lists])
    mask_cnt = torch.zeros((1, 1, M), dtype=torch.int32)
    mask_idx = torch.zeros((1, 1, M, e_mask), dtype=torch.int32)
    full_cnt = torch.zeros((1, 1, M), dtype=torch.int32)
    full_idx = torch.zeros((1, 1, M, e_full), dtype=torch.int32)
    for m in range(M):
        mask_cnt[0, 0, m] = len(mask_lists[m])
        full_cnt[0, 0, m] = len(full_lists[m])
        if mask_lists[m]:
            mask_idx[0, 0, m, : len(mask_lists[m])] = torch.tensor(mask_lists[m], dtype=torch.int32)
        if full_lists[m]:
            full_idx[0, 0, m, : len(full_lists[m])] = torch.tensor(full_lists[m], dtype=torch.int32)

    meta = SparseTileMetadata(
        mask_block_cnt=mask_cnt,
        mask_block_idx=mask_idx,
        full_block_cnt=full_cnt,
        full_block_idx=full_idx,
        block_size=(tile_m, tile_n),
        T=T,
        window=window,
    )
    # sanity: encoded window must round-trip
    assert window_scalar(meta.window) == w
    meta = validate_sparse_metadata(meta, segments, positions, window=window)
    if device is not None:
        meta = meta.to(device)
    return meta


def validate_sparse_metadata(
    meta: SparseTileMetadata,
    segments,
    positions,
    *,
    window=None,
) -> SparseTileMetadata:
    """Structural validation against the pinned fixed-length interface rules.

    Checks shapes/dtypes, ``block_size == (tile_m, tile_n)`` with
    ``M == ceildiv(T, tile_m)``, ``N == ceildiv(T, tile_n)``, ``1 <= E <= N``,
    counts in ``[0, E]``, indices ``< N``, strictly ascending within each list,
    zero padding past the count, full/mask lists disjoint, varlen fields
    ``None`` on the fixed-length path, and that the encoded window matches.
    Returns ``meta`` unchanged (raises on any violation).
    """
    if not isinstance(meta, SparseTileMetadata):
        raise TypeError(f"expected SparseTileMetadata, got {type(meta).__name__}")
    seg, pos = validate_layout(segments, positions, meta.T, window)
    T = meta.T
    tile_m, tile_n = meta.block_size
    _check_tile_size("block_size[0]", tile_m)
    _check_tile_size("block_size[1]", tile_n)
    M, N = ceildiv(T, tile_m), ceildiv(T, tile_n)
    if window_scalar(meta.window) != window_scalar(window):
        raise ValueError(f"metadata window {meta.window!r} != requested window {window!r}")
    if meta.cu_total_m_blocks is not None or meta.cu_block_idx_offsets is not None:
        raise ValueError(
            "cu_total_m_blocks/cu_block_idx_offsets are varlen-only; the C5 single packed "
            "sequence (b=1, cu_seqlens=None) uses the fixed-length path and must leave them None"
        )
    for name, cnt, idx in (
        ("mask", meta.mask_block_cnt, meta.mask_block_idx),
        ("full", meta.full_block_cnt, meta.full_block_idx),
    ):
        if cnt.dtype != torch.int32 or idx.dtype != torch.int32:
            raise ValueError(f"{name}_block_cnt/idx must be int32, got {cnt.dtype}/{idx.dtype}")
        if cnt.shape != (1, 1, M) or idx.shape[:3] != (1, 1, M):
            raise ValueError(
                f"{name}_block_cnt must be (1,1,{M}) and {name}_block_idx (1,1,{M},E), "
                f"got {tuple(cnt.shape)}/{tuple(idx.shape)}"
            )
        E = idx.shape[3]
        if not 1 <= E <= max(N, 1):
            raise ValueError(f"{name}_block_idx last dim E={E} must be in [1, {max(N, 1)}]")
        for m in range(M):
            c = int(cnt[0, 0, m])
            if not 0 <= c <= E:
                raise ValueError(f"{name}_block_cnt[{m}]={c} out of [0, {E}]")
            entries = [int(x) for x in idx[0, 0, m, :c].tolist()]
            if any(not 0 <= x < N for x in entries):
                raise ValueError(f"{name}_block_idx[{m}] has out-of-range n_block: {entries} (N={N})")
            if entries != sorted(entries) or len(set(entries)) != len(entries):
                raise ValueError(
                    f"{name}_block_idx[{m}] must be strictly ascending (tail block last for "
                    f"mask_seqlen), got {entries}"
                )
            if any(int(x) != 0 for x in idx[0, 0, m, c:].tolist()):
                raise ValueError(f"{name}_block_idx[{m}] padding past cnt must be 0")
    full_lists, mask_lists = meta.tile_lists()
    for m in range(M):
        if set(full_lists[m]) & set(mask_lists[m]):
            raise ValueError(f"n_block in both full and mask lists for m={m}")
    return meta


def expand_sparse_visibility(
    meta: SparseTileMetadata,
    md: Optional[BranchMaskMetadata] = None,
    *,
    segments=None,
    positions=None,
    window=None,
) -> torch.Tensor:
    """CPU oracle: expand the sparse metadata back to a dense ``(T, T)`` mask.

    Full tiles contribute all their real pairs; partial tiles contribute
    exactly the K1 element predicate; invisible tiles contribute nothing.
    Test/oracle helper only — never produced on the kernel path.  Must equal
    ``flash_core_eval.attention.build_visibility`` exactly (see tests).
    """
    if md is None:
        if segments is None or positions is None:
            raise ValueError("provide md or segments+positions")
        md = build_metadata(segments, positions)
    if md.T != meta.T:
        raise ValueError(f"metadata T={meta.T} != batch T={md.T}")
    if window is None:
        window = meta.window
    if window_scalar(window) != window_scalar(meta.window):
        raise ValueError(f"window {window!r} does not match metadata window {meta.window!r}")
    w = window_scalar(window)
    T = meta.T
    tile_m, tile_n = meta.block_size
    seg_id = md.seg_id.to(torch.long)
    roots = md.root_segment
    pos = md.positions.to(torch.long)
    vis = torch.zeros((T, T), dtype=torch.bool)
    full_lists, mask_lists = meta.tile_lists()
    for m in range(meta.num_m_blocks):
        q0, q1 = m * tile_m, min((m + 1) * tile_m, T)
        for n in full_lists[m]:
            k0, k1 = n * tile_n, min((n + 1) * tile_n, T)
            vis[q0:q1, k0:k1] = True
        if mask_lists[m]:
            pred = _visibility_chunk(seg_id, roots, pos, w, slice(q0, q1))
            for n in mask_lists[m]:
                k0, k1 = n * tile_n, min((n + 1) * tile_n, T)
                vis[q0:q1, k0:k1] = pred[:, k0:k1]
    return vis


def tile_stats(meta: SparseTileMetadata) -> dict:
    """Tile counts and metadata size vs a dense ``(T, T)`` mask."""
    full_lists, mask_lists = meta.tile_lists()
    n_full = sum(len(l) for l in full_lists)
    n_mask = sum(len(l) for l in mask_lists)
    total = meta.num_m_blocks * meta.num_n_blocks
    n_entries = int(meta.mask_block_idx.numel() + meta.full_block_idx.numel())
    n_cnt = int(meta.mask_block_cnt.numel() + meta.full_block_cnt.numel())
    return {
        "T": meta.T,
        "tile_m": meta.tile_m,
        "tile_n": meta.tile_n,
        "num_m_blocks": meta.num_m_blocks,
        "num_n_blocks": meta.num_n_blocks,
        "total_tiles": total,
        "full_tiles": n_full,
        "partial_tiles": n_mask,
        "skipped_tiles": total - n_full - n_mask,
        "executed_tiles": n_full + n_mask,
        "metadata_int32_entries": n_cnt + n_entries,
        "dense_mask_entries": meta.T * meta.T,
    }


# Public diagnostics must never expose another invocation's schedule.
get_sparse_metadata = build_sparse_metadata
