"""K1 direct FA4 mask-only comparator for C5 shared-prefix attention.

Upstream pins and version are the constants below (TODO §14 K0-FA4).
See gpu_parity_plan.md for separate reporting of CuTe DSL JIT and warm execution.
This arm can execute masked tiles. K2 supplies sparse
scheduling without replacing the native MMA, softmax or memory pipeline.

One batch-1 packed sequence uses original contiguous unique (T,H,D) Q/K/V via
unsqueeze views, without copies, expanded K/V or pages. Int32 vectors encode segment ID,
prefix length, logical position and (for explicit roots) root segment ID.
Window is a runtime aux scalar. FA4 handles scaling and softcap. Native GQA retains compact K/V.

Pinned source constraints:
* mask.py::call_mask_mod calls (batch, head, q_idx, kv_idx, seqlen_info,
  aux_tensors[, aux_scalars]). False entries become -inf.
* interface.py::_resolve_causal_local_window forces causal=False/local=False
  with mask_mod, so the callback encodes logical causality and window itself.
* _flash_attn_fwd enables native pack_gqa automatically. Softcap follows
  scale -> softcap*tanh(score/softcap) -> mask -> softmax, matching L1.
* utils.py::compute_fastdiv_mods and pack_gqa.py::pack_gqa_layout wrap callback
  indices into physical [0,T), including the GQA fold. Padded lanes are clamped
  before aux reads (tests/cute/mask_mod_definitions.py::read_aux_clamped).
* tests/cute/test_mask_mod.py supplies the aux_scalars Int32 indexing idiom.

Visibility is (same segment OR key in the declared root), AND key logical
position <= query logical position, AND their distance < window. The independent
scalar mirror and L1 oracle check the vectorized CPU expansion. Dense expansion
serves diagnostics. The kernel callback reads compact metadata. Unsupported
layout, Q/K/V, device, head dimension, dtype and layer configuration fail explicitly."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib.metadata import version

import torch

from . import _validation

FA4_VERSION = "4.0.0b45"

# aux_tensors slot layout (fixed contract with the DSL mask_mod).
AUX_SEG_ID = 0  # (T,) int32 — segment id per packed token
AUX_SEG_PREFIX_LEN = 1  # (T,) int32 — prefix length of the token's segment
AUX_POSITIONS = 2  # (T,) int32 — branch-local logical positions
AUX_ROOT_SEGMENT = 3  # optional (T,) int32 — independent root, or -1
NUM_AUX_TENSORS = 3  # legacy three-column layout

# aux_scalars slot layout.
SCALAR_WINDOW = 0  # int — logical sliding window

# Valid positions are strictly below this sentinel, so every distance fits.
NO_WINDOW = 1 << 30

_FA4_DTYPES = (torch.bfloat16, torch.float16)

__all__ = [
    "FA4_VERSION",
    "AUX_SEG_ID",
    "AUX_SEG_PREFIX_LEN",
    "AUX_ROOT_SEGMENT",
    "AUX_POSITIONS",
    "NUM_AUX_TENSORS",
    "SCALAR_WINDOW",
    "NO_WINDOW",
    "BranchMaskMetadata",
    "build_metadata",
    "window_scalar",
    "validate_layout",
    "visibility_element",
    "expand_visibility_from_metadata",
    "expand_visibility",
    "branch_mask_mod",
    "shared_prefix_attn_fa4",
    "fa4_available",
]

# ---------------------------------------------------------------------------
# Optional CuTe DSL imports.  The mask_mod below is only ever *executed* under
# the FA4 JIT on GPU; on a CPU-only box the module still imports (for the CPU
# predicate/metadata parity tests) and branch_mask_mod raises if called.
# ---------------------------------------------------------------------------

try:  # pragma: no cover - requires the pinned FA4 install + CUDA toolchain
    import cutlass
    import cutlass.cute as cute
    from flash_attn.cute.utils import scalar_to_ssa

    _HAVE_FA4_DSL = True
except Exception:  # pragma: no cover - CPU-only environment
    cutlass = None
    cute = None
    _HAVE_FA4_DSL = False


@cache
def _fa4_interface():
    if version("flash-attn-4") != FA4_VERSION:
        raise RuntimeError(f"expected flash-attn-4=={FA4_VERSION}")
    from flash_attn.cute import interface
    return interface


def fa4_available() -> bool:
    """True iff the pinned FA4 CuTe DSL (cutlass/cute) is importable here."""
    if not _HAVE_FA4_DSL:
        return False
    try:  # pragma: no cover - requires FA4 install
        _load_fa4_flash_attn_func()
        return True
    except Exception:
        return False


def validate_layout(segments, positions, T: int, window=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate the C3 segment table / positions exactly like the L1 oracle.

    Segments partition the flat token buffer. The optional fourth column
    names the root segment of each branch (-1 for independent segments).
    The three-column layout retains the legacy root at position zero.
    """
    seg, pos = _validation.layout_tensors(segments, positions, T)
    if bool(((pos < 0) | (pos >= NO_WINDOW)).any()):
        raise ValueError(f"positions must be in [0, {NO_WINDOW})")
    _validation.validate_window(window)
    if T or len(seg):
        _validation.validate_segments(seg, T)
    return seg, pos


def window_scalar(window) -> int:
    """Encode the C5 ``window`` as the int32 ``aux_scalars[SCALAR_WINDOW]``.

    ``None`` becomes :data:`NO_WINDOW` so the mod's window clause is always
    true, exactly matching the oracle's ``window=None``.
    """
    if window is None:
        return NO_WINDOW
    _validation.validate_window(window)
    if window >= NO_WINDOW:
        raise ValueError(f"window must be < {NO_WINDOW}, got {window}")
    return int(window)


# ---------------------------------------------------------------------------
# Host-side metadata: built ONCE per batch, reused across layers.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BranchMaskMetadata:
    """Compact device metadata for the branch-aware mask_mod.

    Three ``(T,)`` int32 tensors on one device, derived from the C3
    ``segments``/``positions`` exactly once per batch:

    * ``seg_id[t]`` — segment id of packed token ``t`` (aux slot 0);
    * ``seg_prefix_len[t]`` — prefix length of token ``t``'s segment (aux slot 1);
    * ``positions[t]`` — branch-local logical position (aux slot 2).

    An explicit-root layout adds root IDs at aux slot 3.

    Per-layer config (window) is *not* baked in; it travels per call as
    ``aux_scalars=(window_scalar(window, T),)``.
    """

    seg_id: torch.Tensor
    seg_prefix_len: torch.Tensor
    positions: torch.Tensor
    T: int
    _roots: torch.Tensor | None = None

    @property
    def root_segment(self) -> torch.Tensor:
        return self._roots if self._roots is not None else (self.seg_prefix_len > 0).int() - 1

    def aux_tensors(self) -> list[torch.Tensor]:
        tensors = [self.seg_id, self.seg_prefix_len, self.positions]
        if self._roots is not None:
            tensors.append(self._roots)
        return tensors


def build_metadata(segments, positions, *, device=None) -> BranchMaskMetadata:
    """Build the FA4 aux tensors for one packed batch (call once per batch).

    ``segments``/``positions`` follow C3 (see :func:`validate_layout`).  The
    result holds contiguous int32 ``(T,)`` tensors, moved to ``device``
    when given, for reuse across all layers of the batch.
    """
    pos = _validation._as_int_tensor(positions, "positions")
    if pos.dim() != 1:
        raise ValueError(f"positions must have shape (T,), got {tuple(pos.shape)}")
    seg, pos = validate_layout(segments, pos, len(pos))
    return _metadata_from_layout(seg, pos, device)


def _metadata_from_layout(seg, pos, device):
    """Build compact metadata immediately after validating the supplied layout."""
    T = len(pos)
    seg_id = torch.zeros(T, dtype=torch.long)
    for s in range(seg.shape[0]):
        a, b = int(seg[s, 0]), int(seg[s, 1])
        if b > a:
            seg_id[a:b] = s
    roots = seg[:, 3][seg_id].to(device=device, dtype=torch.int32) if seg.shape[1] == 4 else None
    return BranchMaskMetadata(seg_id.to(device=device, dtype=torch.int32),
                              seg[:, 2][seg_id].to(device=device, dtype=torch.int32),
                              pos.to(device=device, dtype=torch.int32), T, roots)


# ---------------------------------------------------------------------------
# The C5 predicate — scalar form (mirrored line-by-line by the DSL mask_mod)
# and vectorized CPU expansion used for parity tests.
# ---------------------------------------------------------------------------


def visibility_element(seg_id, seg_prefix_len, positions, window: int, q: int, k: int, *, root_segment=None) -> bool:
    """Scalar C5 visibility predicate in packed physical coordinates.

    This is the exact predicate the DSL ``branch_mask_mod`` computes; each
    clause maps 1:1 (see the DSL function below):

    * same segment or the query's root segment;
    * ``positions[k] <= positions[q]`` — logical causal;
    * ``positions[q] - positions[k] < window`` — logical sliding window.
    """
    same_segment = int(seg_id[q]) == int(seg_id[k])
    in_shared_prefix = (k < int(seg_prefix_len[q]) if root_segment is None
                        else int(seg_id[k]) == int(root_segment[q]))
    causal = int(positions[k]) <= int(positions[q])
    in_window = (int(positions[q]) - int(positions[k])) < int(window)
    return bool((same_segment or in_shared_prefix) and causal and in_window)


def _visibility_chunk(seg_id, roots, positions, window, queries):
    """CPU predicate on a query slice, with query-chunk × T scratch space."""
    same_segment = seg_id[None, :] == seg_id[queries, None]
    in_shared_prefix = seg_id[None, :] == roots[queries, None]
    causal = positions[None, :] <= positions[queries, None]
    in_window = (positions[queries, None] - positions[None, :]) < window
    return (same_segment | in_shared_prefix) & causal & in_window


def expand_visibility_from_metadata(md: BranchMaskMetadata, window=None) -> torch.Tensor:
    """Vectorized CPU expansion of the predicate from the aux tensors alone.

    Returns the dense ``(T, T)`` boolean visibility matrix
    ``vis[q, k]`` — test/oracle helper only, never produced on the kernel path.
    """
    return _visibility_chunk(md.seg_id, md.root_segment, md.positions, window_scalar(window), slice(None))


def expand_visibility(segments, positions, *, window=None) -> torch.Tensor:
    """CPU expansion of the intended token-level predicate (full ``(T, T)``).

    Builds the batch metadata (CPU) and evaluates the predicate from the aux
    tensors alone — the same metadata the DSL mask_mod reads on GPU.
    """
    md = build_metadata(segments, positions)
    return expand_visibility_from_metadata(md, window)


# ---------------------------------------------------------------------------
# DSL mask_mod — JIT-compiled by FA4 on GPU.  Constructs used are exactly the
# pinned idioms: call signature from mask.py::call_mask_mod, aux indexing from
# tests/cute/mask_mod_definitions.py (cute_document_mask / read_aux_clamped),
# aux_scalars from tests/cute/test_mask_mod.py::scalar_limit_mask, clamped
# global indices via seqlen_info.offset_q/offset_k + seqlen_q/seqlen_k.
# For the single packed sequence (b=1, no cu_seqlens) offsets are 0 and
# q_idx/kv_idx are physical token indices in [0, T) (compute_fastdiv_mods).
# ---------------------------------------------------------------------------

if _HAVE_FA4_DSL:  # pragma: no cover - GPU/JIT only

    @cute.jit
    def branch_mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
        # C5 predicate, mirror of visibility_element():
        seg_id = aux_tensors[AUX_SEG_ID]  # (T,) int32
        seg_pl = aux_tensors[AUX_SEG_PREFIX_LEN]
        pos = aux_tensors[AUX_POSITIONS]  # (T,) int32
        window = cutlass.Int32(aux_scalars[SCALAR_WINDOW])
        # Global packed indices (offsets are 0 for the single packed sequence);
        # clamp padded tile lanes before the aux reads (read_aux_clamped idiom).
        off_q = seqlen_info.offset_q
        off_k = seqlen_info.offset_k
        # SM90 passes one-element TensorSSA indices. The aux reads are scalar.
        q_glob = q_idx[0] + off_q
        kv_glob = kv_idx[0] + off_k
        q_safe = cutlass.min(q_glob, off_q + seqlen_info.seqlen_q - 1)
        kv_safe = cutlass.min(kv_glob, off_k + seqlen_info.seqlen_k - 1)
        key_segment = seg_id[kv_safe]
        same_segment = seg_id[q_safe] == key_segment
        if cutlass.const_expr(len(aux_tensors) > NUM_AUX_TENSORS):
            in_shared_prefix = aux_tensors[AUX_ROOT_SEGMENT][q_safe] == key_segment
        else:
            in_shared_prefix = kv_glob < seg_pl[q_safe]
        # logical causal + logical window on branch-local positions
        causal = pos[kv_safe] <= pos[q_safe]
        in_window = (pos[q_safe] - pos[kv_safe]) < window
        return scalar_to_ssa((same_segment | in_shared_prefix) & causal & in_window, cutlass.Boolean)

else:

    def branch_mask_mod(*args, **kwargs):  # pragma: no cover - CPU-only guard
        raise RuntimeError(
            "branch_mask_mod is a CuTe-DSL @cute.jit callback and can only run under the "
            f"pinned flash-attn-4=={FA4_VERSION} JIT on GPU. This environment has no "
            "cutlass/cute DSL, so the callback cannot compile here — by design it is not a "
            "fake Python mask. Use expand_visibility()/build_metadata() for CPU predicate "
            "parity."
        )


# ---------------------------------------------------------------------------
# Entry point: mask-only FA4 shared-prefix attention over original Q/K/V.
# ---------------------------------------------------------------------------


def _load_fa4_flash_attn_func():  # pragma: no cover - requires FA4 install
    try:
        return _fa4_interface().flash_attn_func
    except Exception as e:
        raise RuntimeError(
            "K1 FA4 backend unavailable: the pinned callable "
            f"flash_attn.cute.interface.flash_attn_func (flash-attn-4=={FA4_VERSION}) is not importable. "
            "CPU-only runs can still use build_metadata()/expand_visibility() for predicate "
            f"parity. Original import error: {e!r}"
        ) from e


def _require_sm90_cuda(q: torch.Tensor) -> None:
    """Device gate shared by the K1 mask-only and K2b sparse FA4 arms."""
    if q.device.type != "cuda":
        raise RuntimeError(
            f"FA4 path requires a CUDA device (SM90/Hopper target per K0-FA4); got {q.device}. "
            "No CUDA execution is performed on CPU-only machines — the predicate "
            "parity is covered by expand_visibility() vs the L1 oracle."
        )
    cc = torch.cuda.get_device_capability(q.device)
    if cc[0] != 9:
        raise RuntimeError(
            f"FA4 arms target SM90 (Hopper) per the pinned K0-FA4 evidence; got compute capability "
            f"{cc[0]}.{cc[1]}. Nothing Blackwell-specific (SM100+) is used or claimed."
        )


def _softcap_with_aux_scalars(softcap):
    from flash_attn.cute.utils import create_softcap_scoremod

    native = create_softcap_scoremod(softcap)

    @cute.jit
    def score_mod(scores, batch, head, q_idx, kv_idx, seqlen_info, aux_tensors, aux_scalars):
        return native(scores, batch, head, q_idx, kv_idx, seqlen_info, aux_tensors)

    return score_mod


def _fa4_invoke(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale,
    softcap,
    mask_mod,
    aux_tensors,
    aux_scalars,
    block_sparse_tensors=None,
) -> torch.Tensor:
    """Shared invocation of the pinned ``flash_attn_func`` (K1 mask-only + K2b sparse).

    Both FA4 arms call this with the original contiguous unique ``(T, H, D)``
    Q/K/V as ``unsqueeze(0)`` views (batch size 1, no copy/expansion/pages),
    ``causal=False`` (a ``mask_mod`` forces causal/local off per
    ``interface.py::_resolve_causal_local_window`` — the mod encodes logical
    causality/window), ``pack_gqa=None`` (native GQA), native ``softmax_scale``/
    ``softcap`` (softcap as a tanh score_mod pre-mask, same order as the L1
    oracle).  ``block_sparse_tensors`` is forwarded only when given: the K1
    mask-only arm passes ``None`` (masked tiles still execute); the K2b sparse
    arm passes the K2a :class:`BlockSparseTensorsTorchView`, and on SM90 the
    kernel then runs full-list blocks with ``mask_mod=None`` and mask-list
    blocks with the element ``mask_mod``
    (``block_sparse_utils.py::consume_block_sparse_loads`` at the Dao-AILab pin),
    skipping fully masked tiles entirely.
    """
    _require_sm90_cuda(q)
    flash_attn_func = _load_fa4_flash_attn_func()
    kwargs = dict(
        softmax_scale=scale,
        softcap=None,
        causal=False,
        pack_gqa=None,
        mask_mod=mask_mod,
        aux_tensors=list(aux_tensors),
        aux_scalars=tuple(cutlass.Int32(value) for value in aux_scalars),
    )
    if softcap is not None:
        kwargs["score_mod"] = _softcap_with_aux_scalars(softcap)
    if block_sparse_tensors is not None:
        kwargs["block_sparse_tensors"] = block_sparse_tensors
    # (1, T, H, D) views of the original contiguous unique Q/K/V — no copy.
    result = flash_attn_func(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), **kwargs)
    out = result[0] if isinstance(result, (tuple, list)) else result
    return out.squeeze(0)


def _validate_fa4_inputs(q, k, v, scale, softcap, window):
    T, _, D = _validation.validate_qkv(q, k, v)
    scale, softcap = _validation.validate_scale_softcap(scale, softcap, D)
    window_scalar(window)
    if q.dtype not in _FA4_DTYPES:
        raise ValueError(
            f"FA4 CuTe supports bf16/fp16 Q/K/V (fp8 only on SM100); got {q.dtype}. "
            "Use the L1 Torch oracle (flash_core_eval.attention.shared_prefix_attn) for other dtypes."
        )
    if D * q.element_size() % 16:
        raise ValueError(f"FA4 requires a 16-byte aligned head_dim, got D={D}")
    return T, D, scale, softcap


def shared_prefix_attn_fa4(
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
    """Mask-only FA4 shared-prefix attention (C5) over original contiguous Q/K/V.

    ``q`` is ``(T, Hq, D)``, ``k``/``v`` are ``(T, Hkv, D)`` (GQA via native
    ``pack_gqa``); the pinned ``flash_attn_func`` is invoked with batch size 1
    on an ``unsqueeze(0)`` view of these original unique tensors — no dense
    mask, no K/V expansion, no pages, no sparse scheduling (comparator only).
    Visibility is exactly the C5 predicate, computed per element by the DSL
    ``branch_mask_mod`` from the batch metadata (aux tensors) + ``window``
    (aux scalar).  Returns ``(T, Hq, D)`` in query order.

    Direct calls derive fresh metadata. For reuse, bind the layout once with
    ``bind_shared_prefix_attn(..., sparse=False)``.
    """
    T, _, scale, softcap = _validate_fa4_inputs(q, k, v, scale, softcap, window)
    seg, pos = validate_layout(segments, positions, T, window)
    if T == 0:
        return q.clone()
    md = _metadata_from_layout(seg, pos, q.device)
    w = window_scalar(window)

    # Mask-only arm (K1 hypothesis, preserved separately): block_sparse_tensors
    # is NOT passed, so masked tiles still execute.  The K2b sparse arm
    # (sparse_attn.shared_prefix_attn_fa4_sparse) shares this exact invocation
    # path via _fa4_invoke and adds block_sparse_tensors.  causal=False and no
    # window_size: mask_mod forces causal/local off
    # (interface._resolve_causal_local_window); the mod encodes both.
    # pack_gqa=None → native GQA (qhead_per_kvhead > 1).  softcap is applied by
    # FA4 as tanh score_mod pre-mask, same order as the oracle.
    return _fa4_invoke(
        q,
        k,
        v,
        scale=scale,
        softcap=softcap,
        mask_mod=branch_mask_mod,
        aux_tensors=md.aux_tensors(),
        aux_scalars=(w,),
        block_sparse_tensors=None,
    )
