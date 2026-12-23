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

import math
from dataclasses import dataclass
from typing import Optional

import torch

# ---------------------------------------------------------------------------
# Pins (TODO.md §14 K0-FA4 evidence record).
# ---------------------------------------------------------------------------

KERNELS_COMMUNITY_PIN = "4003e9fbc75c7c769d32ba85c3d3c3c677159ea3"
DAO_FLASH_ATTENTION_PIN = "9d61d35ba876834539af7df369fbabef1ad1e5d7"
FA4_VERSION = "4.0.0.beta30"
FA4_HUB_REV = "6f0a3157b30853ce92fca25800538a57d82383cc"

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
_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)

__all__ = [
    "KERNELS_COMMUNITY_PIN",
    "DAO_FLASH_ATTENTION_PIN",
    "FA4_VERSION",
    "FA4_HUB_REV",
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


def fa4_available() -> bool:
    """True iff the pinned FA4 CuTe DSL (cutlass/cute) is importable here."""
    if not _HAVE_FA4_DSL:
        return False
    try:  # pragma: no cover - requires FA4 install
        from flash_attn.cute.interface import flash_attn_func  # noqa: F401

        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Layout validation (mirrors flash_core_eval.attention._validate_layout, C3 rules).
# ---------------------------------------------------------------------------


def _as_int_tensor(x, name: str) -> torch.Tensor:
    t = torch.as_tensor(x)
    if t.dtype not in _INT_DTYPES:
        raise ValueError(f"{name} must be an integer tensor, got dtype {t.dtype}")
    return t.to(torch.long)


def validate_layout(segments, positions, T: int, window=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate the C3 segment table / positions exactly like the L1 oracle.

    Segments partition the flat token buffer. The optional fourth column
    names the root segment of each branch (-1 for independent segments).
    The three-column layout retains the legacy root at position zero.
    """
    seg = _as_int_tensor(segments, "segments")
    pos = _as_int_tensor(positions, "positions")
    if seg.dim() != 2 or seg.shape[1] not in (3, 4):
        raise ValueError(f"segments must have shape (S, 3 or 4) [start, end, prefix_len, optional root segment], got {tuple(seg.shape)}")
    if pos.dim() != 1 or pos.shape[0] != T:
        raise ValueError(f"positions must have shape ({T},), got {tuple(pos.shape)}")
    if bool(((pos < 0) | (pos >= NO_WINDOW)).any()):
        raise ValueError(f"positions must be in [0, {NO_WINDOW})")
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window < 1):
        raise ValueError(f"window must be None or a positive int, got {window!r}")

    if T == 0 and not len(seg):
        return seg, pos
    if not len(seg):
        raise ValueError("nonempty token buffer requires segments")
    starts, ends, pls = seg[:, 0], seg[:, 1], seg[:, 2]
    if bool((starts < 0).any()) or bool((ends > T).any()) or bool((starts > ends).any()):
        raise ValueError("segment [start, end) out of bounds or start > end")
    if bool((pls < 0).any()):
        raise ValueError("prefix_len must be >= 0")
    if seg.shape[0] > 0:
        if int(starts[0]) != 0 or int(ends[-1]) != T or not bool(torch.equal(starts[1:], ends[:-1])):
            raise ValueError("segments must be an ordered partition of [0, T) with no gaps/overlaps")
        if seg.shape[1] == 4:
            roots = seg[:, 3]
            has_root = roots >= 0
            indices = torch.arange(len(seg), device=seg.device)
            if (bool((roots < -1).any()) or bool((roots >= indices).any()) or
                    not torch.equal(has_root, pls > 0)):
                raise ValueError("a sharing branch must name an earlier root segment")
            linked = roots[has_root]
            if bool((roots[linked] != -1).any()) or not torch.equal(ends[linked] - starts[linked], pls[has_root]):
                raise ValueError("shared root must be independent and match the branch prefix length")
            return seg, pos
        pl_pos = pls[pls > 0]
        if pl_pos.numel() > 0:
            pl = int(pl_pos[0])
            if not bool(torch.equal(pl_pos, torch.full_like(pl_pos, pl))):
                raise ValueError("all sharing segments must use the same prefix_len")
            if not (int(starts[0]) == 0 and int(ends[0]) == pl and int(pls[0]) == 0):
                raise ValueError(
                    "the shared prefix [0, prefix_len) must be the root segment "
                    "[0, prefix_len, 0) listed first"
                )
            if bool((starts[pls == pl] < pl).any()):
                raise ValueError("sharing branch segments must start at or after the shared prefix")
    return seg, pos


def window_scalar(window) -> int:
    """Encode the C5 ``window`` as the int32 ``aux_scalars[SCALAR_WINDOW]``.

    ``None`` becomes :data:`NO_WINDOW` so the mod's window clause is always
    true, exactly matching the oracle's ``window=None``.
    """
    if window is None:
        return NO_WINDOW
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError(f"window must be None or a positive int, got {window!r}")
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
    pos = _as_int_tensor(positions, "positions")
    if pos.dim() != 1:
        raise ValueError(f"positions must have shape (T,), got {tuple(pos.shape)}")
    T = int(pos.shape[0])
    seg, pos = validate_layout(segments, pos, T, window=None)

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
            "pinned FA4 JIT on GPU (kernels-community @ "
            f"{KERNELS_COMMUNITY_PIN}, Dao-AILab/flash-attention @ {DAO_FLASH_ATTENTION_PIN}, "
            f"version {FA4_VERSION}, Hub rev {FA4_HUB_REV}). This environment has no "
            "cutlass/cute DSL, so the callback cannot compile here — by design it is not a "
            "fake Python mask. Use expand_visibility()/build_metadata() for CPU predicate "
            "parity."
        )


# ---------------------------------------------------------------------------
# Entry point: mask-only FA4 shared-prefix attention over original Q/K/V.
# ---------------------------------------------------------------------------


def _load_fa4_flash_attn_func():  # pragma: no cover - requires FA4 install
    try:
        from flash_attn.cute.interface import flash_attn_func

        return flash_attn_func
    except Exception as e:
        raise RuntimeError(
            "K1 FA4 backend unavailable: the pinned callable "
            "flash_attn.cute.interface.flash_attn_func (kernels-community @ "
            f"{KERNELS_COMMUNITY_PIN}; flash-attn4 vendored byte-identical from "
            f"Dao-AILab/flash-attention @ {DAO_FLASH_ATTENTION_PIN}; version {FA4_VERSION}; "
            f"Hub rev {FA4_HUB_REV}) is not importable in this environment. "
            "CPU-only runs can still use build_metadata()/expand_visibility() for predicate "
            f"parity. Original import error: {e!r}"
        ) from e


def _validate_qkv(q, k, v) -> tuple[int, int, int]:
    for name, t in (("q", q), ("k", k), ("v", v)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
        if t.dim() != 3:
            raise ValueError(
                f"{name} must be 3D (T, H, D) on the single contiguous T axis "
                f"(no batch dim), got shape {tuple(t.shape)}"
            )
        if not t.is_floating_point():
            raise TypeError(f"{name} must have a floating dtype, got {t.dtype}")
    T, Hq, D = q.shape
    if k.shape[0] != T or v.shape[0] != T:
        raise ValueError(f"q/k/v must share the same T, got {q.shape[0]}, {k.shape[0]}, {v.shape[0]}")
    if k.shape[2] != D or v.shape[2] != D:
        raise ValueError(f"head dim mismatch: q D={D}, k D={k.shape[2]}, v D={v.shape[2]}")
    Hkv = k.shape[1]
    if v.shape[1] != Hkv:
        raise ValueError(f"k and v must have the same head count, got {Hkv} and {v.shape[1]}")
    if Hkv < 1 or Hq % Hkv != 0:
        raise ValueError(f"GQA head mapping requires Hq % Hkv == 0, got Hq={Hq}, Hkv={Hkv}")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError(f"q/k/v dtypes must match, got {q.dtype}, {k.dtype}, {v.dtype}")
    if q.device != k.device or q.device != v.device:
        raise ValueError(f"q/k/v must be on the same device, got {q.device}, {k.device}, {v.device}")
    return T, Hq, D


def _validate_layer_config(scale, softcap, window, D: int) -> tuple[Optional[float], Optional[float]]:
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    elif isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"scale must be a positive finite number, got {scale!r}")
    else:
        scale = float(scale)
    if softcap is not None:
        if (
            isinstance(softcap, bool)
            or not isinstance(softcap, (int, float))
            or not math.isfinite(softcap)
            or softcap <= 0
        ):
            raise ValueError(f"softcap must be a positive finite number, got {softcap!r}")
        softcap = float(softcap)
    window_scalar(window)  # validates window (rejects 0 / negative / bool / float)
    return scale, softcap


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
    T, Hq, D = _validate_qkv(q, k, v)
    scale, softcap = _validate_layer_config(scale, softcap, window, D)
    if q.dtype not in _FA4_DTYPES:
        raise ValueError(
            f"FA4 CuTe supports bf16/fp16 Q/K/V (fp8 only on SM100); got {q.dtype}. "
            "Use the L1 Torch oracle (flash_core_eval.attention.shared_prefix_attn) for other dtypes."
        )
    if D % 8 != 0 or D > 256:
        raise ValueError(f"FA4 requires head_dim a multiple of 8 and <= 256, got D={D}")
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
    md = build_metadata(seg, pos, device=q.device)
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
