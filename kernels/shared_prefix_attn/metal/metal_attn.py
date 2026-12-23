"""Dev host binding for the native Metal shared-prefix attention kernel (K4a).

Public entry point :func:`shared_prefix_attn` implements contract C5 with the
same signature/semantics as the L1 Torch oracle
(``src/flash_core_eval.attention.shared_prefix_attn``) but dispatches the genuine
Metal shader ``shared_prefix_attn.metal`` on the MPS device: branch-aware
visibility over the original contiguous unique Q/K/V, online softmax, native
scale / softcap / sliding window / GQA.

Shader loading (development loop only):

* ``allow_jit=True`` or env ``CORE_EVAL_METAL_DEV_JIT=1`` -> the .metal source is
  compiled at runtime with ``torch.mps.compile_shader`` (dev/qualification only;
  never used by the shipped artifact).
* env ``CORE_EVAL_METAL_METALLIB=/path/to/lib.metallib`` ->
  ``torch.mps.load_metallib`` on a locally compiled ``.metallib`` (dev only).
* otherwise a clear :class:`RuntimeError` is raised: the committed/production
  artifact path is the kernel-builder AOT metallib (task K5, coordinator-owned),
  which registers the same ``sp_attn_{f32,f16,bf16}`` entry points via the
  torch-extension host source ``metal_attn.mm`` in this directory.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch

__all__ = ["shared_prefix_attn", "metal_available"]

_SHADER_PATH = Path(__file__).with_name("shared_prefix_attn.metal")

_SUPPORTED_DTYPES = {
    torch.float32: "sp_attn_f32",
    torch.float16: "sp_attn_f16",
    torch.bfloat16: "sp_attn_bf16",
}
_MAX_HEAD_DIM = 256  # matches MAX_HEAD_DIM in the shader

_lib = None  # cached torch.mps shader library (dev loop only)
_lib_key: tuple | None = None


def metal_available() -> bool:
    """True when MPS and the shader toolchain are usable on this host."""
    try:
        return bool(torch.backends.mps.is_available()) and hasattr(torch.mps, "compile_shader")
    except Exception:
        return False


def _reset_library() -> None:
    """Drop the cached dev shader library (tests / env changes)."""
    global _lib, _lib_key
    _lib = None
    _lib_key = None


def _validate_layout(segments, positions, T: int, window) -> tuple[torch.Tensor, torch.Tensor]:
    seg = torch.as_tensor(segments)
    pos = torch.as_tensor(positions)
    if seg.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError(f"segments must be an integer tensor, got dtype {seg.dtype}")
    if pos.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError(f"positions must be an integer tensor, got dtype {pos.dtype}")
    seg = seg.to(torch.long)
    pos = pos.to(torch.long)
    if seg.dim() != 2 or seg.shape[1] != 3:
        raise ValueError(f"segments must have shape (S, 3) [start, end, prefix_len), got {tuple(seg.shape)}")
    if pos.dim() != 1 or pos.shape[0] != T:
        raise ValueError(f"positions must have shape ({T},), got {tuple(pos.shape)}")
    if bool((pos < 0).any()):
        raise ValueError("positions must be non-negative logical positions")
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window < 1):
        raise ValueError(f"window must be None or a positive int, got {window!r}")
    if T == 0:
        return seg, pos
    starts, ends, pls = seg[:, 0], seg[:, 1], seg[:, 2]
    if bool((starts < 0).any()) or bool((ends > T).any()) or bool((starts > ends).any()):
        raise ValueError("segment [start, end) out of bounds or start > end")
    if bool((pls < 0).any()):
        raise ValueError("prefix_len must be >= 0")
    if seg.shape[0] > 0:
        if int(starts[0]) != 0 or int(ends[-1]) != T or not bool(torch.equal(starts[1:], ends[:-1])):
            raise ValueError("segments must be an ordered partition of [0, T) with no gaps/overlaps")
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


def _get_library(allow_jit: bool):
    """Load (and cache) the shader library through the dev toolchain."""
    global _lib, _lib_key
    jit = allow_jit or os.environ.get("CORE_EVAL_METAL_DEV_JIT", "") == "1"
    metallib = os.environ.get("CORE_EVAL_METAL_METALLIB", "")
    key = ("jit", _SHADER_PATH, _SHADER_PATH.stat().st_mtime_ns) if jit else (
        ("metallib", metallib) if metallib else None
    )
    if key is not None and _lib is not None and _lib_key == key:
        return _lib
    if key is None:
        raise RuntimeError(
            "no Metal shader library configured: the production artifact is the "
            "kernel-builder AOT .metallib (task K5, not built by this source PR). "
            "For the local dev/qualification loop pass allow_jit=True (or set "
            "CORE_EVAL_METAL_DEV_JIT=1) to compile shared_prefix_attn.metal with "
            "torch.mps.compile_shader, or set CORE_EVAL_METAL_METALLIB to a locally "
            "compiled .metallib to use torch.mps.load_metallib."
        )
    if jit:
        source = _SHADER_PATH.read_text()
        _lib = torch.mps.compile_shader(source)
    else:
        _lib = torch.mps.load_metallib(metallib)
    _lib_key = key
    return _lib


def shared_prefix_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    segments,
    positions,
    scale=None,
    softcap=None,
    window=None,
    allow_jit: bool = False,
) -> torch.Tensor:
    """Native Metal shared-prefix attention (contract C5); see module docstring.

    Same logical op as ``flash_core_eval.attention.shared_prefix_attn``: q ``(T,Hq,D)``,
    k/v ``(T,Hkv,D)`` on the single contiguous T axis, visibility = shared prefix
    segment + own segment with logical causal/window on ``positions``; output
    ``(T,Hq,D)`` in query order.  Tensors must be on an MPS device.  Unsupported
    configurations (dtype, device, head dim > 256, malformed segments) are
    rejected with clear errors.
    """
    return _execute(q, k, v, segments, positions, scale, softcap, window, allow_jit)


def _bind_layout(segments, positions, width, device, allow_jit):
    """Own a validated metadata snapshot for one evaluator batch."""
    seg, pos = _validate_layout(torch.as_tensor(segments).cpu(),
                                torch.as_tensor(positions).cpu(), width, None)
    seg, pos = seg.clone(), pos.clone()
    seg_dev = seg.to(device=device, dtype=torch.int32).contiguous()
    pos_dev = pos.to(device=device, dtype=torch.int32).contiguous()

    def op(q, k, v, *, scale, softcap, window):
        return _execute(q, k, v, seg_dev, pos_dev, scale, softcap, window,
                        allow_jit, bound_width=width)

    return seg, pos, op


def _execute(q, k, v, segments, positions, scale, softcap, window,
             allow_jit, *, bound_width=None):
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
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window < 1):
        raise ValueError(f"window must be None or a positive int, got {window!r}")

    if q.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"unsupported dtype {q.dtype} for the Metal kernel; supported: "
            + ", ".join(str(d) for d in _SUPPORTED_DTYPES)
        )
    if D < 1 or D > _MAX_HEAD_DIM:
        raise ValueError(f"head dim D={D} outside Metal kernel support [1, {_MAX_HEAD_DIM}]")
    dev = q.device
    if k.device != dev or v.device != dev:
        raise ValueError(f"q/k/v must be on the same device, got {dev}, {k.device}, {v.device}")
    if dev.type != "mps":
        raise ValueError(
            f"the native Metal kernel requires MPS tensors, got device {dev}; "
            "move q/k/v/segments/positions to 'mps' first"
        )
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("q/k/v must be contiguous (T, H, D) row-major")

    if bound_width is None:
        seg, pos = _validate_layout(segments, positions, T, window)
        seg_mps = seg.to(device=dev, dtype=torch.int32).contiguous()
        pos_mps = pos.to(device=dev, dtype=torch.int32).contiguous()
    else:
        if T != bound_width or dev != segments.device:
            raise ValueError("Q/K/V width or device differs from bound Metal metadata")
        seg_mps, pos_mps = segments, positions
    S = int(seg_mps.shape[0])

    if T == 0:
        return q.clone()

    lib = _get_library(allow_jit)
    kernel_name = _SUPPORTED_DTYPES[q.dtype]
    kernel = getattr(lib, kernel_name)
    out = torch.empty_like(q)
    threads = T * Hq
    group = 256 if threads >= 256 else 32
    kernel(
        q,
        k,
        v,
        out,
        seg_mps,
        pos_mps,
        T,
        Hq,
        Hkv,
        D,
        S,
        scale,
        softcap if softcap is not None else 0.0,
        window if window is not None else -1,
        threads=(threads, 1, 1),
        group_size=(group, 1, 1),
    )
    return out
