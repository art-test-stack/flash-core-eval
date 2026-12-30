"""Pure Torch checks shared by the portable oracle and standalone FA4 kernels."""

import math

import torch

_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _as_int_tensor(x, name: str) -> torch.Tensor:
    t = torch.as_tensor(x)
    if t.dtype not in _INT_DTYPES:
        raise ValueError(f"{name} must be an integer tensor, got dtype {t.dtype}")
    return t.to(torch.long)


def layout_tensors(segments, positions, T):
    seg = _as_int_tensor(segments, "segments")
    pos = _as_int_tensor(positions, "positions")
    if seg.dim() != 2 or seg.shape[1] not in (3, 4):
        raise ValueError(f"segments must have shape (S, 3 or 4) [start, end, prefix_len, optional root segment], got {tuple(seg.shape)}")
    if pos.dim() != 1 or pos.shape[0] != T:
        raise ValueError(f"positions must have shape ({T},), got {tuple(pos.shape)}")
    return seg, pos


def validate_window(window):
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window < 1):
        raise ValueError(f"window must be None or a positive int, got {window!r}")


def validate_segments(seg, T):
    if not len(seg):
        raise ValueError("nonempty token buffer requires segments")
    starts, ends, pls = seg[:, 0], seg[:, 1], seg[:, 2]
    if bool((starts < 0).any()) or bool((ends > T).any()) or bool((starts > ends).any()):
        raise ValueError("segment [start, end) out of bounds or start > end")
    if bool((pls < 0).any()):
        raise ValueError("prefix_len must be >= 0")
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
        return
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


def validate_qkv(q, k, v) -> tuple[int, int, int]:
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


def validate_scale_softcap(scale, softcap, D):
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
    return scale, softcap
