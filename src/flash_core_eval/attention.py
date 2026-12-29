"""Torch reference oracle for the shared-prefix attention op (contract C5).

``shared_prefix_attn(q, k, v, *, segments, positions, scale, softcap, window)``
operates on a single contiguous token axis ``T`` (no batch dim, no page/gather
API): ``q`` is ``(T, Hq, D)``, ``k``/``v`` are ``(T, Hkv, D)`` with GQA head
mapping ``kv_head = h // (Hq // Hkv)``.  A query token sees exactly the keys on
its own root-to-branch path — the shared prefix segment ``[0, prefix_len)``
plus its own segment — subject to logical causality (``pos_k <= pos_q``) and an
optional logical sliding window (``pos_q - pos_k < window``).  Sibling branches
and other questions are masked.  ``scale`` is the natively supplied scale
(default ``1/sqrt(D)``), ``softcap`` is applied to the scores *before* softmax,
and the output is ``(T, Hq, D)`` in query order.

This is the portable correctness oracle only: it materializes a dense ``(T, T)``
mask, which is allowed here and in tests but never enters the dedicated kernel
contract.  Unsupported window/position/attention features are rejected with
clear errors.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch

from .layout import _default_positions as _ordinary_positions, _default_segments as _ordinary_segments

_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)


def _as_int_tensor(x, name: str) -> torch.Tensor:
    t = torch.as_tensor(x)
    if t.dtype not in _INT_DTYPES:
        raise ValueError(f"{name} must be an integer tensor, got dtype {t.dtype}")
    return t.to(torch.long)


def _validate_layout(segments, positions, T: int, window) -> tuple[torch.Tensor, torch.Tensor]:
    seg = _as_int_tensor(segments, "segments")
    pos = _as_int_tensor(positions, "positions")
    if seg.dim() != 2 or seg.shape[1] not in (3, 4):
        raise ValueError(f"segments must have shape (S, 3 or 4) [start, end, prefix_len, optional root segment], got {tuple(seg.shape)}")
    if pos.dim() != 1 or pos.shape[0] != T:
        raise ValueError(f"positions must have shape ({T},), got {tuple(pos.shape)}")
    if bool((pos < 0).any()):
        raise ValueError("positions must be non-negative logical positions")
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window < 1):
        raise ValueError(f"window must be None or a positive int, got {window!r}")

    if T == 0:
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


def build_visibility(segments, positions, *, window=None) -> torch.Tensor:
    """Dense ``(T, T)`` boolean visibility mask (oracle/test helper only).

    ``vis[q, k]`` is True iff key ``k`` lies on query ``q``'s root-to-branch
    path (same segment, or inside the shared prefix of ``q``'s segment) and the
    logical causal/window condition on ``positions`` holds.
    """
    pos = _as_int_tensor(positions, "positions")
    if pos.dim() != 1:
        raise ValueError(f"positions must have shape (T,), got {tuple(pos.shape)}")
    T = int(pos.shape[0])
    seg, pos = _validate_layout(segments, pos, T, window)
    seg_of = torch.zeros(T, dtype=torch.long)
    for s in range(seg.shape[0]):
        a, b = int(seg[s, 0]), int(seg[s, 1])
        if b > a:
            seg_of[a:b] = s
    prefix_lengths = seg[:, 2][seg_of]
    prefix_starts = (seg[:, 0][seg[:, 3][seg_of].clamp_min(0)]
                     if seg.shape[1] == 4 else torch.zeros_like(prefix_lengths))
    keys = torch.arange(T)[None, :]
    in_prefix = (keys >= prefix_starts[:, None]) & (keys < (prefix_starts + prefix_lengths)[:, None])
    same_path = (seg_of[None, :] == seg_of[:, None]) | in_prefix
    causal = pos.unsqueeze(0) <= pos.unsqueeze(1)  # pos_k <= pos_q
    if window is not None:
        causal = causal & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < window)
    return same_path & causal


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
) -> torch.Tensor:
    """Shared-prefix causal attention oracle; see module docstring (C5)."""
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

    if T == 0:
        return q.clone()

    vis = build_visibility(segments, positions, window=window).to(q.device)
    if q.device.type == "cpu" and q.dtype == torch.bfloat16 and softcap is None:
        # Match native CPU BF16 SDPA arithmetic, including its fused accumulation.
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0), attn_mask=vis, scale=scale,
            enable_gqa=Hq != Hkv,
        )
        return out.squeeze(0).transpose(0, 1)

    g = Hq // Hkv
    out = torch.empty_like(q)
    for h in range(Hq):
        kv = h // g  # GQA head mapping
        scores = torch.matmul(q[:, h, :], k[:, kv, :].transpose(0, 1)) * scale  # (T, T)
        if softcap is not None:
            scores = softcap * torch.tanh(scores / softcap)  # softcap before softmax
        scores = scores.masked_fill(~vis, float("-inf"))
        probs = torch.softmax(scores.to(torch.float32), dim=-1)
        out[:, h, :] = (probs @ v[:, kv, :].to(torch.float32)).to(q.dtype)
    return out


class UnsupportedBackendError(RuntimeError):
    """A requested attention backend cannot be loaded or is unsupported on
    this hardware/config.  The original load/exec error is chained as
    ``__cause__`` (strict mode surfaces it); no silent fallback happens."""


FA4_VARLEN_BACKENDS = ("fa4-varlen-mask", "fa4-varlen-sparse")
HOPPER_BACKENDS = ("fa3-varlen", "fa4-varlen", "direct-fa3")
ATTENTION_BACKENDS = ("torch", "native", "metal", "fa4-mask", "fa4-sparse", *FA4_VARLEN_BACKENDS, *HOPPER_BACKENDS)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_METAL_DEV_BINDING = _REPO_ROOT / "kernels" / "shared_prefix_attn" / "metal" / "metal_attn.py"

_METAL_DTYPES = (torch.float32, torch.float16, torch.bfloat16)

_DEV_BINDING_CACHE: dict = {}  # (path, mtime) -> imported K4a dev binding module


def _local_kernel(path):
    try:
        from kernels import get_local_kernel
        return get_local_kernel(Path(path))
    except Exception as exc:
        raise UnsupportedBackendError(f"cannot load CORE_EVAL_LOCAL_KERNELS={path!r}: {exc}") from exc


class _StatelessBackend:
    """torch oracle / native: no per-batch state, no device metadata."""

    def __init__(self, name: str, impl: str):
        self.name = name
        self.impl = impl

    def op_for_batch(self, **_kw):
        # resolved at call time so tests can monkeypatch the module-level oracle
        return shared_prefix_attn if self.name == "torch" else None


class MetalAttentionBackend:
    """Native Metal shared-prefix attention backend (K4a op, contract C5).

    Loading order:

    1. env ``CORE_EVAL_LOCAL_KERNELS=<path>`` -> official ``kernels`` loader
       ``get_local_kernel`` on a locally BUILT kernel-builder artifact (K5;
       the AOT ``.metallib`` torch extension).  Used for tests before
       publication, per the K5 contract.
    2. otherwise the in-repo K4a dev binding
       ``kernels/shared_prefix_attn/metal/metal_attn.py`` (importlib), which
       needs ``CORE_EVAL_METAL_DEV_JIT=1``/``allow_jit=True``
       (``torch.mps.compile_shader``) or ``CORE_EVAL_METAL_METALLIB=<path>``
       (``torch.mps.load_metallib``).  This is the dev/qualification loop only;
       without configuration the binding's own load error is surfaced chained
       in :class:`UnsupportedBackendError`.

    The op factory :meth:`op_for_batch` is called ONCE per batch: it validates
    the compact C5 metadata on the host once and transfers ``segments``/
    ``positions`` to the MPS device exactly once per batch; the returned C5 op
    reuses those device tensors for every layer of the batch (no repeated
    per-layer transfer/allocation/probe in the integration layer).
    """

    name = "metal"

    def __init__(self, *, device=None, allow_jit=None, dtype=None):
        dev = torch.device(device) if device is not None else torch.device("mps")
        mps_ok = bool(torch.backends.mps.is_available())
        if dev.type != "mps" or not mps_ok:
            raise UnsupportedBackendError(
                f"attention_backend='metal' requires an MPS device, "
                f"got device={dev}, mps_available={mps_ok}; use 'torch' (portable "
                "oracle) or 'native' on this hardware — no fallback is performed silently"
            )
        self.device = dev
        self.dtype = dtype
        if dtype is not None and dtype not in _METAL_DTYPES:
            raise UnsupportedBackendError(
                f"attention_backend='metal' supports compute dtypes "
                f"{[str(d) for d in _METAL_DTYPES]}, got model compute dtype {dtype}"
            )
        self.allow_jit = bool(allow_jit) if allow_jit is not None else os.environ.get(
            "CORE_EVAL_METAL_DEV_JIT", ""
        ) == "1"
        self.module, self.impl = self._load_module()
        self._warmup()  # one-time load/compile/exec probe; surfaces original errors

    # ------------------------------------------------------------------ #
    # loading                                                            #
    # ------------------------------------------------------------------ #

    def _load_module(self):
        local = os.environ.get("CORE_EVAL_LOCAL_KERNELS", "")
        if local:
            return _local_kernel(local), "kernels-local-artifact"
        if not _METAL_DEV_BINDING.is_file():
            raise UnsupportedBackendError(
                f"the K4a dev binding {_METAL_DEV_BINDING} is not present in this checkout; "
                "set CORE_EVAL_LOCAL_KERNELS to a locally built kernel-builder artifact"
            )
        import importlib.util

        # cache the dev-binding module per (path, mtime) so the compiled shader
        # library is loaded once per process, not once per backend instance
        key = (str(_METAL_DEV_BINDING), _METAL_DEV_BINDING.stat().st_mtime_ns)
        if key not in _DEV_BINDING_CACHE:
            spec = importlib.util.spec_from_file_location(
                "core_eval_metal_dev_binding", _METAL_DEV_BINDING
            )
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _DEV_BINDING_CACHE[key] = mod
        impl = "dev-binding(metallib)" if os.environ.get("CORE_EVAL_METALLIB", "") else "dev-binding(jit)"
        return _DEV_BINDING_CACHE[key], impl

    def _warmup(self):
        """One tiny dispatch at load: separates load/compile errors from
        per-batch exec errors and proves the kernel actually executes."""
        dt = self.dtype if self.dtype in _METAL_DTYPES else torch.float32
        q = torch.zeros(2, 1, 8, dtype=dt, device=self.device)
        k = torch.zeros(2, 1, 8, dtype=dt, device=self.device)
        v = torch.zeros(2, 1, 8, dtype=dt, device=self.device)
        seg = torch.tensor([[0, 2, 0]], dtype=torch.int32)
        pos = torch.tensor([0, 1], dtype=torch.int32)
        try:
            kwargs = {} if self.impl == "kernels-local-artifact" else {"allow_jit": self.allow_jit}
            if self.impl == "kernels-local-artifact":
                seg, pos = seg.to(self.device), pos.to(self.device)
            self.module.shared_prefix_attn(
                q, k, v, segments=seg, positions=pos, **kwargs
            )
        except Exception as e:
            raise UnsupportedBackendError(
                f"metal backend load/exec probe failed (impl={self.impl}, "
                f"allow_jit={self.allow_jit}): {type(e).__name__}: {e}"
            ) from e

    # ------------------------------------------------------------------ #
    # per-batch op factory                                               #
    # ------------------------------------------------------------------ #

    def op_for_batch(self, *, segments, positions, n_rows: int, row_width: int, device=None):
        """Build the C5 op for ONE batch: validate + transfer the compact
        metadata to the MPS device exactly once; the returned op reuses it
        for every layer of this batch.

        ``n_rows``/``row_width`` describe the NATIVE batch shape (B, W) the
        adapter flattens to the single C5 axis of length ``n_rows * row_width``
        (packed: n_rows=1, row_width=physical width).  ``segments``/``positions``
        are the batch metadata (flat positions of length n_rows*row_width);
        ``None`` means the ordinary per-row default.
        """
        dev = torch.device(device) if device is not None else self.device
        T = n_rows * row_width  # the single contiguous C5 axis the op will see
        if segments is None:
            segments = _ordinary_segments(n_rows, row_width)
        if positions is None:
            positions = _ordinary_positions(n_rows, row_width)
        if torch.as_tensor(segments).shape[-1] == 4:
            raise UnsupportedBackendError("Metal attention supports the legacy single-root layout")
        if self.impl == "kernels-local-artifact":
            seg_cpu, pos_cpu = _validate_layout(segments, positions, T, None)
            seg_dev = seg_cpu.to(device=dev, dtype=torch.int32).contiguous()
            pos_dev = pos_cpu.to(device=dev, dtype=torch.int32).contiguous()

            def dispatch(q, k, v, *, scale, softcap, window):
                return self.module.shared_prefix_attn(
                    q, k, v, segments=seg_dev, positions=pos_dev, scale=scale,
                    softcap=softcap, window=window)
        else:
            seg_cpu, pos_cpu, dispatch = self.module._bind_layout(
                segments, positions, T, dev, self.allow_jit)

        def op(q, k, v, *, segments, positions, scale, softcap=None, window=None):
            # cheap host-side consistency check (the adapter hands the same
            # batch metadata to every layer; device-side compare would sync)
            if segments is not None:
                s = torch.as_tensor(segments)
                if s.device.type == "cpu" and not torch.equal(s.to(torch.long), seg_cpu):
                    raise ValueError(
                        "metal op: segments differ from the metadata this op was built for"
                    )
            if positions is not None:
                p = torch.as_tensor(positions)
                if p.device.type == "cpu" and not torch.equal(p.reshape(-1).to(torch.long), pos_cpu):
                    raise ValueError(
                        "metal op: positions differ from the metadata this op was built for"
                    )
            return dispatch(q, k, v, scale=scale, softcap=softcap, window=window)

        return op


_FA4_GLUE_DIR = _REPO_ROOT / "kernels" / "shared_prefix_attention" / "torch-ext" / "shared_prefix_attention"
_FA4_DTYPES = (torch.bfloat16, torch.float16)  # matches _FA4_DTYPES in the K1 glue
_FA4_ENTRY_NAMES = {
    **dict.fromkeys(FA4_VARLEN_BACKENDS, "bind_shared_prefix_attn"),
    "fa4-mask": "shared_prefix_attn_fa4",           # K1 mask-only arm (branch_mask.py)
    "fa4-sparse": "shared_prefix_attn_fa4_sparse",  # K2b sparse arm (sparse_attn.py)
}


def _fa4_device_gate(dev: torch.device) -> None:
    """Original device error for the FA4 arms, chained into
    :class:`UnsupportedBackendError` by :class:`FA4AttentionBackend`.

    Mirrors the K1/K2b glue device gate (``branch_mask._require_sm90_cuda``):
    CUDA only, SM90 (Hopper) target per the pinned K0-FA4 evidence; no CUDA
    execution is performed on CPU-only or MPS hosts.
    """
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"FA4 path requires a CUDA device (SM90/Hopper target per K0-FA4); got {dev} "
            f"(torch.cuda.is_available()={torch.cuda.is_available()}). No CUDA execution is "
            "performed on CPU-only or MPS hosts."
        )
    cc = torch.cuda.get_device_capability(dev)
    if cc[0] != 9:
        raise RuntimeError(
            f"FA4 arms target SM90 (Hopper) per the pinned K0-FA4 evidence; got compute "
            f"capability {cc[0]}.{cc[1]} on {dev}. Nothing Blackwell-specific (SM100+) is "
            "used or claimed."
        )


def _import_fa4_glue():
    """Use the packaged implementation, or its source directory in a bare checkout."""
    import importlib.util
    import sys

    name = f"{__package__}.shared_prefix_attention"
    if importlib.util.find_spec(name) is not None:
        from .shared_prefix_attention import branch_mask, sparse_attn
        return branch_mask, sparse_attn
    init = _FA4_GLUE_DIR / "__init__.py"
    if not init.is_file():
        raise ImportError(f"shared-prefix attention package is absent at {init}")
    spec = importlib.util.spec_from_file_location(name, init)
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    try:
        spec.loader.exec_module(package)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return package.branch_mask, package.sparse_attn


def _fa4_resolve_on_artifact(pkg, entry_name: str):
    """Resolve the merged fa4 glue entry point + metadata helpers on a BUILT
    kernel-builder artifact (K5: the noarch fa4 project wraps ``fa4/``).

    Returns ``(entry, entry_path, helpers)``; raises ``AttributeError`` when the
    artifact does not export the expected entry callable.
    """
    sub = "branch_mask" if entry_name == "shared_prefix_attn_fa4" else "sparse_attn"
    entry_paths = [(entry_name,), ("fa4", entry_name), ("fa4", sub, entry_name)]
    build_paths = [("build_metadata",), ("fa4", "build_metadata"), ("fa4", "branch_mask", "build_metadata")]
    sparse_paths = [
        ("get_sparse_metadata",),
        ("fa4", "get_sparse_metadata"),
        ("fa4", "sparse_attn", "get_sparse_metadata"),
    ]

    def resolve(paths):
        for path in paths:
            cur = pkg
            try:
                for attr in path:
                    cur = getattr(cur, attr)
            except AttributeError:
                continue
            if callable(cur):
                return cur, ".".join(path)
        return None, None

    entry, entry_path = resolve(entry_paths)
    if entry is None or not callable(entry):
        raise AttributeError(
            f"the artifact does not export the merged fa4 glue entry {entry_name!r} "
            f"(tried: {['.'.join(p) for p in entry_paths]})"
        )
    build_md, _ = resolve(build_paths)
    get_sparse, _ = resolve(sparse_paths)
    helpers = {}
    if callable(build_md):
        helpers["build_metadata"] = build_md
    if callable(get_sparse):
        helpers["get_sparse_metadata"] = get_sparse
    bind, _ = resolve([("bind_shared_prefix_attn",), ("fa4", "bind_shared_prefix_attn"),
                       ("fa4", "sparse_attn", "bind_shared_prefix_attn")])
    if callable(bind):
        helpers["bind_shared_prefix_attn"] = bind
    return entry, entry_path, helpers


def _fa4_varlen_interface():
    from importlib.metadata import version
    try:
        if version("flash-attn-4") != "4.0.0b45":
            raise UnsupportedBackendError("expected flash-attn-4==4.0.0b45")
        from flash_attn.cute import interface
    except (ImportError, OSError) as exc:
        raise UnsupportedBackendError(f"cannot load FA4 varlen: {exc}") from exc
    return interface


def _check_fa4_head_dim(dim, capability):
    """Check before binding so all ranks can fall back together."""
    if dim is None:
        raise UnsupportedBackendError("unknown FA4 head dimension")
    interface = _fa4_varlen_interface()
    try:
        # Match the 16-byte alignment used by the BF16 varlen forward.
        interface._validate_head_dims(dim, dim, capability, alignment=16 // torch.bfloat16.itemsize)
    except AssertionError as exc:
        raise UnsupportedBackendError(str(exc)) from exc


class FA4AttentionBackend:
    """Native FA4 (CuTe DSL, SM90) shared-prefix attention backends (K1/K2b arms).

    ``name`` is ``"fa4-mask"`` (K1 mask-only arm,
    ``kernels/shared_prefix_attention/torch-ext/shared_prefix_attention/branch_mask.py::shared_prefix_attn_fa4`` —
    the pinned ``flash_attn_func`` still executes masked tiles) or
    ``"fa4-sparse"`` (K2b sparse arm,
    ``kernels/shared_prefix_attention/torch-ext/shared_prefix_attention/sparse_attn.py::shared_prefix_attn_fa4_sparse``
    — additionally passes the K2a block-sparse tile metadata so fully masked
    tiles are skipped).  Both consume the ORIGINAL contiguous unique
    ``(T, H, D)`` Q/K/V plus the compact C3/C5 ``segments``/``positions``
    metadata, exactly like the K4a metal op.

    Loading follows the K5 contract ONLY — no runtime compile, no hand-copied
    ``.so``, no fallback that claims fa4 when unavailable:

    1. env ``CORE_EVAL_LOCAL_KERNELS=<path>`` -> official
       ``kernels.get_local_kernel`` on a locally BUILT noarch artifact wrapping
       the standalone FA4 package; the artifact must export the entry callable
       (resolved by :func:`_fa4_resolve_on_artifact`).
    2. otherwise the packaged FA4 glue (:func:`_import_fa4_glue`), which
       additionally requires the pinned FA4 DSL to be importable
       (``branch_mask.fa4_available()`` — the pinned
       ``flash_attn.cute.interface.flash_attn_func``); without it the original
       import error is chained.

    A non-CUDA device (or non-SM90 GPU, or a missing artifact/DSL) raises
    :class:`UnsupportedBackendError` with the original error chained — strict,
    exactly like the metal arm off-MPS: ``attention_backend="fa4-mask"`` on
    CPU/MPS surfaces the original error and is never silently replaced.

    Unlike the metal arm there is NO load-time exec probe: the pinned FA4 CuTe
    DSL is JIT-compiled on first dispatch (K0-FA4 record — disclosed and timed
    separately per K5), so load-time gates are device/dtype/import only.

    :meth:`op_for_batch` mirrors :class:`MetalAttentionBackend`: the compact C5
    metadata is validated on the host and built/uploaded to the device ONCE per
    batch (mask aux tensors; for the sparse arm the K2a tile metadata once per
    ``(head_dim, window)``); the returned C5 op reuses them for every layer of
    the batch and passes per-layer ``scale``/``softcap``/``window`` through
    natively to the pinned FA4 entry point.
    """

    def __init__(self, name: str, *, device=None, dtype=None):
        if name not in _FA4_ENTRY_NAMES:
            raise ValueError(
                f"unknown FA4 attention backend {name!r}; expected one of {list(_FA4_ENTRY_NAMES)}"
            )
        self.name = name
        self._entry_name = _FA4_ENTRY_NAMES[name]
        dev = torch.device(device) if device is not None else torch.device("cuda")
        try:
            _fa4_device_gate(dev)
        except RuntimeError as e:
            raise UnsupportedBackendError(
                f"attention_backend={name!r} requires a CUDA SM90 (Hopper) device for the "
                f"pinned FA4 op, got device={dev}: {e} Use 'torch' (portable oracle) or "
                "'native' on this hardware — no fallback is performed silently"
            ) from e
        self.device = dev
        if dtype is not None and dtype not in _FA4_DTYPES:
            raise UnsupportedBackendError(
                f"attention_backend={name!r} supports compute dtypes "
                f"{[str(d) for d in _FA4_DTYPES]} (FA4 CuTe bf16/fp16), got model compute "
                f"dtype {dtype}"
            )
        self.dtype = dtype
        self._native_varlen = name in FA4_VARLEN_BACKENDS
        self._sparse = name.endswith("-sparse")
        if self._native_varlen and dtype is not None and dtype != torch.bfloat16:
            raise UnsupportedBackendError("native FA4 varlen requires BF16")
        if self._native_varlen:
            _fa4_varlen_interface()
        self._entry, self.impl, self._helpers = self._load_module()
        if self._native_varlen and not getattr(self._helpers.get("bind_shared_prefix_attn"), "native_varlen", False):
            raise UnsupportedBackendError("selected FA4 package lacks native varlen support")

    # ------------------------------------------------------------------ #
    # loading                                                            #
    # ------------------------------------------------------------------ #

    def _load_module(self):
        local = os.environ.get("CORE_EVAL_LOCAL_KERNELS", "")
        if local:
            pkg = _local_kernel(local)
            try:
                entry, entry_path, helpers = _fa4_resolve_on_artifact(pkg, self._entry_name)
            except AttributeError as e:
                raise UnsupportedBackendError(
                    f"the built artifact {local!r} loaded but does not export the merged fa4 "
                    f"glue entry for attention_backend={self.name!r}: {e}"
                ) from e
            return entry, f"kernels-local-artifact({entry_path})", helpers
        try:
            branch_mask, sparse_attn = _import_fa4_glue()
        except Exception as e:
            raise UnsupportedBackendError(
                f"no CORE_EVAL_LOCAL_KERNELS artifact set and the FA4 glue "
                f"is not importable: {type(e).__name__}: {e}"
            ) from e
        if not branch_mask.fa4_available():
            try:
                branch_mask._load_fa4_flash_attn_func()  # raises with the original import error
            except Exception as e:
                raise UnsupportedBackendError(
                    f"the FA4 glue is importable but the pinned FA4 DSL is not "
                    f"available in this environment (flash_attn.cute.interface."
                    f"flash_attn_func, flash-attn-4=={branch_mask.FA4_VERSION}): {e}"
                ) from e
        if self.name == "fa4-mask":
            module, impl = branch_mask, "in-repo-fa4-glue(branch_mask)"
            helpers = {"build_metadata": branch_mask.build_metadata}
        else:
            module, impl = sparse_attn, "in-repo-fa4-glue(sparse_attn)"
            helpers = {
                "build_metadata": branch_mask.build_metadata,
                "get_sparse_metadata": getattr(sparse_attn, "get_sparse_metadata", None),
            }
        helpers["bind_shared_prefix_attn"] = getattr(sparse_attn, "bind_shared_prefix_attn", None)
        helpers = {k: v for k, v in helpers.items() if callable(v)}
        return getattr(module, self._entry_name), impl, helpers

    # ------------------------------------------------------------------ #
    # per-batch op factory                                               #
    # ------------------------------------------------------------------ #

    def op_for_batch(self, *, segments, positions, n_rows: int, row_width: int, device=None):
        """Build the C5 op for ONE batch (same contract as the metal backend).

        ``n_rows``/``row_width`` describe the NATIVE batch shape (B, W) the
        adapter flattens to the single C5 axis of length ``n_rows * row_width``
        (packed: n_rows=1, row_width=physical width).  ``segments``/``positions``
        are the batch metadata (flat positions of length n_rows*row_width);
        ``None`` means the ordinary per-row default.  The compact metadata is
        validated on the host once and the FA4 device metadata (mask aux
        tensors; for the sparse arm also the K2a tile metadata per
        ``(head_dim, window)``) is built/uploaded exactly once per batch; the
        returned op reuses them for every layer of this batch.
        """
        dev = torch.device(device) if device is not None else self.device
        T = n_rows * row_width  # the single contiguous C5 axis the op will see
        if segments is None:
            segments = _ordinary_segments(n_rows, row_width)
        if positions is None:
            positions = _ordinary_positions(n_rows, row_width)
        seg_cpu, pos_cpu = _validate_layout(segments, positions, T, None)  # host-side, once
        bind = self._helpers.get("bind_shared_prefix_attn")
        if seg_cpu.shape[1] == 4 and getattr(bind, "segment_columns", 3) != 4:
            raise UnsupportedBackendError("selected FA4 artifact does not support independent prefix roots")
        if self._native_varlen:
            if n_rows != 1 or seg_cpu.shape[1] != 4:
                raise UnsupportedBackendError("native FA4 varlen requires one compact row with four-column segments")
            bound = bind(seg_cpu, pos_cpu, device=dev, sparse=self._sparse, native_varlen=True)
        else:
            bound = bind(seg_cpu, pos_cpu, device=dev, sparse=self._sparse) if bind else None
        build_metadata = self._helpers.get("build_metadata")
        mask_md = build_metadata(seg_cpu, pos_cpu, device=dev) if bound is None and build_metadata is not None else None
        sparse_cache: dict = {}  # (head_dim, window) -> device sparse tile metadata, per batch

        def op(q, k, v, *, segments, positions, scale, softcap=None, window=None):
            # cheap host-side consistency check (the adapter hands the same
            # batch metadata to every layer; device-side compare would sync)
            if segments is not None:
                s = torch.as_tensor(segments)
                if s.device.type == "cpu" and not torch.equal(s.to(torch.long), seg_cpu):
                    raise ValueError(
                        "fa4 op: segments differ from the metadata this op was built for"
                    )
            if positions is not None:
                p = torch.as_tensor(positions)
                if p.device.type == "cpu" and not torch.equal(p.reshape(-1).to(torch.long), pos_cpu):
                    raise ValueError(
                        "fa4 op: positions differ from the metadata this op was built for"
                    )
            kwargs = {}
            if mask_md is not None:
                kwargs["mask_metadata" if self.name == "fa4-sparse" else "metadata"] = mask_md
            if bound is None and self.name == "fa4-sparse":
                get_sparse = self._helpers.get("get_sparse_metadata")
                if get_sparse is not None:
                    D = int(q.shape[-1])
                    key = (D, window)
                    if key not in sparse_cache:
                        sparse_cache[key] = get_sparse(
                            seg_cpu, pos_cpu, head_dim=D, window=window
                        ).to(dev)
                    kwargs["sparse_metadata"] = sparse_cache[key]
            # Invoke the callable selected during loading.
            if bound is not None:
                return bound(q, k, v, scale=scale, softcap=softcap, window=window)
            return self._entry(
                q, k, v, segments=seg_cpu, positions=pos_cpu,
                scale=scale, softcap=softcap, window=window, **kwargs,
            )

        return op


def get_attention_backend(name, *, device=None, allow_metal_jit=None, dtype=None):
    """Resolve an ``attention_backend`` name to an op factory (I1 dispatch).

    ``"torch"`` -> L1 oracle op; ``"native"`` -> ``None`` op (model's own
    attention); ``"metal"`` -> :class:`MetalAttentionBackend` (MPS only);
    flattened and native varlen FA4 mask/sparse -> :class:`FA4AttentionBackend` (CUDA/SM90
    only, K5 artifact or in-repo fa4 glue).  Unknown names raise ``ValueError``;
    unsupported hardware/config raises :class:`UnsupportedBackendError` with the
    original error chained.
    """
    if name == "torch":
        return _StatelessBackend("torch", "torch-oracle")
    if name == "native":
        return _StatelessBackend("native", "model-native-attention")
    if name == "metal":
        return MetalAttentionBackend(device=device, allow_jit=allow_metal_jit, dtype=dtype)
    if name in HOPPER_BACKENDS:
        return _HopperAttention(name, device, dtype)
    if name in _FA4_ENTRY_NAMES:
        return FA4AttentionBackend(name, device=device, dtype=dtype)
    raise ValueError(
        f"unknown attention_backend {name!r}; supported: {list(ATTENTION_BACKENDS)}"
    )


def _implicit_segments(batch):
    """Causal Varlen and Direct FA3 reconstruct positions from segment offsets."""
    seg, pos = _validate_layout(batch.segments, batch.positions, batch.physical_width, None)
    if seg.shape[1] != 4:
        raise ValueError("implicit positions require explicit root indices")
    for start, end, prefix, _ in seg.tolist():
        if not torch.equal(pos[start:end], torch.arange(prefix, prefix + end - start)):
            raise ValueError("logical RoPE positions differ from implicit attention positions")
    return seg


class _HopperAttention:
    """Independent causal FlashAttention or the direct branch-aware SM90 extension."""

    def __init__(self, name, device, dtype):
        self.name = name
        device = torch.device(device or "cpu")
        if (device.type != "cuda" or dtype != torch.bfloat16 or not torch.cuda.is_available()
                or torch.cuda.get_device_capability(device) != (9, 0)):
            raise UnsupportedBackendError(f"{name} requires BF16 CUDA SM90")
        if name == "fa3-varlen":
            from kernels import get_local_kernel
            package = get_local_kernel(Path(os.environ["CORE_EVAL_FA3_KERNEL"]))
            if package.__name__ != "_flash_attn3_cuda_47281f5":
                raise UnsupportedBackendError("unrecognized FA3 stable ABI artifact")
            self.forward = package.flash_attn_varlen_func
        elif name == "fa4-varlen":
            self.forward = _fa4_varlen_interface().flash_attn_varlen_func

    def bind(self, batch, adapter, schedule):
        device = adapter.device
        seg = _implicit_segments(batch)
        if self.name == "direct-fa3":
            from . import _direct_fa3
            if schedule == "split packed prefix" and adapter.capabilities.sliding_window:
                raise UnsupportedBackendError("split packed prefix does not support sliding windows")
            try:
                layer = adapter.model.model.layers[0].self_attn
                dim = layer.head_dim
                heads = layer.q_proj.weight.shape[0] // dim
                kv_heads = layer.k_proj.weight.shape[0] // dim
            except (AttributeError, IndexError) as exc:
                raise UnsupportedBackendError("Direct needs separate Llama Q/K projections") from exc
            execute = _direct_fa3.bind(seg, heads=heads, kv_heads=kv_heads, head_dim=dim,
                                       device=device, design=schedule, dtype=adapter.compute_dtype)
        else:
            paths = [(a, b) for a, b, _, parent in seg.tolist() if b > a and parent < 0]
            if sum(b-a for a, b in paths) != batch.physical_width:
                raise UnsupportedBackendError("vanilla causal attention cannot see shared branches")
            cu = torch.tensor([0] + [b for a, b in paths], dtype=torch.int32, device=device)
            longest = max(b-a for a, b in paths)

            def execute(q, k, v, *, scale, softcap, window):
                local = (window - 1, 0) if window is not None else None
                if self.name == "fa3-varlen":
                    return self.forward(q, k, v, cu, cu, longest, longest, causal=True, softmax_scale=scale,
                                        softcap=softcap or 0., window_size=local or (-1, -1))
                return self.forward(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                                    max_seqlen_q=longest, max_seqlen_k=longest, causal=True,
                                    softmax_scale=scale, softcap=softcap or 0., window_size=local or (None, None))

        def op(q, k, v, *, scale, softcap=None, window=None, **kwargs):
            result = execute(q, k, v, scale=scale, softcap=softcap, window=window)
            out = result[0] if isinstance(result, tuple) else result
            if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
                raise RuntimeError(f"invalid {self.name} output")
            return out
        return op
