"""Isolated numerical parity tests for the native Metal shared-prefix attention (K4a).

The genuine Metal shader (``kernels/shared_prefix_attn/metal/shared_prefix_attn.metal``)
is dispatched through the dev host binding (``torch.mps.compile_shader``) and
compared against the L1 Torch oracle ``src/flash_core_eval.attention.shared_prefix_attn``
(contract C5) on tiny packed layouts built with the real C3 layout planner.

Coverage: multiple questions in one pack, unequal / one-token / empty branches,
nonaligned segment boundaries, sibling and cross-question perturbation isolation,
GQA and MHA, nondefault scale, softcap, sliding window, fp32/fp16/bf16, and
explicit rejection of unsupported inputs.

Hardware/toolchain skips are reported distinctly from correctness: when MPS or the
shader toolchain is absent, the parity tests skip with an explicit reason and
``test_toolchain_status`` records the exact environment instead of passing silently.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flash_core_eval.attention import shared_prefix_attn as oracle  # noqa: E402  (C5 oracle)
from flash_core_eval.layout import Row, pack_shared_prefix  # noqa: E402  (C3 layout)

_spec = importlib.util.spec_from_file_location(
    "core_eval_metal_test_binding", REPO_ROOT / "kernels/shared_prefix_attn/metal/metal_attn.py"
)
metal_attn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(metal_attn)
metal_available = metal_attn.metal_available
metal_attn_fn = metal_attn.shared_prefix_attn

MPS_AVAILABLE = metal_available()
requires_mps = pytest.mark.skipif(
    not MPS_AVAILABLE,
    reason="MPS device / torch.mps shader toolchain absent on this host "
    "(hardware-toolchain skip, NOT a correctness result)",
)


# ---------------------------------------------------------------------------
# Tiny packed fixtures built with the real C3 planner (<= 4 rows per forward).
# ---------------------------------------------------------------------------

def q1_rows():
    # mc question; prompt [10,11,12,13] plus shared scored token 21 -> prefix 5;
    # unequal branches of length 1, 1 and 2 (nonaligned segment boundaries).
    p = [10, 11, 12, 13]
    return [
        Row("q1", 0, "mc", p + [21, 20], 4, 6, gold=0, task="t1"),
        Row("q1", 1, "mc", p + [21, 22], 4, 6, gold=0, task="t1"),
        Row("q1", 2, "mc", p + [21, 23, 24], 4, 7, gold=0, task="t1"),
    ]


def q2_rows():
    # schema question with a one-token option whose predictor is the last prompt token.
    p = [30, 31]
    return [
        Row("q2", 0, "schema", p + [40, 41], 2, 4, gold=1, task="t2"),
        Row("q2", 1, "schema", p + [42], 2, 3, gold=1, task="t2"),
    ]


def q3_row():
    return Row("q3", 0, "lm", [50, 51, 52, 53, 54], 1, 5, gold=0, task="t3")


def q4_rows():
    # empty-answer option (branch length 0) and a one-token branch.
    p = [60, 61]
    return [
        Row("q4", 0, "mc", p, 1, 1, gold=0, task="t4"),
        Row("q4", 1, "mc", p + [62], 2, 3, gold=0, task="t4"),
    ]


PACKS = {
    # q1 shares its prefix; the LM row rides along as an independent row.
    "q1+lm": q1_rows() + [q3_row()],
    # two questions in one pack; only the larger-prefix group shares (q1 pair).
    "q1pair+q2": q1_rows()[:2] + q2_rows(),
    # schema question alone: one-token branch sharing a 2-token prefix.
    "q2": q2_rows(),
    # empty + one-token branches.
    "q4": q4_rows(),
}


def make_qkv(T, Hq, Hkv, D, dtype, seed=42):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(T, Hq, D, generator=g).to(dtype)
    k = torch.randn(T, Hkv, D, generator=g).to(dtype)
    v = torch.randn(T, Hkv, D, generator=g).to(dtype)
    return q, k, v


def run_parity(batch, Hq, Hkv, D, dtype, kw, atol):
    """Run the Metal kernel on MPS and the C5 oracle on CPU; assert parity +
    that a real kernel dispatch happened.  Returns (metal_out, oracle_out)."""
    T = batch.physical_width
    q, k, v = make_qkv(T, Hq, Hkv, D, dtype)
    seg, pos = batch.segments, batch.positions
    out_m = metal_attn_fn(
        q.to("mps"), k.to("mps"), v.to("mps"),
        segments=seg, positions=pos, allow_jit=True, **kw,
    )
    out_o = oracle(q.float(), k.float(), v.float(), segments=seg, positions=pos, **kw)
    assert out_m.shape == (T, Hq, D) and out_m.device.type == "mps"
    torch.testing.assert_close(out_m.cpu().float(), out_o, atol=atol, rtol=atol)
    return out_m.cpu(), out_o


# ---------------------------------------------------------------------------
# Toolchain status (always runs; records skips distinctly from correctness).
# ---------------------------------------------------------------------------

def test_toolchain_status():
    """Record the local Metal toolchain status explicitly."""
    info = {"mps_available": MPS_AVAILABLE, "compile_shader": hasattr(torch.mps, "compile_shader"),
            "load_metallib": hasattr(torch.mps, "load_metallib"), "xcrun_metal_cli": None}
    metal = shutil.which("metal")
    if metal is None:
        try:
            metal = subprocess.run(["xcrun", "--find", "metal"], capture_output=True, text=True).stdout.strip()
        except Exception:
            metal = ""
    if metal and Path(metal).exists():
        probe = subprocess.run([metal, "--version"], capture_output=True, text=True)
        info["xcrun_metal_cli"] = probe.returncode == 0
        if probe.returncode != 0:
            info["xcrun_metal_cli_error"] = (probe.stderr or probe.stdout).strip()[:200]
    print(f"\nK4a toolchain status: {info}")
    assert isinstance(MPS_AVAILABLE, bool)


# ---------------------------------------------------------------------------
# Optional: the C++/ObjC++ torch-extension host (metal_attn.mm) when a build is
# provided via CORE_EVAL_METAL_EXT (the kernel-builder build itself is K5-owned).
# ---------------------------------------------------------------------------

@requires_mps
def test_torch_extension_host_if_built():
    ext_path = os.environ.get("CORE_EVAL_METAL_EXT", "")
    if not ext_path or not Path(ext_path).exists():
        pytest.skip(
            "metal_attn.mm torch extension not built locally (build is K5-owned); "
            "the dev compile_shader dispatch path is covered by the parity tests above"
        )
    spec = importlib.util.spec_from_file_location("core_eval_metal_attn", ext_path)
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    batch = pack_shared_prefix(PACKS["q2"])
    T = batch.physical_width
    q, k, v = make_qkv(T, 2, 1, 8, torch.float32)
    out = ext.shared_prefix_attn(
        q.to("mps"), k.to("mps"), v.to("mps"),
        batch.segments.to("mps"), batch.positions.to("mps"),
        0.7, 15.0, 3,
    )
    ref = oracle(q, k, v, segments=batch.segments, positions=batch.positions,
                 scale=0.7, softcap=15.0, window=3)
    assert out.device.type == "mps" and out.shape == (T, 2, 8)
    torch.testing.assert_close(out.cpu(), ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Numerical parity vs the C5 oracle (require MPS + shader toolchain).
# ---------------------------------------------------------------------------

@requires_mps
@pytest.mark.parametrize("pack_name", sorted(PACKS))
@pytest.mark.parametrize(
    "Hq,Hkv,D",
    [(2, 1, 8), (2, 2, 5), (2, 1, 32)],  # GQA, MHA, nonaligned head dim
)
def test_parity_packed_layouts(pack_name, Hq, Hkv, D):
    batch = pack_shared_prefix(PACKS[pack_name])
    run_parity(batch, Hq, Hkv, D, torch.float32, {}, atol=1e-5)


@requires_mps
@pytest.mark.parametrize("pack_name", sorted(PACKS))
@pytest.mark.parametrize(
    "kw",
    [
        dict(scale=0.5),                      # nondefault native scale
        dict(softcap=30.0),                   # softcap before softmax
        dict(window=2),                       # logical sliding window
        dict(scale=0.7, softcap=15.0, window=3),  # all combined
    ],
)
def test_parity_scale_softcap_window(pack_name, kw):
    batch = pack_shared_prefix(PACKS[pack_name])
    run_parity(batch, 2, 1, 8, torch.float32, kw, atol=1e-5)


@requires_mps
@pytest.mark.parametrize("dtype,atol", [(torch.float16, 5e-3), (torch.bfloat16, 2e-2)])
def test_parity_low_precision(dtype, atol):
    batch = pack_shared_prefix(PACKS["q1+lm"])
    run_parity(batch, 2, 1, 16, dtype, dict(scale=0.7, softcap=15.0, window=3), atol=atol)


@requires_mps
def test_default_scale_matches_oracle():
    # scale=None must use 1/sqrt(D) natively in the kernel, not a guessed value.
    batch = pack_shared_prefix(PACKS["q2"])
    T = batch.physical_width
    q, k, v = make_qkv(T, 2, 1, 8, torch.float32)
    out_m = metal_attn_fn(q.to("mps"), k.to("mps"), v.to("mps"),
                          segments=batch.segments, positions=batch.positions, allow_jit=True)
    out_o = oracle(q, k, v, segments=batch.segments, positions=batch.positions)  # scale=None
    torch.testing.assert_close(out_m.cpu(), out_o, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Perturbation isolation (sibling branches and other questions).
# ---------------------------------------------------------------------------

@requires_mps
def test_sibling_and_cross_question_perturbation_isolation():
    batch = pack_shared_prefix(PACKS["q1+lm"])
    T = batch.physical_width
    Hq, Hkv, D = 2, 1, 8
    q, k, v = make_qkv(T, Hq, Hkv, D, torch.float32)
    seg = batch.segments

    def run(qq, kk, vv):
        return metal_attn_fn(qq.to("mps"), kk.to("mps"), vv.to("mps"),
                             segments=seg, positions=batch.positions, allow_jit=True).cpu()

    base = run(q, k, v)
    # packed token ranges per segment (from the C3 segment table)
    seg_ranges = {i: (int(seg[i, 0]), int(seg[i, 1])) for i in range(seg.shape[0])}
    # q1 branches are segments 1..3; the independent LM row is the last segment.
    sibling_lo, sibling_hi = seg_ranges[2]  # q1 option 1 branch
    other_q_lo, other_q_hi = seg_ranges[seg.shape[0] - 1]  # other question (LM row)

    v2 = v.clone(); v2[sibling_lo:sibling_hi] += 100.0   # perturb sibling branch V
    out = run(q, k, v2)
    keep = [i for i in range(T) if not (sibling_lo <= i < sibling_hi)]
    assert torch.equal(out[keep], base[keep]), "sibling perturbation leaked into other rows"

    k3 = k.clone(); k3[other_q_lo:other_q_hi] += 100.0   # perturb other question's K
    out = run(q, k3, v)
    keep = [i for i in range(T) if not (other_q_lo <= i < other_q_hi)]
    assert torch.equal(out[keep], base[keep]), "cross-question perturbation leaked"

    q4 = q.clone(); q4[seg_ranges[1][0]] += 100.0         # perturb one query row
    out = run(q4, k, v)
    keep = [i for i in range(T) if i != seg_ranges[1][0]]
    assert torch.equal(out[keep], base[keep]), "query perturbation leaked into other rows"

    # the perturbed rows themselves must actually change (sanity of the probe)
    assert not torch.equal(out[seg_ranges[1][0]], base[seg_ranges[1][0]])


# ---------------------------------------------------------------------------
# Explicit rejection of unsupported configurations.
# ---------------------------------------------------------------------------

def test_reject_bad_shapes_and_dtypes_cpu():
    # These rejections fire before any device/Metal dispatch, so they run on any host.
    q = torch.randn(4, 2, 8)
    k = torch.randn(4, 1, 8)
    v = torch.randn(4, 1, 8)
    seg = torch.tensor([[0, 4, 0]], dtype=torch.int32)
    pos = torch.arange(4, dtype=torch.int32)
    with pytest.raises(ValueError, match="3D"):
        metal_attn_fn(q[0], k, v, segments=seg, positions=pos, allow_jit=True)
    with pytest.raises(ValueError, match="floating dtype|dtype"):
        metal_attn_fn(q.double(), k.double(), v.double(), segments=seg, positions=pos, allow_jit=True)
    with pytest.raises(ValueError, match="same T"):
        metal_attn_fn(q, k[:3], v, segments=seg, positions=pos, allow_jit=True)
    with pytest.raises(ValueError, match="head dim mismatch"):
        metal_attn_fn(q, torch.randn(4, 1, 4), v, segments=seg, positions=pos, allow_jit=True)
    with pytest.raises(ValueError, match="Hq % Hkv"):
        metal_attn_fn(torch.randn(4, 3, 8), torch.randn(4, 2, 8), torch.randn(4, 2, 8),
                      segments=seg, positions=pos, allow_jit=True)
    with pytest.raises(ValueError, match="head dim D=300"):
        metal_attn_fn(torch.randn(4, 2, 300), torch.randn(4, 1, 300), torch.randn(4, 1, 300),
                      segments=seg, positions=pos, allow_jit=True)
    with pytest.raises(ValueError, match="scale"):
        metal_attn_fn(q, k, v, segments=seg, positions=pos, scale=-1.0, allow_jit=True)
    with pytest.raises(ValueError, match="softcap"):
        metal_attn_fn(q, k, v, segments=seg, positions=pos, softcap=0.0, allow_jit=True)
    with pytest.raises(ValueError, match="window"):
        metal_attn_fn(q, k, v, segments=seg, positions=pos, window=0, allow_jit=True)
    with pytest.raises(ValueError, match="MPS"):
        metal_attn_fn(q, k, v, segments=seg, positions=pos, allow_jit=True)  # cpu tensors


@requires_mps
def test_reject_malformed_segments_and_noncontiguous():
    q, k, v = (torch.randn(6, 2, 8, device="mps") for _ in range(3))
    pos = torch.arange(6, dtype=torch.int32)
    with pytest.raises(ValueError, match="partition"):
        metal_attn_fn(q, k, v, segments=torch.tensor([[0, 3, 0], [4, 6, 0]]), positions=pos, allow_jit=True)
    with pytest.raises(ValueError, match="root segment"):
        metal_attn_fn(q, k, v, segments=torch.tensor([[0, 2, 0], [2, 6, 3]]), positions=pos, allow_jit=True)
    with pytest.raises(ValueError, match="contiguous"):
        qnc = torch.randn(6, 2, 16, device="mps")[:, :, ::2]
        metal_attn_fn(qnc, k, v, segments=torch.tensor([[0, 6, 0]]), positions=pos, allow_jit=True)


@requires_mps
def test_no_library_configured_raises_clear_error(monkeypatch):
    monkeypatch.delenv("CORE_EVAL_METAL_DEV_JIT", raising=False)
    monkeypatch.delenv("CORE_EVAL_METAL_METALLIB", raising=False)
    metal_attn._reset_library()
    q, k, v = (torch.randn(4, 2, 8, device="mps") for _ in range(3))
    with pytest.raises(RuntimeError, match="kernel-builder AOT"):
        metal_attn_fn(q, k, v, segments=torch.tensor([[0, 4, 0]]),
                      positions=torch.arange(4, dtype=torch.int32), allow_jit=False)


# ---------------------------------------------------------------------------
# Optional dev path: locally AOT-compiled .metallib via torch.mps.load_metallib.
# Skips with the exact blocker when the standalone metal CLI is unusable.
# ---------------------------------------------------------------------------

@requires_mps
def test_load_metallib_dev_path(tmp_path, monkeypatch):
    metal = shutil.which("metal")
    if metal is None:
        found = subprocess.run(["xcrun", "--find", "metal"], capture_output=True, text=True).stdout.strip()
        metal = found if found and Path(found).exists() else None
    if metal is None:
        pytest.skip("standalone metal CLI not found via xcrun (load_metallib dev path unqualified)")
    air = tmp_path / "sp.air"
    lib = tmp_path / "sp.metallib"
    shader = REPO_ROOT / "kernels/shared_prefix_attn/metal/shared_prefix_attn.metal"
    r = subprocess.run([metal, "-c", str(shader), "-o", str(air)], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"local .metallib compile unsupported (exact blocker: {(r.stderr or r.stdout).strip()[:200]})")
    r = subprocess.run([metal, str(air), "-o", str(lib)], capture_output=True, text=True)
    if r.returncode != 0 or not lib.exists():
        pytest.skip(f"metallib archive unsupported (exact blocker: {(r.stderr or r.stdout).strip()[:200]})")
    monkeypatch.setenv("CORE_EVAL_METAL_METALLIB", str(lib))
    metal_attn._reset_library()
    batch = pack_shared_prefix(PACKS["q2"])
    T = batch.physical_width
    q, k, v = make_qkv(T, 2, 1, 8, torch.float32)
    out_m = metal_attn_fn(q.to("mps"), k.to("mps"), v.to("mps"),
                          segments=batch.segments, positions=batch.positions, allow_jit=False)
    out_o = oracle(q, k, v, segments=batch.segments, positions=batch.positions)
    torch.testing.assert_close(out_m.cpu(), out_o, atol=1e-5, rtol=1e-5)


def test_artifact_probe_uses_public_signature():
    from flash_core_eval.attention import MetalAttentionBackend

    class Artifact:
        def shared_prefix_attn(self, q, k, v, *, segments, positions):
            assert segments.dtype == positions.dtype == torch.int32
            assert segments.device == positions.device == q.device
            self.called = True
            return q

    backend = MetalAttentionBackend.__new__(MetalAttentionBackend)
    backend.device = torch.device("cpu")
    backend.dtype = torch.float32
    backend.module = Artifact()
    backend.impl = "kernels-local-artifact"
    backend.allow_jit = False
    backend._warmup()
    assert backend.module.called
