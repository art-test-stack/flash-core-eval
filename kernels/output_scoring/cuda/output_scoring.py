"""Repository-only CUDA development loader and shared host exports."""
import importlib.util
import os
from functools import partial
from pathlib import Path

from flash_core_eval import _output_scoring as _host

_CU_SOURCE = Path(__file__).with_name("candidate_scores.cu")
_SO_ENV = "CORE_EVAL_OUTPUT_SCORING_SO"
_ext = None
_ext_key = None

def _get_extension():
    """Load (and cache) the CUDA torch extension.

    ``CORE_EVAL_OUTPUT_SCORING_SO`` points at a prebuilt extension; otherwise
    the committed ``.cu`` is compiled with ``torch.utils.cpp_extension`` (dev
    loop; needs a local nvcc).  Raises a clear error when neither is possible.
    """
    global _ext, _ext_key
    so_path = os.environ.get(_SO_ENV, "")
    key = ("so", so_path) if so_path else ("build", str(_CU_SOURCE), _CU_SOURCE.stat().st_mtime_ns)
    if _ext is not None and _ext_key == key:
        return _ext
    if so_path:
        spec = importlib.util.spec_from_file_location("core_eval_output_scoring_cuda", so_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load CUDA extension from {_SO_ENV}={so_path!r}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ext, _ext_key = mod, key
        return _ext
    try:
        from torch.utils.cpp_extension import load
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"torch.utils.cpp_extension unavailable: {exc}") from exc
    try:
        mod = load(
            name="core_eval_output_scoring_cuda",
            sources=[str(_CU_SOURCE)],
            extra_cuda_cflags=["-O3", "-DCORE_EVAL_STANDALONE"],
            verbose=False,
        )
    except Exception as exc:
        raise RuntimeError(
            "failed to build/load the S2a CUDA extension from "
            f"{_CU_SOURCE.name}: {exc}. A local nvcc is required to build it "
            f"(build-only is fine — no GPU needed), or point {_SO_ENV} at a "
            "prebuilt extension .so (kernel-builder artifact, task K5)."
        ) from exc
    _ext, _ext_key = mod, key
    return _ext


def __getattr__(name):
    return getattr(_host, name)


__all__ = _host.__all__
candidate_scores = partial(_host.candidate_scores, ops_provider=_get_extension)
exact_state_lse = partial(_host.exact_state_lse, ops_provider=_get_extension)
exact_lm_argmax = partial(_host.exact_lm_argmax, ops_provider=_get_extension)
exact_token_nll = partial(_host.exact_token_nll, ops_provider=_get_extension)
