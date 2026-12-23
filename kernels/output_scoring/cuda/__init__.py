"""Native CUDA backend for the output-scoring ops (S2a + S2b).

CUDA kernels + torch-extension host source in ``candidate_scores.cu``
(kernel-builder compiled backend; build.toml/flake/lockfiles/registration are
K5-owned) with the Python host binding in ``output_scoring.py``:

* S2a rank-only: batched variable-choice-count candidate projection over
  unique hidden rows — one kernel launch, no full-vocab projection, no LSE.
* S2b exact: ``exact_state_lse`` (ONE streamed full trimmed-vocab online LSE
  per unique predictor state, no full logits materialized), ``exact_lm_argmax``
  (streamed native argmax per state, first index wins ties, no repeated
  transformer pass) and ``exact_token_nll`` (exact conditional NLL per actual
  target = reused per-unique-state LSE minus the reused candidate logit, in
  FP32 loss dtype; normalizers never canceled across differing states).  CPU
  tensors route to the portable Torch mirror of the same streamed algorithm
  (backend ``"torch"``, always recorded in the plan).
"""

from .output_scoring import *
from .output_scoring import __all__ as _dev_exports

__all__ = sorted(_dev_exports)
