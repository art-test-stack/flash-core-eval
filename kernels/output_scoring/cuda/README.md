# output_scoring — CUDA backend (S2a + S2b)

Output-scoring ops (TODO §10; scoring contract C6):

- **S2a** rank-only candidate projection: tensor-only, selects candidate
  weight rows, **no** full-vocabulary normalization/projection and **no LSE
  in rank-only mode**.
- **S2b** exact/streamed normalization: `state_lse` computes **one** full
  trimmed-vocab online LSE per **unique** predictor state, streamed over the
  vocabulary without materializing full logits and reused across all candidate
  targets of that state; `state_argmax` streams
  the native LM argmax per state (first index wins exact ties, no repeated
  transformer pass); `exact_token_nll` reuses the candidate op for per-pair
  target logits and the LSE op for the single per-state normalizer:
  `nll = lse[state] - logit[state, target]` in the FP32 loss dtype, at
  arbitrary predictor positions, never canceling normalizers across differing
  states.

## Files

- `candidate_scores.cu` — the CUDA kernels plus torch-extension host glue,
  following the pinned upstream kernels-community @ `4003e9f`
  `relu/relu_cuda/relu.cu` conventions (plain `__global__`, `TORCH_CHECK`
  validation, `OptionalCUDAGuard`, dispatch on
  `at::cuda::getCurrentCUDAStream()`, `PYBIND11_MODULE` so the same source
  builds as a torch extension).  One warp per `(state, target)` pair: strided
  dot over the head dim with warp-shuffle reduction in the CUDA accumulation
  type (fp32 for fp32/fp16/bf16 — exact products, HMMA-style fp32 accumulate;
  fp64 for fp64), bias added in the accumulator (GEMM-epilogue style), single
  rounding to the compute dtype, then the native tanh softcap
  `(x / sc).tanh() * sc` with per-op rounding, then ATen cast to the output
  (loss) dtype.  One launch covers the whole batch of questions with variable
  choice counts; index bounds are enforced in-kernel through a single int32
  error flag checked once per call (no per-option launch or host sync).  Only
  candidate rows `target < valid_vocab` are read — padded rows
  `[valid_vocab, V_pad)` are never projected.
- `candidate_scores.cu` (cont.) — S2b adds `state_lse_kernel` /
  `state_argmax_kernel`: one block (8 warps) per unique state row; each warp
  streams the trimmed vocabulary `v = warp, warp+8, ...` and computes the
  native logit for `(state, v)` with the **same** warp-shuffle dot procedure as
  `candidate_dot_kernel` (accumulation-type dot, bias in the accumulator,
  single rounding to the compute dtype, tanh softcap with per-op rounding,
  cast to the output dtype), then keeps a running online `(max, sumexp)`
  (LSE) or `(best, first-best-index)` (argmax) pair — no `(S, V)` logits
  matrix is ever materialized, and padded rows `[valid_vocab, V_pad)` are
  never read.  The block serially combines the per-warp pairs into one scalar
  per state.  LSE is the numerically stable online form
  `m_new = max(m, x); l = l*exp(m-m_new) + exp(x-m_new); lse = m + log(l)` in
  the output-dtype accumulation type over output-dtype logits, matching S1
  `torch.logsumexp(project(hidden))` within fp-ulp.  Argmax ties keep the
  first (lowest) vocabulary index.  Host fns `state_lse` / `state_argmax`
  (nested compute/output dtype dispatch, `OptionalCUDAGuard`, current-stream
  launch) return `lse (S,)` in output dtype / `argmax (S,)` int64.
- `output_scoring.py` + `__init__.py` — Python host binding: C4/C6 contract
  validation, `build_candidate_pairs` (variable choice counts → flat pairs via
  `torch.repeat_interleave` with tensor repeat counts), metadata-only
  `plan_candidate_scores` and `plan_exact_token_nll`, and dispatch through
  `candidate_scores`, `exact_state_lse`,
  `exact_lm_argmax` and `exact_token_nll` (reuses the candidate op + the
  per-unique-state LSE op; `nll = lse[state] - logit[state, target]` in the
  output dtype).  **Backend routing**: CUDA tensors dispatch the extension
  kernels (backend `"cuda"`); CPU tensors run a portable Torch mirror of the
  same chunked online-LSE/argmax algorithm (backend `"torch"`, always recorded
  in the plan — never a silent substitution; the mirror never loads the
  extension).  Extension loading is dev-only:
  `CORE_EVAL_OUTPUT_SCORING_SO=/path/to/ext.so` or a local
  `torch.utils.cpp_extension.load` build of the `.cu` (needs nvcc, no GPU
  needed to build); the production artifact is the K5-built kernel-builder
  extension (build.toml/flake/lock/registration are K5-owned, not in this
  subtree).
- `../tests/test_output_scoring.py` — CPU dispatch/composition tests (pair
  mapping with variable counts, plan validation, routing, bounds,
  mixed-dtype contract, equivalence of the pair mapping with the S1
  `candidate_logits` rank path) plus **prepared** deterministic GPU tests
  (real CUDA device, parity vs S1 full-head candidate columns, valid target
  bounds incl. the padded-row boundary, ties, different choice counts, BF16,
  real softcap values) that skip when no CUDA device/toolchain is present.
  S2b adds CPU tests that run the exact ops through the torch mirror and
  compare vs the S1/native reference (per-token NLL, winner, first ties,
  shared-state LSE reuse, trim/bias/softcap/BF16 incl. real nonzero
  softcap, never-cancel-normalizers counterexample, LM argmax, chunk
  invariance of the streamed LSE, routing) plus **prepared**
  GPU parity tests (exact NLL vs S1 on device, one LSE per unique state,
  argmax parity + first tie, bounds flag, NaN padded rows never read).

## Status (S2a + S2b)

- Source + API written against the pinned kernel-builder conventions;
  CPU dispatch/composition tests (S2a) and CPU exact-mode tests via the torch
  mirror (S2b) run and pass (see tests).  No CUDA execution performed or
  authorized on this host (no GPU, no nvcc) — **all hardware results are
  pending, not passed**.  Build-only verification was not possible locally
  (nvcc absent); the `.cu` is prepared for a build-only `nvcc` compile check
  when a toolchain is available.
- The streamed-vocab reduction is a hypothesis: scalar streamed-vocab loops
  may be slower than an optimized GEMM — **no throughput is claimed** until
  measured on hardware.
- Not in scope: Metal output kernel (not approved); rank-only mode is not
  duplicated inside the exact API.
