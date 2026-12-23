// Torch-extension CUDA host + kernels for the output-scoring ops (TODO §10;
// contract C6):
//
// * S2a rank-only candidate projection `candidate_scores` (merged): tensor-
//   only selection of candidate weight rows, no full-vocab projection, no LSE.
// * S2b exact/streamed normalization (this task): `state_lse` computes ONE
//   full trimmed-vocab online logsumexp per unique predictor state row,
//   streamed over the vocabulary without materializing full logits, and
//   `state_argmax` streams the native vocabulary argmax per state row (LM
//   decision, no repeated transformer pass).  `exact_token_nll` on the Python
//   side reuses `candidate_scores` for the per-pair target logits and
//   `state_lse` for the single per-state normalizer: nll = lse[state] -
//   logit[state, target] in the output (loss) dtype.
//
// This is the kernel-builder compiled-backend source (task K5 owns
// build.toml / flake / lockfiles / registration; this file is backend source
// only).  It follows the pinned upstream kernels-community @ 4003e9f
// `relu/relu_cuda/relu.cu` conventions: a plain `__global__` kernel, a C++
// host function with TORCH_CHECK input validation, `OptionalCUDAGuard`, and
// dispatch on the current torch CUDA stream
// (`at::cuda::getCurrentCUDAStream()`), plus a PYBIND11_MODULE so the same
// source builds as a torch extension (dev loop via
// `torch.utils.cpp_extension.load`; production artifact built by K5).
//
// Op semantics (S2a): given unique hidden rows `hidden` (U, d), the possibly
// padded head weight `weight` (V_pad, d), an optional bias (V_pad,), and a
// flat list of E (state, target) pairs, compute
//
//     out[e] = to_output( softcap( dot(hidden[state[e]], weight[target[e]])
//                                  + bias[target[e]] ) )
//
// in the head compute dtype.  Only the candidate weight rows `target[e]`
// are ever read — padded rows [valid_vocab, V_pad) are never touched and no
// full-vocabulary projection or logsumexp is ever computed (rank-only mode;
// `n_lse == 0` by construction).  One kernel launch covers the whole batch of
// questions with variable choice counts; there is no per-option launch or
// per-option host sync (a single int32 error flag is checked once per call).
//
// Native rounding semantics (C4/C6, matching `NativeHead.project` in
// `src/flash_core_eval/scoring.py`): hidden / weight / bias are cast to the compute
// dtype with ATen `.to()` (existing op), the dot product accumulates in the
// CUDA accumulation type (fp32 for fp32/fp16/bf16 — exact products, matching
// HMMA fp32 accumulation; fp64 for fp64), the bias is added in the
// accumulator like a GEMM bias epilogue, the result is rounded once to the
// compute dtype, the tanh softcap `(x / sc).tanh() * sc` is applied with
// per-op rounding to the compute dtype, and the final result is cast to the
// output (loss) dtype with ATen `.to()`.
//
// ABI (Python binding in output_scoring.py):
//   candidate_scores(hidden, weight, bias?, states, targets,
//                    valid_vocab, softcap, compute_dtype, output_dtype)
//     -> (out (E,) in output_dtype, err (1,) int32)
//   hidden (U, d) / weight (V_pad, d) CUDA floating contiguous; states/targets
//   (E,) integer on the same device; valid_vocab in [1, V_pad]; softcap <= 0
//   disables; compute_dtype/output_dtype are dtype names ("float32",
//   "float64", "half", "bfloat16").
//   err[0] != 0 signals an out-of-bounds pair (state in [0, U),
//   target in [0, valid_vocab)) — checked once by the caller.
//
//   state_lse(hidden, weight, bias?, valid_vocab, softcap,
//             compute_dtype, output_dtype)
//     -> lse (S,) in output_dtype
//   state_argmax(hidden, weight, bias?, valid_vocab, softcap,
//                compute_dtype, output_dtype)
//     -> argmax (S,) int64
//   hidden (S, d) CUDA floating contiguous rows (already deduplicated unique
//   predictor states); weight (V_pad, d); bias (V_pad,) or nullopt;
//   valid_vocab in [1, V_pad]; softcap <= 0 disables; dtype names as above.
//   One block per state row streams the trimmed vocabulary v in
//   [0, valid_vocab) — padded rows [valid_vocab, V_pad) are never read — and
//   never materializes an (S, valid_vocab) logits matrix: each warp keeps a
//   running online (max, sumexp) pair (state_lse) or (best value, first best
//   index) pair (state_argmax) over the output-dtype logits, and the block
//   serially combines the per-warp pairs.  Per-logit semantics are identical
//   to `candidate_dot_kernel` (same warp-shuffle dot in the accumulation type,
//   bias in the accumulator, single rounding to the compute dtype, tanh
//   softcap with per-op rounding, cast to the output dtype), so the target
//   logits of `candidate_scores` and the normalizer of `state_lse` are
//   consistent by construction.  LSE: m_new = max(m, x),
//   l = l*exp(m-m_new) + exp(x-m_new), lse = m + log(l) in the output-dtype
//   accumulation type (numerically stable online LSE, matching S1
//   torch.logsumexp over the output-dtype projection).  Argmax ties keep the
//   FIRST (lowest) vocabulary index, matching native argmax.

#include <ATen/AccumulateType.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>

namespace {

at::ScalarType parse_scalar_type(const std::string& name) {
  if (name == "float32" || name == "torch.float32") return at::kFloat;
  if (name == "float64" || name == "torch.float64") return at::kDouble;
  if (name == "half" || name == "float16" || name == "torch.float16") return at::kHalf;
  if (name == "bfloat16" || name == "torch.bfloat16") return at::kBFloat16;
  TORCH_CHECK(false, "unsupported dtype name '", name,
              "' (supported: float32, float64, half, bfloat16)");
}

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 8;  // 256 threads per block, one warp per pair

// Per-op rounding to the compute dtype, matching native torch op semantics on
// reduced dtypes (each CUDA unary/binary op computes in opmath and rounds the
// result back to the compute dtype).
template <typename scalar_t, typename acc_t>
__device__ __forceinline__ scalar_t round_step(acc_t x) {
  return static_cast<scalar_t>(x);
}

// Native tanh softcap order (x / sc).tanh() * sc, per-op rounding.
template <typename scalar_t, typename acc_t>
__device__ __forceinline__ scalar_t softcap_step(scalar_t x, acc_t sc) {
  scalar_t d = round_step<scalar_t, acc_t>(static_cast<acc_t>(x) / sc);
  scalar_t t = round_step<scalar_t, acc_t>(tanh(static_cast<acc_t>(d)));
  return round_step<scalar_t, acc_t>(static_cast<acc_t>(t) * sc);
}

// One warp per (state, target) pair: strided dot product over the head dim
// with warp-shuffle reduction in the accumulation type.
template <typename scalar_t>
__global__ void candidate_dot_kernel(
    const scalar_t* __restrict__ hidden,   // (U, d)
    const scalar_t* __restrict__ weight,   // (V_pad, d)
    const scalar_t* __restrict__ bias,     // (V_pad,) or nullptr
    const int64_t* __restrict__ states,    // (E,)
    const int64_t* __restrict__ targets,   // (E,)
    scalar_t* __restrict__ out,            // (E,) compute dtype
    int32_t* __restrict__ err,             // (1,)
    const int64_t U, const int64_t valid_vocab, const int64_t d,
    const int64_t E, const float softcap) {
  const int64_t pair = (static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock) +
                       (threadIdx.x >> 5);
  const int lane = threadIdx.x & (kWarpSize - 1);
  if (pair >= E) return;
  const int64_t s = states[pair];
  const int64_t t = targets[pair];
  if (s < 0 || s >= U || t < 0 || t >= valid_vocab) {
    if (lane == 0) err[0] = 1;  // out-of-bounds pair; caller raises once
    return;
  }
  using acc_t = at::acc_type<scalar_t, true>;
  const scalar_t* h = hidden + s * d;
  const scalar_t* w = weight + t * d;
  acc_t acc = static_cast<acc_t>(0);
  for (int64_t i = lane; i < d; i += kWarpSize) {
    acc += static_cast<acc_t>(h[i]) * static_cast<acc_t>(w[i]);
  }
#pragma unroll
  for (int off = kWarpSize / 2; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    if (bias != nullptr) acc += static_cast<acc_t>(bias[t]);
    scalar_t logit = static_cast<scalar_t>(acc);
    out[pair] = softcap > 0.0f ? softcap_step<scalar_t, acc_t>(logit, static_cast<acc_t>(softcap))
                               : logit;
  }
}

// ---------------------------------------------------------------------------
// S2b: exact streamed normalization.  One block (kNormWarps warps) per unique
// predictor state row.  Each warp streams the trimmed vocabulary
// `v = warp, warp + kNormWarps, ...` and computes the native logit for
// (state, v) with the SAME warp-shuffle dot procedure as
// `candidate_dot_kernel` (accumulation-type dot, bias in the accumulator,
// single rounding to the compute dtype, tanh softcap with per-op rounding),
// then casts to the output (loss) dtype.  No (S, valid_vocab) logits matrix is
// ever materialized: `state_lse_kernel` keeps a running online (max, sumexp)
// pair per warp and `state_argmax_kernel` a (best value, first best index)
// pair; the block then serially combines the per-warp pairs (lane 0 of warp
// 0).  LSE: m_new = max(m, x); l = l*exp(m-m_new) + exp(x-m_new);
// lse = m + log(l), accumulated in the output-dtype accumulation type over
// output-dtype logits — numerically stable online LSE matching S1
// torch.logsumexp(project(hidden)) within fp-ulp.  Argmax ties keep the
// FIRST (lowest) vocabulary index (strict `>` within a warp iterating v
// ascending, and explicit index tie-break across warps), matching native
// argmax.
// ---------------------------------------------------------------------------

constexpr int kNormWarps = 8;  // 256 threads per block, one block per state row

// Native logit of (state row `h`, vocab row `v`) in the compute dtype, cast to
// the output dtype.  All lanes participate (the dot uses a warp shuffle
// reduction); only lane 0 holds the reduced value.
template <typename scalar_t, typename out_t>
__device__ __forceinline__ out_t state_logit(
    const scalar_t* __restrict__ h,      // (d,) state row
    const scalar_t* __restrict__ w,      // (d,) vocab row
    const scalar_t* __restrict__ bias,   // (V_pad,) or nullptr
    const int64_t v, const int64_t d, const int lane, const float softcap) {
  using acc_t = at::acc_type<scalar_t, true>;
  acc_t acc = static_cast<acc_t>(0);
  for (int64_t i = lane; i < d; i += kWarpSize) {
    acc += static_cast<acc_t>(h[i]) * static_cast<acc_t>(w[i]);
  }
#pragma unroll
  for (int off = kWarpSize / 2; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  if (lane == 0) {
    if (bias != nullptr) acc += static_cast<acc_t>(bias[v]);
    scalar_t logit = static_cast<scalar_t>(acc);
    if (softcap > 0.0f) logit = softcap_step<scalar_t, acc_t>(logit, static_cast<acc_t>(softcap));
    return static_cast<out_t>(logit);
  }
  return static_cast<out_t>(0);  // unused (only lane 0's value is consumed)
}

template <typename scalar_t, typename out_t>
__global__ void state_lse_kernel(
    const scalar_t* __restrict__ hidden,   // (S, d)
    const scalar_t* __restrict__ weight,   // (V_pad, d)
    const scalar_t* __restrict__ bias,     // (V_pad,) or nullptr
    out_t* __restrict__ lse_out,           // (S,) output dtype
    const int64_t S, const int64_t valid_vocab, const int64_t d,
    const float softcap) {
  const int64_t s = blockIdx.x;
  if (s >= S) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & (kWarpSize - 1);
  using oacc_t = at::acc_type<out_t, true>;
  const scalar_t* h = hidden + s * d;
  const oacc_t neg_inf = -std::numeric_limits<oacc_t>::infinity();
  oacc_t m = neg_inf;
  oacc_t l = static_cast<oacc_t>(0);
  for (int64_t v = warp; v < valid_vocab; v += kNormWarps) {
    const out_t x = state_logit<scalar_t, out_t>(h, weight + v * d, bias, v, d, lane, softcap);
    if (lane == 0) {
      const oacc_t xo = static_cast<oacc_t>(x);
      const oacc_t m_new = m > xo ? m : xo;
      l = l * exp(m - m_new) + exp(xo - m_new);
      m = m_new;
    }
  }
  __shared__ oacc_t sm[kNormWarps];
  __shared__ oacc_t sl[kNormWarps];
  if (lane == 0) {
    sm[warp] = m;
    sl[warp] = l;
  }
  __syncthreads();
  if (warp == 0 && lane == 0) {
    oacc_t mm = sm[0];
    oacc_t ll = sl[0];
    for (int i = 1; i < kNormWarps; ++i) {
      const oacc_t m_new = mm > sm[i] ? mm : sm[i];
      ll = ll * exp(mm - m_new) + sl[i] * exp(sm[i] - m_new);
      mm = m_new;
    }
    lse_out[s] = static_cast<out_t>(mm + log(ll));
  }
}

template <typename scalar_t, typename out_t>
__global__ void state_argmax_kernel(
    const scalar_t* __restrict__ hidden,   // (S, d)
    const scalar_t* __restrict__ weight,   // (V_pad, d)
    const scalar_t* __restrict__ bias,     // (V_pad,) or nullptr
    int64_t* __restrict__ argmax_out,      // (S,)
    const int64_t S, const int64_t valid_vocab, const int64_t d,
    const float softcap) {
  const int64_t s = blockIdx.x;
  if (s >= S) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & (kWarpSize - 1);
  using oacc_t = at::acc_type<out_t, true>;
  const scalar_t* h = hidden + s * d;
  oacc_t best = -std::numeric_limits<oacc_t>::infinity();
  int64_t best_idx = 0;
  for (int64_t v = warp; v < valid_vocab; v += kNormWarps) {
    const out_t x = state_logit<scalar_t, out_t>(h, weight + v * d, bias, v, d, lane, softcap);
    if (lane == 0) {
      const oacc_t xo = static_cast<oacc_t>(x);
      if (xo > best) {  // strict >: first (lowest v) wins exact ties
        best = xo;
        best_idx = v;
      }
    }
  }
  __shared__ oacc_t sb[kNormWarps];
  __shared__ int64_t si[kNormWarps];
  if (lane == 0) {
    sb[warp] = best;
    si[warp] = best_idx;
  }
  __syncthreads();
  if (warp == 0 && lane == 0) {
    oacc_t bv = sb[0];
    int64_t bi = si[0];
    for (int i = 1; i < kNormWarps; ++i) {
      if (sb[i] > bv || (sb[i] == bv && si[i] < bi)) {  // tie -> lowest index
        bv = sb[i];
        bi = si[i];
      }
    }
    argmax_out[s] = bi;
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor> candidate_scores(
    torch::Tensor hidden,                   // (U, d) CUDA floating
    torch::Tensor weight,                   // (V_pad, d) CUDA floating
    c10::optional<torch::Tensor> bias,      // (V_pad,) or nullopt
    torch::Tensor states,                   // (E,) integer
    torch::Tensor targets,                  // (E,) integer
    int64_t valid_vocab,
    double softcap,                         // <= 0 disables
    const std::string& compute_dtype,       // "float32"/"float64"/"half"/"bfloat16"
    const std::string& output_dtype) {
  const auto cdtype = parse_scalar_type(compute_dtype);
  const auto odtype = parse_scalar_type(output_dtype);
  TORCH_CHECK(hidden.device().is_cuda(), "hidden must be a CUDA tensor");
  TORCH_CHECK(weight.device().is_cuda(), "weight must be a CUDA tensor");
  TORCH_CHECK(hidden.dim() == 2, "hidden must be (U, d), got ", hidden.sizes());
  TORCH_CHECK(weight.dim() == 2, "weight must be (V_pad, d), got ", weight.sizes());
  TORCH_CHECK(hidden.size(1) == weight.size(1),
              "hidden dim ", hidden.size(1), " != weight dim ", weight.size(1));
  // Mixed input dtypes are part of the C4/C6 contract: hidden and weight may
  // have different floating dtypes; both are cast to the compute dtype below.
  for (const auto& t : {hidden, weight}) {
    TORCH_CHECK(t.scalar_type() == at::ScalarType::Float ||
                    t.scalar_type() == at::ScalarType::Double ||
                    t.scalar_type() == at::ScalarType::Half ||
                    t.scalar_type() == at::ScalarType::BFloat16,
                "hidden/weight must have a floating dtype, got ", t.scalar_type());
  }
  const int64_t U = hidden.size(0);
  const int64_t d = hidden.size(1);
  const int64_t V_pad = weight.size(0);
  TORCH_CHECK(d >= 1, "head dim must be >= 1, got ", d);
  TORCH_CHECK(valid_vocab >= 1 && valid_vocab <= V_pad,
              "valid_vocab must be in [1, ", V_pad, "], got ", valid_vocab);
  if (bias.has_value()) {
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == V_pad,
                "bias must be (V_pad,), got ", bias->sizes());
    TORCH_CHECK(bias->scalar_type() == at::ScalarType::Float ||
                    bias->scalar_type() == at::ScalarType::Double ||
                    bias->scalar_type() == at::ScalarType::Half ||
                    bias->scalar_type() == at::ScalarType::BFloat16,
                "bias must have a floating dtype, got ", bias->scalar_type());
    TORCH_CHECK(bias->device() == hidden.device(), "bias must be on the hidden device");
  }
  TORCH_CHECK(states.dim() == 1 && targets.dim() == 1 && states.numel() == targets.numel(),
              "states/targets must be 1D with equal numel, got ", states.sizes(),
              " and ", targets.sizes());
  TORCH_CHECK(states.scalar_type() == at::ScalarType::Long ||
                  states.scalar_type() == at::ScalarType::Int,
              "states must be an integer tensor, got ", states.scalar_type());
  TORCH_CHECK(states.device() == hidden.device() && targets.device() == hidden.device(),
              "states/targets must be on the hidden device");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(hidden));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // Cast hidden / weight / bias to the compute dtype with ATen (existing
  // optimized op; no-op when already in the compute dtype).
  auto h = hidden.to(cdtype).contiguous();
  auto w = weight.to(cdtype).contiguous();
  c10::optional<torch::Tensor> b;
  if (bias.has_value()) b = bias->to(cdtype).contiguous();
  auto s = states.to(at::kLong).contiguous();
  auto t = targets.to(at::kLong).contiguous();

  const int64_t E = s.numel();
  auto out = torch::empty({E}, h.options());
  auto err = torch::zeros({1}, h.options().dtype(at::kInt));
  if (E > 0) {
    dim3 block(kWarpsPerBlock * kWarpSize);
    dim3 grid(static_cast<unsigned int>((E + kWarpsPerBlock - 1) / kWarpsPerBlock));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, cdtype,
                                    "candidate_scores", [&] {
      candidate_dot_kernel<scalar_t><<<grid, block, 0, stream>>>(
          h.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(),
          b.has_value() ? b->data_ptr<scalar_t>() : nullptr,
          s.data_ptr<int64_t>(), t.data_ptr<int64_t>(),
          out.data_ptr<scalar_t>(), err.data_ptr<int32_t>(),
          U, valid_vocab, d, E, static_cast<float>(softcap));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  // Final cast to the output (loss) dtype with ATen.
  return std::make_tuple(out.to(odtype), err);
}

namespace {

// Shared host-side validation for the S2b per-state reduction ops: hidden is
// (S, d) CUDA floating, weight (V_pad, d) CUDA floating with matching d,
// bias (V_pad,) floating or nullopt, valid_vocab in [1, V_pad].  Returns the
// sizes.  (The Python side validates the same contract; these TORCH_CHECKs
// keep the extension safe when called directly.)
std::tuple<int64_t, int64_t, int64_t> check_reduction_inputs(
    const torch::Tensor& hidden, const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& bias, int64_t valid_vocab) {
  TORCH_CHECK(hidden.device().is_cuda(), "hidden must be a CUDA tensor");
  TORCH_CHECK(weight.device().is_cuda(), "weight must be a CUDA tensor");
  TORCH_CHECK(hidden.dim() == 2, "hidden must be (S, d), got ", hidden.sizes());
  TORCH_CHECK(weight.dim() == 2, "weight must be (V_pad, d), got ", weight.sizes());
  TORCH_CHECK(hidden.size(1) == weight.size(1),
              "hidden dim ", hidden.size(1), " != weight dim ", weight.size(1));
  for (const auto& t : {hidden, weight}) {
    TORCH_CHECK(t.scalar_type() == at::ScalarType::Float ||
                    t.scalar_type() == at::ScalarType::Double ||
                    t.scalar_type() == at::ScalarType::Half ||
                    t.scalar_type() == at::ScalarType::BFloat16,
                "hidden/weight must have a floating dtype, got ", t.scalar_type());
  }
  const int64_t S = hidden.size(0);
  const int64_t d = hidden.size(1);
  const int64_t V_pad = weight.size(0);
  TORCH_CHECK(d >= 1, "head dim must be >= 1, got ", d);
  TORCH_CHECK(valid_vocab >= 1 && valid_vocab <= V_pad,
              "valid_vocab must be in [1, ", V_pad, "], got ", valid_vocab);
  if (bias.has_value()) {
    TORCH_CHECK(bias->dim() == 1 && bias->size(0) == V_pad,
                "bias must be (V_pad,), got ", bias->sizes());
    TORCH_CHECK(bias->scalar_type() == at::ScalarType::Float ||
                    bias->scalar_type() == at::ScalarType::Double ||
                    bias->scalar_type() == at::ScalarType::Half ||
                    bias->scalar_type() == at::ScalarType::BFloat16,
                "bias must have a floating dtype, got ", bias->scalar_type());
    TORCH_CHECK(bias->device() == hidden.device(), "bias must be on the hidden device");
  }
  return std::make_tuple(S, d, V_pad);
}

}  // namespace

// S2b: one full trimmed-vocab online LSE per row of `hidden` (unique predictor
// states), streamed over the vocabulary without materializing full logits.
// Returns lse (S,) in the output dtype.  Exactly one block per state row is
// launched (one full-vocab reduction per unique state, reused by the caller
// across all candidate targets of that state).
torch::Tensor state_lse(
    torch::Tensor hidden,                   // (S, d) CUDA floating
    torch::Tensor weight,                   // (V_pad, d) CUDA floating
    c10::optional<torch::Tensor> bias,      // (V_pad,) or nullopt
    int64_t valid_vocab,
    double softcap,                         // <= 0 disables
    const std::string& compute_dtype,
    const std::string& output_dtype) {
  const auto cdtype = parse_scalar_type(compute_dtype);
  const auto odtype = parse_scalar_type(output_dtype);
  const auto sizes = check_reduction_inputs(hidden, weight, bias, valid_vocab);
  const int64_t S = std::get<0>(sizes);
  const int64_t d = std::get<1>(sizes);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(hidden));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto h = hidden.to(cdtype).contiguous();
  auto w = weight.to(cdtype).contiguous();
  c10::optional<torch::Tensor> b;
  if (bias.has_value()) b = bias->to(cdtype).contiguous();
  auto out = torch::empty({S}, h.options().dtype(odtype));
  if (S > 0) {
    dim3 block(kNormWarps * kWarpSize);
    dim3 grid(static_cast<unsigned int>(S));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, cdtype,
                                    "state_lse", [&] {
      using c_scalar_t = scalar_t;  // compute dtype (shadowed below)
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, odtype,
                                      "state_lse_out", [&] {
        state_lse_kernel<c_scalar_t, scalar_t><<<grid, block, 0, stream>>>(
            h.data_ptr<c_scalar_t>(), w.data_ptr<c_scalar_t>(),
            b.has_value() ? b->data_ptr<c_scalar_t>() : nullptr,
            out.data_ptr<scalar_t>(), S, valid_vocab, d,
            static_cast<float>(softcap));
      });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

// S2b: native vocabulary argmax per row of `hidden` (LM decision), streamed
// over the trimmed vocabulary with the same per-logit semantics as
// `candidate_scores`/`state_lse`; exact ties keep the first (lowest) index.
// No full logits matrix and no repeated transformer pass — this consumes the
// selected hidden states only.  Returns argmax (S,) int64.
torch::Tensor state_argmax(
    torch::Tensor hidden,                   // (S, d) CUDA floating
    torch::Tensor weight,                   // (V_pad, d) CUDA floating
    c10::optional<torch::Tensor> bias,      // (V_pad,) or nullopt
    int64_t valid_vocab,
    double softcap,                         // <= 0 disables
    const std::string& compute_dtype,
    const std::string& output_dtype) {
  const auto cdtype = parse_scalar_type(compute_dtype);
  const auto odtype = parse_scalar_type(output_dtype);
  const auto sizes = check_reduction_inputs(hidden, weight, bias, valid_vocab);
  const int64_t S = std::get<0>(sizes);
  const int64_t d = std::get<1>(sizes);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(hidden));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto h = hidden.to(cdtype).contiguous();
  auto w = weight.to(cdtype).contiguous();
  c10::optional<torch::Tensor> b;
  if (bias.has_value()) b = bias->to(cdtype).contiguous();
  auto out = torch::empty({S}, h.options().dtype(at::kLong));
  if (S > 0) {
    dim3 block(kNormWarps * kWarpSize);
    dim3 grid(static_cast<unsigned int>(S));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, cdtype,
                                    "state_argmax", [&] {
      using c_scalar_t = scalar_t;
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, odtype,
                                      "state_argmax_out", [&] {
        state_argmax_kernel<c_scalar_t, scalar_t><<<grid, block, 0, stream>>>(
            h.data_ptr<c_scalar_t>(), w.data_ptr<c_scalar_t>(),
            b.has_value() ? b->data_ptr<c_scalar_t>() : nullptr,
            out.data_ptr<int64_t>(), S, valid_vocab, d,
            static_cast<float>(softcap));
      });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

#ifdef CORE_EVAL_STANDALONE
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("candidate_scores", &candidate_scores,
        "Candidate-only rank-mode output projection (S2a): one launch over all "
        "(state, target) pairs; returns (logits (E,) in output dtype, int32 "
        "error flag). No full-vocab projection, no LSE.");
  m.def("state_lse", &state_lse,
        "S2b exact streamed normalization: one full trimmed-vocab online LSE "
        "per row of hidden (unique predictor states), streamed without "
        "materializing full logits; returns lse (S,) in output dtype.");
  m.def("state_argmax", &state_argmax,
        "S2b LM argmax per row of hidden, streamed over the trimmed vocab "
        "with native logit semantics; first index wins exact ties; returns "
        "argmax (S,) int64. No repeated transformer pass.");
}

#endif
