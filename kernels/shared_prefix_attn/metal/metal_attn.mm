// Torch-extension host for the native Metal shared-prefix attention kernel (K4a).
//
// This is the kernel-builder AOT host source (task K5 builds/owns build.toml,
// flake, lockfiles and registration; this file is backend source only).  It
// follows the upstream kernels-community @ 4003e9f metal-flash-sdpa host
// pattern (sdpa-metal/scaled_dot_product_attention.mm): an AOT-compiled
// .metallib embedded by the builder (EMBEDDED_METALLIB_HEADER) or loaded from
// CORE_EVAL_METAL_METALLIB, compute pipelines cached per dtype entry point
// (sp_attn_f32 / sp_attn_f16 / sp_attn_bf16 from shared_prefix_attn.metal), and
// dispatch on the current torch MPS stream.
//
// ABI (must match shared_prefix_attn.metal exactly):
//   buffer 0..3: q, k, v, out  (device ElT*, (T,H,D) row-major, contiguous)
//   buffer 4:    segments (int32 (S,3) [start,end,prefix_len))
//   buffer 5:    positions (int32 (T,))
//   buffers 6..13 (setBytes): T, Hq, Hkv, D, S (int32), scale, softcap (float,
//                <=0 disables), window (int32, <0 disables)
//   grid: one thread per (query token, head), guarded by tid < T*Hq.
//
// Semantics: contract C5 — identical to flash_core_eval.attention.shared_prefix_attn
// and to the dev binding in metal_attn.py (branch-aware visibility over the
// original contiguous unique Q/K/V, online softmax, native scale / softcap /
// sliding window / GQA, output (T,Hq,D) in query order).

#include <ATen/mps/MPSDevice.h>
#include <ATen/mps/MPSStream.h>
#include <torch/extension.h>
#include <torch/torch.h>

#include <cmath>
#include <mutex>
#include <string>
#include <unordered_map>

#ifdef EMBEDDED_METALLIB_HEADER
#include EMBEDDED_METALLIB_HEADER
#endif

#import <Metal/Metal.h>

namespace {

constexpr int32_t kMaxHeadDim = 256;  // matches MAX_HEAD_DIM in the shader

id<MTLBuffer> getMTLBufferStorage(const torch::Tensor &tensor) {
  return __builtin_bit_cast(id<MTLBuffer>, tensor.storage().data());
}

void setTensor(id<MTLComputeCommandEncoder> encoder, const torch::Tensor &t,
               NSUInteger index) {
  [encoder setBuffer:getMTLBufferStorage(t)
              offset:t.storage_offset() * t.element_size()
             atIndex:index];
}

id<MTLLibrary> getLibrary() {
  static std::mutex mutex;
  static id<MTLLibrary> lib = nil;
  std::lock_guard<std::mutex> lock(mutex);
  if (lib) {
    return lib;
  }
  id<MTLDevice> device = at::mps::MPSDevice::getInstance()->device();
  TORCH_CHECK(device, "no MPS device available");
  NSError *error = nil;
  const char *env_path = std::getenv("CORE_EVAL_METAL_METALLIB");
  if (env_path && env_path[0]) {
    // Local AOT artifact (kernel-builder output) loaded from an explicit path.
    NSString *path = [NSString stringWithUTF8String:env_path];
    NSURL *url = [NSURL fileURLWithPath:path];
    lib = [device newLibraryWithURL:url error:&error];
    TORCH_CHECK(lib, "failed to load metallib from ", env_path, ": ",
                error ? error.localizedDescription.UTF8String : "unknown");
    return lib;
  }
#ifdef EMBEDDED_METALLIB_HEADER
  lib = EMBEDDED_METALLIB_NAMESPACE::createLibrary(device, &error);
  TORCH_CHECK(lib, "failed to create Metal library from embedded metallib: ",
              error ? error.localizedDescription.UTF8String : "unknown");
  return lib;
#else
  TORCH_CHECK(false,
              "no Metal library: build with kernel-builder (embedded metallib) "
              "or set CORE_EVAL_METAL_METALLIB to an AOT .metallib path");
#endif
}

id<MTLComputePipelineState> getPipeline(const std::string &kernel_name) {
  static std::mutex mutex;
  static std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = cache.find(kernel_name);
  if (it != cache.end()) {
    return it->second;
  }
  id<MTLDevice> device = at::mps::MPSDevice::getInstance()->device();
  NSError *error = nil;
  id<MTLLibrary> lib = getLibrary();
  id<MTLFunction> function =
      [lib newFunctionWithName:[NSString stringWithUTF8String:kernel_name.c_str()]];
  TORCH_CHECK(function, "Metal function not found in library: ", kernel_name);
  id<MTLComputePipelineState> pipeline =
      [device newComputePipelineStateWithFunction:function error:&error];
  TORCH_CHECK(pipeline, "failed to create compute pipeline for ", kernel_name,
              ": ", error ? error.localizedDescription.UTF8String : "unknown");
  cache.emplace(kernel_name, pipeline);
  return pipeline;
}

std::string kernelNameFor(torch::ScalarType dtype) {
  switch (dtype) {
    case torch::kFloat:
      return "sp_attn_f32";
    case torch::kHalf:
      return "sp_attn_f16";
    case torch::kBFloat16:
      return "sp_attn_bf16";
    default:
      TORCH_CHECK(false, "unsupported dtype for Metal shared-prefix attention: ",
                  dtype, " (supported: float32, float16, bfloat16)");
  }
}

void checkQKVTensor(const torch::Tensor &t, const char *name,
                    torch::ScalarType dtype, int64_t T, int64_t D) {
  TORCH_CHECK(t.device().is_mps(), name, " must be on the MPS device, got ",
              t.device());
  TORCH_CHECK(t.scalar_type() == dtype, name, " must have dtype ", dtype,
              ", got ", t.scalar_type());
  TORCH_CHECK(t.dim() == 3, name,
              " must be 3D (T, H, D) on the single contiguous T axis, got ",
              t.sizes());
  TORCH_CHECK(t.size(0) == T, name, " must have T=", T, ", got ", t.sizes());
  TORCH_CHECK(t.size(2) == D, name, " must have head dim D=", D, ", got ",
              t.sizes());
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous (T, H, D) row-major");
}

}  // namespace

// Native Metal shared-prefix attention (contract C5).  See file header for the
// ABI and semantics; mirrors kernels/shared_prefix_attn/metal/metal_attn.py.
torch::Tensor shared_prefix_attn(
    torch::Tensor q,        // (T, Hq, D)
    torch::Tensor k,        // (T, Hkv, D)
    torch::Tensor v,        // (T, Hkv, D)
    torch::Tensor segments, // (S, 3) int32 [start, end, prefix_len)
    torch::Tensor positions, // (T,) int32 logical positions
    double scale,
    c10::optional<double> softcap,
    c10::optional<int64_t> window) {
  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3,
              "q/k/v must be 3D (T, H, D) on the single contiguous T axis");
  const int64_t T = q.size(0);
  const int64_t Hq = q.size(1);
  const int64_t D = q.size(2);
  const int64_t Hkv = k.size(1);
  TORCH_CHECK(k.size(0) == T && v.size(0) == T, "q/k/v must share the same T");
  TORCH_CHECK(k.size(2) == D && v.size(2) == D, "head dim mismatch q/k/v");
  TORCH_CHECK(v.size(1) == Hkv, "k and v must have the same head count");
  TORCH_CHECK(Hkv >= 1 && Hq % Hkv == 0,
              "GQA head mapping requires Hq % Hkv == 0, got Hq=", Hq,
              ", Hkv=", Hkv);
  TORCH_CHECK(D >= 1 && D <= kMaxHeadDim, "head dim D=", D,
              " outside Metal kernel support [1, ", kMaxHeadDim, "]");
  TORCH_CHECK(scale > 0 && std::isfinite(scale), "scale must be positive finite");
  TORCH_CHECK(!softcap.has_value() || (softcap.value() > 0 && std::isfinite(softcap.value())),
              "softcap must be positive finite");
  TORCH_CHECK(!window.has_value() || window.value() >= 1,
              "window must be a positive int");
  const torch::ScalarType dtype = q.scalar_type();
  checkQKVTensor(q, "q", dtype, T, D);
  checkQKVTensor(k, "k", dtype, T, D);
  checkQKVTensor(v, "v", dtype, T, D);
  TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
              "q/k/v dtypes must match");
  TORCH_CHECK(segments.device().is_mps() && segments.scalar_type() == torch::kInt &&
                  segments.dim() == 2 && segments.size(1) == 3,
              "segments must be an MPS int32 (S, 3) tensor");
  TORCH_CHECK(positions.device().is_mps() && positions.scalar_type() == torch::kInt &&
                  positions.dim() == 1 && positions.size(0) == T,
              "positions must be an MPS int32 (T,) tensor");
  TORCH_CHECK(segments.is_contiguous() && positions.is_contiguous(),
              "segments/positions must be contiguous");
  const int64_t S = segments.size(0);
  TORCH_CHECK(S >= 0 && S <= T, "segment count S=", S, " out of range for T=", T);

  auto out = torch::empty_like(q);
  if (T == 0) {
    return out;
  }

  const std::string kernel_name = kernelNameFor(dtype);
  id<MTLComputePipelineState> pipeline = getPipeline(kernel_name);

  const int32_t T32 = static_cast<int32_t>(T);
  const int32_t Hq32 = static_cast<int32_t>(Hq);
  const int32_t Hkv32 = static_cast<int32_t>(Hkv);
  const int32_t D32 = static_cast<int32_t>(D);
  const int32_t S32 = static_cast<int32_t>(S);
  const float scale_f = static_cast<float>(scale);
  const float softcap_f =
      softcap.has_value() ? static_cast<float>(softcap.value()) : 0.0f;
  const int32_t window_i =
      window.has_value() ? static_cast<int32_t>(window.value()) : -1;

  const int64_t threads = T * Hq;
  const int64_t group = 256;
  const MTLSize grid_size = MTLSizeMake((threads + group - 1) / group, 1, 1);
  const MTLSize threadgroup_size = MTLSizeMake(group, 1, 1);

  at::mps::MPSStream *stream = at::mps::getCurrentMPSStream();
  TORCH_CHECK(stream, "failed to get current MPS stream");
  // Nothing in this block may throw: an exception escaping dispatch_sync
  // terminates the process.
  dispatch_sync(stream->queue(), ^{
    id<MTLComputeCommandEncoder> encoder = stream->commandEncoder();
    [encoder setComputePipelineState:pipeline];
    setTensor(encoder, q, 0);
    setTensor(encoder, k, 1);
    setTensor(encoder, v, 2);
    setTensor(encoder, out, 3);
    setTensor(encoder, segments, 4);
    setTensor(encoder, positions, 5);
    [encoder setBytes:&T32 length:sizeof(int32_t) atIndex:6];
    [encoder setBytes:&Hq32 length:sizeof(int32_t) atIndex:7];
    [encoder setBytes:&Hkv32 length:sizeof(int32_t) atIndex:8];
    [encoder setBytes:&D32 length:sizeof(int32_t) atIndex:9];
    [encoder setBytes:&S32 length:sizeof(int32_t) atIndex:10];
    [encoder setBytes:&scale_f length:sizeof(float) atIndex:11];
    [encoder setBytes:&softcap_f length:sizeof(float) atIndex:12];
    [encoder setBytes:&window_i length:sizeof(int32_t) atIndex:13];
    [encoder dispatchThreadgroups:grid_size
            threadsPerThreadgroup:threadgroup_size];
    stream->synchronize(at::mps::SyncType::COMMIT);
  });
  return out;
}

// Standard torch-extension module binding (the kernel-builder registration
// layer in K5 loads this extension; a TORCH_LIBRARY schema can be added there
// without changing the host code above).
#ifndef METAL_KERNEL
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("shared_prefix_attn", &shared_prefix_attn,
        "Native Metal shared-prefix attention (contract C5): q (T,Hq,D), "
        "k/v (T,Hkv,D) on the single contiguous T axis, segments (S,3) int32, "
        "positions (T,) int32, scale, optional softcap/window -> (T,Hq,D)",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("segments"),
        py::arg("positions"), py::arg("scale"), py::arg("softcap") = py::none(),
        py::arg("window") = py::none());
}

#endif
