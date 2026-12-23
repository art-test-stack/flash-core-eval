// Torch-op registration for the shared-prefix-attn kernel, following the
// upstream kernels-community @ 4003e9f pattern (relu/torch-ext/torch_binding.cpp,
// metal-flash-sdpa/torch-ext/torch_binding.cpp): `registration.h` is generated
// by kernel-builder itself; TORCH_LIBRARY_EXPAND registers under
// TORCH_EXTENSION_NAME so multiple kernel versions can be loaded in one process.
//
// NOTE (build-time reconciliation, backend owner K4a): metal/metal_attn.mm
// currently carries its own PYBIND11_MODULE(TORCH_EXTENSION_NAME, ...) block.
// When kernel-builder compiles [torch] src together with the [kernel.*] src into
// one extension, that block must be removed/guarded so only the TORCH_LIBRARY
// registration below remains (host function shared_prefix_attn stays unchanged).

#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def(
      "shared_prefix_attn(Tensor q, Tensor k, Tensor v, Tensor segments, Tensor positions, float scale, float? softcap=None, int? window=None) -> Tensor");
#if defined(METAL_KERNEL)
  ops.impl("shared_prefix_attn", torch::kMPS, &shared_prefix_attn);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
