#pragma once

#include <torch/torch.h>

// Native Metal shared-prefix attention, contract C5 (TODO §9 K4a).  The
// implementation lives in the kernel sources (metal/metal_attn.mm +
// metal/shared_prefix_attn.metal); this declaration is the host entry point
// registered by torch_binding.cpp, following the upstream
// kernels-community @ 4003e9f metal-flash-sdpa torch_binding.h pattern.
//
// Semantics are identical to flash_core_eval.attention.shared_prefix_attn and to the
// dev binding in metal/metal_attn.py: q (T, Hq, D), k/v (T, Hkv, D) on the
// single contiguous unique T axis, segments (S, 3) int32 [start, end,
// prefix_len), positions (T,) int32 branch-local logical positions; native
// scale / softcap / sliding window / GQA; output (T, Hq, D) in query order.
torch::Tensor shared_prefix_attn(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor segments,
    torch::Tensor positions,
    double scale,
    c10::optional<double> softcap,
    c10::optional<int64_t> window);
