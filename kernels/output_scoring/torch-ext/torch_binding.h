#pragma once

#include <torch/torch.h>

#include <string>
#include <tuple>

// Output-scoring ops (S2a + S2b, contract C4/C6).  Implementations live in the
// kernel source cuda/candidate_scores.cu; these declarations are the host entry
// points registered by torch_binding.cpp, following the upstream
// kernels-community @ 4003e9f relu torch_binding.h pattern.
//
// candidate_scores: one launch over all (state, target) pairs -> (logits (E,)
//   in output_dtype, err (1,) int32; err[0] != 0 signals an out-of-bounds pair).
// state_lse: one streamed full trimmed-vocab online LSE per row of hidden ->
//   lse (S,) in output_dtype.
// state_argmax: streamed native LM argmax per row of hidden (first index wins
//   exact ties) -> argmax (S,) int64.
//
// hidden (U, d) / weight (V_pad, d) CUDA floating contiguous; bias (V_pad,) or
// nullopt; valid_vocab in [1, V_pad]; softcap <= 0 disables; compute_dtype /
// output_dtype are dtype names ("float32"/"float64"/"half"/"bfloat16").
std::tuple<torch::Tensor, torch::Tensor> candidate_scores(
    torch::Tensor hidden,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias,
    torch::Tensor states,
    torch::Tensor targets,
    int64_t valid_vocab,
    double softcap,
    const std::string& compute_dtype,
    const std::string& output_dtype);

torch::Tensor state_lse(
    torch::Tensor hidden,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias,
    int64_t valid_vocab,
    double softcap,
    const std::string& compute_dtype,
    const std::string& output_dtype);

torch::Tensor state_argmax(
    torch::Tensor hidden,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias,
    int64_t valid_vocab,
    double softcap,
    const std::string& compute_dtype,
    const std::string& output_dtype);
