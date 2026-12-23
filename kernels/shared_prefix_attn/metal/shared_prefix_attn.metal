// Native Metal kernel for the shared-prefix attention op (contract C5, TODO K4a).
//
// Operates directly on the original contiguous unique Q/K/V on the single T
// axis: q is (T, Hq, D), k/v are (T, Hkv, D), row-major (t, h, d) — exactly the
// C5 layout, no batch dim, no page/gather conversion, no dense mask.  Branch
// metadata is the compact (S, 3) int32 segment table [start, end, prefix_len)
// plus per-token int32 logical positions.
//
// Visibility (identical to the L1 Torch oracle in src/flash_core_eval/attention.py):
// query t in segment s with prefix_len pl sees key kk iff
//   (kk < pl  OR  kk in [start_s, end_s))          // root-to-branch path
//   AND pos[kk] <= pos[t]                          // logical causal
//   AND (window < 0 OR pos[t] - pos[kk] < window)  // logical sliding window
// The kernel visits only those two key ranges per query (shared prefix +
// own segment), skipping sibling/other-question keys entirely, and runs an
// online (streaming) softmax over them in fp32 accumulators.
//
// Semantics preserved: native scale (applied to the raw dot product), softcap
// applied to the scaled scores BEFORE softmax (softcap * tanh(s / softcap)),
// GQA head mapping kv = h / (Hq / Hkv), output (T, Hq, D) in query order.
//
// v1 uses plain FMA dot products (one thread per (query token, head)); simdgroup
// MMA / Steel MMA is the declared follow-up.  Supported dtypes: fp32, fp16,
// bf16; head dim is a runtime parameter bounded by MAX_HEAD_DIM (the host
// rejects D > MAX_HEAD_DIM with a clear error).

#include <metal_stdlib>
using namespace metal;

constant int MAX_HEAD_DIM = 256;

// One thread computes one full output row (t, h) with online softmax over its
// visible key ranges only: the shared prefix [0, pl) and its own segment
// [qs, qe).  All accumulation is fp32 regardless of the storage dtype.
template <typename ElT>
void sp_attn_row(
    device const ElT* q,
    device const ElT* k,
    device const ElT* v,
    device ElT* out,
    device const int* segments,
    device const int* positions,
    int t,
    int h,
    int T,
    int Hq,
    int Hkv,
    int D,
    int S,
    float scale,
    float softcap,  // <= 0 disables softcap
    int window) {  // < 0 disables the sliding window
  const int g = Hq / Hkv;
  const int kv = h / g;  // GQA head mapping

  // locate the query's own segment [qs, qe) and its shared prefix length pl
  int qs = 0, qe = 0, pl = 0;
  for (int s = 0; s < S; ++s) {
    const int a = segments[3 * s + 0];
    const int b = segments[3 * s + 1];
    const int p = segments[3 * s + 2];
    if (t >= a && t < b) {
      qs = a;
      qe = b;
      pl = p;
      break;
    }
  }

  const int pq = positions[t];
  device const ElT* qrow = q + (size_t)((t * Hq + h) * D);
  device const ElT* kbase = k + (size_t)(kv * D);
  device const ElT* vbase = v + (size_t)(kv * D);

  float m = -INFINITY;
  float l = 0.0f;
  float acc[MAX_HEAD_DIM];
  for (int d = 0; d < D; ++d) acc[d] = 0.0f;

  // key ranges: shared prefix [0, pl), then own segment [qs, qe)
  for (int r = 0; r < 2; ++r) {
    const int lo = (r == 0) ? 0 : qs;
    const int hi = (r == 0) ? pl : qe;
    for (int kk = lo; kk < hi; ++kk) {
      const int pk = positions[kk];
      if (pk > pq) continue;                          // logical causal
      if (window >= 0 && (pq - pk) >= window) continue;  // logical window
      device const ElT* krow = kbase + (size_t)(kk * Hkv) * D;
      device const ElT* vrow = vbase + (size_t)(kk * Hkv) * D;
      float s = 0.0f;
      for (int d = 0; d < D; ++d) s += float(qrow[d]) * float(krow[d]);
      s *= scale;
      if (softcap > 0.0f) s = softcap * tanh(s / softcap);  // softcap before softmax
      if (s > m) {
        const float p = exp(m - s);  // exp(-inf) == 0 on the first key
        l *= p;
        for (int d = 0; d < D; ++d) acc[d] *= p;
        m = s;
      }
      const float p = exp(s - m);
      l += p;
      for (int d = 0; d < D; ++d) acc[d] += p * float(vrow[d]);
    }
  }

  device ElT* orow = out + (size_t)((t * Hq + h) * D);
  if (l > 0.0f) {
    for (int d = 0; d < D; ++d) orow[d] = ElT(acc[d] / l);
  } else {
    for (int d = 0; d < D; ++d) orow[d] = ElT(0.0f);
  }
}

#define SP_ATTN_KERNEL(KERNEL_NAME, ElT)                                             \
  kernel void KERNEL_NAME(                                                           \
      device const ElT* q [[buffer(0)]],                                             \
      device const ElT* k [[buffer(1)]],                                             \
      device const ElT* v [[buffer(2)]],                                             \
      device ElT* out [[buffer(3)]],                                                 \
      device const int* segments [[buffer(4)]], /* (S, 3) int32 [start,end,prefix) */ \
      device const int* positions [[buffer(5)]], /* (T,) int32 logical positions */   \
      constant int& T [[buffer(6)]],                                                 \
      constant int& Hq [[buffer(7)]],                                                \
      constant int& Hkv [[buffer(8)]],                                               \
      constant int& D [[buffer(9)]],                                                 \
      constant int& S [[buffer(10)]],                                                \
      constant float& scale [[buffer(11)]],                                          \
      constant float& softcap [[buffer(12)]], /* <= 0 means disabled */              \
      constant int& window [[buffer(13)]],   /* < 0 means disabled */                 \
      uint tid [[thread_position_in_grid]]) {                                        \
    if (tid >= (uint)(T * Hq)) return;                                               \
    sp_attn_row<ElT>(q, k, v, out, segments, positions, (int)(tid / Hq),            \
                     (int)(tid % Hq), T, Hq, Hkv, D, S, scale, softcap, window);        \
  }

SP_ATTN_KERNEL(sp_attn_f32, float)
SP_ATTN_KERNEL(sp_attn_f16, half)
SP_ATTN_KERNEL(sp_attn_bf16, bfloat)
