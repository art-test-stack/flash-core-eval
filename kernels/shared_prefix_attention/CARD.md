---
library_name: kernels
license: mit
tags:
- kernels
- attention
- flash-attention
- shared-prefix
- cuda
---

# Shared-prefix attention

A forward attention kernel over contiguous unique Q/K/V with independent prefix roots and causal answer branches. The implementation supplies its own CuTe branch-visibility predicate and block-sparse tile construction. Separately installed FlashAttention primitives provide matrix multiplication, online softmax and sparse execution. The standalone kernel needs no `flash_core_eval` installation.

**Publication is on hold.** The staged v1-rc1 artifact predates the ownership fix and the two public interfaces below. The H100 results and `QUALIFICATION.json` cover the earlier payload. This source requires a new build, verified hashes and fresh H100 qualification before release.

## Supported configuration

The release hardware qualification covers NVIDIA H100 SM90, BF16, D=128, MHA and GQA with query heads divisible by KV heads. The tested stack is Torch 2.11.0 + CUDA 12.8, CPython 3.12, `kernels==0.14.0`, `kernels-data==0.14.0`, `flash-attn-4==4.0.0b30`, `quack-kernels==0.6.4` and `nvidia-cutlass-dsl==4.6.2` with its matching library wheels. The current source pins b45 in `requirements.txt` and awaits new hardware qualification.

FP32, backward execution and other GPU architectures are outside qualification. D=64 has development evidence and awaits release-artifact verification. FP16 is accepted by the current implementation but has no release qualification claim. First execution invokes CuTe JIT compilation. Separate first-use compilation and warm execution in measurements.

## Tensor and metadata contract

The signatures follow FlashAttention conventions for self-attention. Both require explicit shared-prefix metadata and return one tensor with Q's shape and token order.

```python
shared_prefix_attn_func(q, k, v, *, segments, positions,
                        softmax_scale=None, softcap=0.0, window_size=(None, None))
shared_prefix_attn_varlen_func(q, k, v, cu_seqlens, *, segments, positions,
                               softmax_scale=None, softcap=0.0, window_size=(None, None),
                               native_varlen=False)
```

| Interface | Q | K and V | Host positions | Independent boundaries |
| --- | --- | --- | --- | --- |
| Fixed | `[B,T,Hq,D]` | `[B,T,Hkv,D]` | `[B,T]` | B rows of T real tokens each, no implicit padding |
| Varlen | `[T_total,Hq,D]` | `[T_total,Hkv,D]` | `[T_total]` | Contiguous host int32 `cu_seqlens[B+1]`, nondecreasing from 0 to T_total |

Use contiguous CUDA Q/K/V on one device with the same dtype. D is the head width. Hq must be divisible by Hkv. For H heads the fixed strides are `(T*H*D,H*D,D,1)` and the compact strides are `(H*D,D,1)`. Supply 16-byte aligned storage for upstream FA4. The caller handles cropping, head transforms and RoPE. Use varlen for unequal row lengths.

- One global host integer table `segments[S,4]` partitions the flattened tokens in order. Each row is `[start, end, prefix_len, root_segment]` with an exclusive end. Roots use `0, -1`. A branch gives the length and zero-based table index of an earlier independent root. Multiple trees may share a row. Neither a segment nor a root link can cross a row or cumulative boundary.
- Host integer positions are logical model positions in `[0, 2**30)`. A query sees only its own segment and its declared root, with key position ≤ query position. Siblings and other trees are invisible. `(None, None)` keeps all such keys. `(left, 0)` includes distance `left` and maps to the compact API's exclusive `window=left+1`, with `0 <= left < 2**30-1`. The scale defaults to `D**-0.5`. Zero disables softcapping.
- By default both shapes use one sparse `flash_attn_func` call per nonempty layer. Fixed inputs flatten by view with `T_total=B*T`. FA4 sees `[1,T_total,H,D]` views and schedules query tiles and heads in parallel without KV replication. The result is restored by view. The evaluator packs multiple questions into one model row. Neither the question count nor public B determines the physical FA4 batch, which is one. The default varlen path uses offsets for validation only.
- Set `native_varlen=True` on the varlen function or binder for one `flash_attn_varlen_func` call per layer on contiguous BF16 tensors on SM90 with `flash-attn-4==4.0.0b45`. FA4 selects the sparse tile shape from the head dimension. Each interval must contain one nonempty root immediately followed by all its branches. Use four-column host segments. Binding derives offsets and uses the same vector for Q and KV. The public function enables sparse scheduling. The binder supports mask-only execution with `sparse=False`. Unsupported requests raise an error.

For repeated layers use `op = kernel.bind_shared_prefix_attn(segments, flat_positions, device=q.device, sparse=True)`, then `op(q, k, v, scale=None, softcap=None, window=None)` on compact 3D inputs. Binding owns a private layout snapshot, uploads token metadata once and prepares schedules lazily per `(D, window)`. Reuse requires no device readback. Rebind for changed layout, positions or device.

Direct calls, including `shared_prefix_attn_fa4_sparse` (alias `shared_prefix_attention`) and mask-only `shared_prefix_attn_fa4`, derive fresh metadata and reject raw metadata arguments. Diagnostic builders return independent tensors. The compact entries and binder still accept the legacy three-column single-root layout.

## Visibility check

Load a local build of this source. This example compares two unequal trees against a CPU reference made from four explicit causal paths. Only the reference builds a dense mask.

```python
from pathlib import Path
import torch
from kernels import get_local_kernel

kernel = get_local_kernel(Path("artifacts/shared-prefix-attention"))
segments = torch.tensor([
    [0, 3, 0, -1], [3, 5, 3, 0], [5, 8, 3, 0],
    [8, 12, 0, -1], [12, 15, 4, 3], [15, 17, 4, 3],
], dtype=torch.int64)
positions = torch.tensor([0, 1, 2, 3, 4, 3, 4, 5,
                          0, 1, 2, 3, 4, 5, 6, 4, 5])
cu = torch.tensor([0, 8, 17], dtype=torch.int32)
g = torch.Generator().manual_seed(7)
q, k = (torch.randn(17, 2, 128, generator=g).bfloat16() for _ in range(2))
# Each token and head has a distinct value in every channel.
v = (torch.arange(34).view(17, 2, 1) / 32).expand_as(q).bfloat16().contiguous()
visible = torch.zeros(17, 17, dtype=torch.bool)
for path in ([0, 1, 2, 3, 4], [0, 1, 2, 5, 6, 7],
             [8, 9, 10, 11, 12, 13, 14], [8, 9, 10, 11, 15, 16]):
    for i, t in enumerate(path):
        visible[t, path[:i+1]] = True
expected = torch.nn.functional.scaled_dot_product_attention(
    *(x.float().transpose(0, 1) for x in (q, k, v)), attn_mask=visible,
).transpose(0, 1)
with torch.inference_mode():
    output = kernel.shared_prefix_attn_varlen_func(
        q.cuda(), k.cuda(), v.cuda(), cu, segments=segments, positions=positions,
    )
torch.testing.assert_close(output.cpu().float(), expected, atol=0.005, rtol=0.005)
```

After an authorized release, use `get_kernel("{{ repo_id }}", revision=published_sha, trust_remote_code=True)` with its verified full commit. Loader 0.14.0 requires explicit trust for this namespace.

## Installed evaluator and tensor parallelism

Install `flash-core-eval` independently, set `CORE_EVAL_LOCAL_KERNELS` to the artifact root and request `strategy="packed-multi"`, `attention_backend="fa4-sparse"`, `scoring="exact"`, `strict=True`. Set context, expanded-row and aggregate physical-token budgets explicitly for the workload.

TP callers provide rank-local Q/K/V heads with identical layout metadata across the group. Actual H100 qualification covered local query/KV head counts 10/2, 28/4 and 14/2. Model projection sharding, NCCL communication, vocabulary normalization and aggregation remain the caller's responsibility. The evaluated models used replicated output heads. The kernel itself performs no cross-rank collectives.

## Earlier H100 measurements and numerical behavior

These synchronized warm comparisons used the same 59 real four-option, high-sharing CORE questions, BF16 trained checkpoints, context 2,048 and Q=4 complete questions per forward. The TP cases used 15 transformer forwards per arm. Correctness audits and GPU profiling ran outside five measured repetitions.

| Configuration | Native SDPA | Shared FA4 | Speedup | Shared subset CORE drift |
| --- | ---: | ---: | ---: | ---: |
| Nanbeige 3B, one H100 | 3.137 s | 1.636 s | 1.92× | 0 pp |
| Nanbeige 3B, two data replicas | 1.699 s | 1.103 s | 1.54× | 0 pp |
| Nanbeige 33B, TP2 | 9.831 s | 2.839 s | 3.46× | −3.556 pp |
| Nanbeige 33B, TP4 | 6.857 s | 2.609 s | 2.63× | 0 pp, one winner change |

Captured D=128 MHA and GQA attention had maximum absolute error 0.00390625 versus an independent Torch reference. An unrelated-root perturbation left all 528 positions without visibility to that root unchanged. All measured comparisons passed structural checks and produced finite scores. The TP2 shared 33B point exceeded the agreed 2 pp CORE drift budget. Zero aggregate CORE drift can coexist with individual winner changes.

The main speedup comes from eliminating repeated transformer work, including MLPs and projections. Sparse metadata and launch costs can make native attention preferable at small or low-sharing geometries. These subset results establish neither full CORE accuracy nor performance outside tested architectures and layouts.

## Licenses and reproduction

The custom source uses MIT. See the accompanying LICENSE. FlashAttention is BSD-3-Clause, Quack Apache-2.0 and NVIDIA CuTe DSL has separate NVIDIA terms. Their independently installed distributions retain the corresponding licenses. Upstream wheels, model weights, prepared dataset content and private logs are excluded from this release. The source project's `NOTICE.md`, `QUALIFICATION.json` and `RELEASE.md` record the pinned sources, source hashes and release procedure.
