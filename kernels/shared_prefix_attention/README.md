# Shared-prefix attention

A forward attention kernel for independent branched sequences on NVIDIA H100. Each question stores its prompt once and its answer branches once in contiguous unique Q/K/V. All roots and branches participate in one attention invocation. This supports teacher-forced scoring of known continuations, including multiple questions with different prompt and answer lengths in one model call.

The implementation contributes a CuTe branch-visibility predicate and a compact block-sparse tile schedule. It classifies tiles as fully visible, partly visible or omitted. FlashAttention supplies the matrix multiplication, online softmax and sparse tile traversal. The upstream implementation is a separately installed dependency. The kernel imports no evaluator code.

## Release status and requirements

**Standalone Hub publication is on hold.** The Flash CORE Eval wheel packages the Python implementation directly. The staged v1-rc1 artifact predates the ownership fix and the two public interfaces below. The H100 results and `QUALIFICATION.json` cover the earlier payload. This source requires a new build, verified hashes and fresh H100 qualification before release. [Earlier hashes](QUALIFICATION.json) · [Release procedure](RELEASE.md)

| Item | Hardware-qualified configuration |
| --- | --- |
| GPU | NVIDIA H100 SM90, capability 9.0 |
| Execution | Forward-only BF16, head dimension 128 |
| Software | Torch 2.11.0, CUDA 12.8, CPython 3.12 |
| Loader | `kernels==0.14.0`, `kernels-data==0.14.0` |
| Attention prerequisites | FlashAttention 4.0.0b30, Quack 0.6.4, CUTLASS DSL 4.6.2 |
| Heads | MHA and GQA with query heads divisible by KV heads |
| TP local Q/KV heads | 10/2, 28/4 and 14/2 |

Head dimension 64 has development evidence and awaits qualification with the release artifact. FP16 is accepted by the current upstream-facing code but is outside this BF16 release qualification. FP32, other GPU architectures, backward execution and untested dependency versions have no release claim.

Install into an isolated Linux environment with a compatible CUDA driver.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r kernels/shared_prefix_attention/requirements.txt
```

The HF dependency catalog declares the CuTe DSL import in `build.toml`. FlashAttention's internal masking and sparse metadata APIs require the explicit pinned wheels in `requirements.txt`. Official `kernel-depends` exists, but the stock `kernels-community/flash-attn4` export does not supply this implementation's required private imports through a stable dependency contract. Install these dependencies separately. The first call compiles CuTe code with the JIT.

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

After an authorized Hub upload, load the recorded immutable revision through `kernels.get_kernel`. The qualified loader 0.14.0 requires explicit trust for this personal namespace. Its list form falls back to the trusted-publisher check. Use the fixed repository ID and verified immutable revision with `trust_remote_code=True`. Newer loader versions document repository allowlists but require their own compatibility check.

```python
from kernels import get_kernel

repo = "ai-testack/shared-prefix-attention"
kernel = get_kernel(repo, revision=published_sha, trust_remote_code=True)
```

`published_sha` must be the recorded full commit returned by publication. No public revision exists for this candidate yet.

## Evaluator and tensor parallelism

The standalone kernel has no evaluator dependency.

The evaluator remains an independent installation. Point `CORE_EVAL_LOCAL_KERNELS` to an artifact supporting native varlen on SM90. The evaluator selects the multi-root layout automatically for compatible BF16 models.

```python
import os
from flash_core_eval import FlashCoreEval, ModelAdapter

os.environ["CORE_EVAL_LOCAL_KERNELS"] = "artifacts/shared-prefix-attention"
adapter = ModelAdapter(model, tokenizer, attention="standard", project="head")
evaluator = FlashCoreEval(adapter, device="cuda", batch_size=64, max_seq_len=2048)
evaluator.prepare_eval(
    prepared, scoring="exact", max_rows=64, max_batch_tokens=8192,
)
result = evaluator.evaluate()
```

The kernel operates on each TP rank's local heads. Model projection sharding, NCCL collectives and final question aggregation belong to the caller. All ranks in a TP group use the same token and segment order. Each question contributes once to global scoring. The evaluated TP implementation replicated embeddings and the vocabulary head while sharding trunk projections. A sharded vocabulary head requires its own correct global normalization and argmax implementation.

The [native varlen design](gpu_parity_plan.md) describes the separate scheduler. The integrated path still needs artifact and GPU qualification.

## Earlier H100 measurements

These warm Q=4 comparisons used the same 59 real high-sharing CORE questions and four complete questions per forward. The native arm processes expanded option sequences. Both TP arms executed 15 transformer forwards. Times include initialized evaluation through result collection. Five measured repetitions per arm followed warmup, with auditing and profiling outside timing.

| Trained checkpoint and GPUs | Native | Shared FA4 | Speedup | Shared subset CORE drift |
| --- | ---: | ---: | ---: | ---: |
| Nanbeige 3B, one H100 | 3.137 s | 1.636 s | 1.92× | 0 pp |
| Nanbeige 3B, DP2 | 1.699 s | 1.103 s | 1.54× | 0 pp |
| Nanbeige 33B, TP2 | 9.831 s | 2.839 s | 3.46× | −3.556 pp |
| Nanbeige 33B, TP4 | 6.857 s | 2.609 s | 2.63× | 0 pp, one winner change |

The D=128 captured GQA and MHA outputs differed by at most 0.00390625 from an independent Torch reference. An unrelated-root perturbation left all 528 positions without visibility to that root unchanged. The distributed runs used the byte-identical Python payload identified in `QUALIFICATION.json`. Finite NLL and decision differences remain measured tradeoffs. Zero aggregate CORE drift can coexist with changed winners. The 33B TP2 shared point exceeded the study's maximum 2 pp drift budget.

The principal savings came from computing fewer transformer positions, including MLPs and projections. Sparse kernel launch overhead can make ordinary native attention faster on small or low-sharing workloads. These results establish performance for the measured subsets and geometries.

## Attribution

This project's source uses [MIT](../../LICENSE). FlashAttention is separately licensed BSD-3-Clause, Quack Apache-2.0, and NVIDIA CuTe DSL has separate NVIDIA license terms. Install prerequisites from their distributions with their license files. [Upstream sources and license references](NOTICE.md)
