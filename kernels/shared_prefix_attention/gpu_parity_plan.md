# Native root-separated FA4 experiment

**Design only.** Both public interfaces in [README.md](README.md) keep one compact fixed-length FA4 invocation. The proposed experiment changes only the sequence boundaries and sparse schedule for complete, contiguous question trees. The existing stock varlen comparator in `benchmarks/run.py` has different sharing semantics.

## Pinned forward contract

Checked the retained `flash-attn-4==4.0.0b30` wheel. Source references below are relative to `flash_attn/cute/`. Limit the first experiment to SM90 BF16 D=128, 128×128 tiles, one Q stage and one split.

1. At bind time derive R nonempty contiguous tree lengths `L_i`, each counting its root once plus all its branches. Keep interleaved trees on the existing path. Preserve global segment IDs and four-column root links. Prepare a single CUDA int32 cumulative token array `C=[0,L_0,...,sum(L_i)]` from host lengths. The public row offsets may group multiple trees, so derive C from the layout.
2. Call `flash_attn_varlen_func(q, k, v, cu_seqlens_q=C, cu_seqlens_k=C, max_seqlen_q=max_L, max_seqlen_k=max_L, num_splits=1, pack_gqa=None, causal=False, mask_mod=branch_mask_mod, block_sparse_tensors=blocks, ...)` once per layer on the original 3D tensors. Use keywords because `qv` is fourth. Retain the current scale, optional score modifier, aux tensors and window scalar. Preserve output order. See `interface.py:871–908,3245–3284,3437–3468`.
3. Classify real pairs independently per tree using the existing logical predicate. For each partial and full list supply int32 counts `[1,sum M_i]` and indices `[1,sum M_i*N_i]` with `M_i=N_i=ceil(L_i/128)`. The singleton head axis broadcasts for packed GQA. Use `block_size=(128,128)` with no subtiles. Build once on CPU per bound configuration and upload together, avoiding the sizing helper's GPU `.item()` calls. See `block_sparsity.py:558–625` and `compute_block_sparsity.py:389–426`.
4. Store two CUDA int32 prefix sums of length R+1, including their final totals. `cu_total_m_blocks` accumulates **unpacked** M_i. `cu_block_idx_offsets` accumulates **allocated** M_i×N_i, including unused slots. For packed local Q tile p and `G=Hq/Hkv`, both producer and consumer use `m=p//G`. Read count at `cu_total_m_blocks[i]+m` and ascending local K indices starting at `cu_block_idx_offsets[i]+m*N_i`. Only the count entries are live. Scheduler prefix sums over packed work are separate. See `block_sparse_utils.py:25–56,255–265,306,462` and `seqlen_info.py:84–130`. SM90 uses the default 128-wide K tile in this sequence info path. Recheck other head widths separately.
5. The callback receives sequence-relative token indices. FA4 already divides packed Q rows by G and recovers the query head from the remainder. The existing mask adds `offset_q` and `offset_k` exactly once and clamps padded reads within each sequence. Retain upstream tail masking, sibling isolation, logical causality and window checks. Use explicit root links because the legacy prefix comparison assumes origin zero. See `mask.py:242–282` and `flash_fwd_sm90.py:552–578`.

For lengths [61,52,80,396], the token offsets are [0,61,113,193,589], count offsets [0,1,2,3,7] and index offsets [0,1,2,3,19]. At G=5 the fourth tree's local tile p=6 reads count 4 and starts at slot 7.

## Retained CORE geometries

CPU accounting only. For each Q=4 rank-zero `tp-study-5ebb3161` audit, group the 59 questions by recorded batch and row order across 15 forwards. Cap the common token prefix at the shortest predictor end (`score_end-1`), then count each remaining branch to its predictor end. Reconstructed widths and root counts matched forward records. Both schedules covered the same logical pairs. The packed grid and both index shapes matched all 480 retained 3B and 780 TP2 33B launches. TP4 counts use its recorded geometry without a corresponding trace check.

Values are **packed → proposed**, summed across 15 batches for one layer. Visits, valid Q tiles and Q tails are per KV head. Grid counts include all local KV heads on one rank. Tails count unused lanes in rounded capacities, independent of how often K tiles are loaded.

| Local Q/KV heads | Unique tokens | Q×K tile visits (partial subset) | Valid Q tiles | Unused packed Q lanes | Unused K lanes | Grid blocks launched (valid proposed) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3B 20/4 | 28,980 | 4,591 → 3,891 (2,612 → 1,196) | 1,139 → 1,160 | 892 → 3,580 | 1,228 → 4,172 | 4,556 → 4,724 (4,640) |
| 33B TP2 28/4 | 28,977 | 6,409 → 5,416 (3,649 → 1,666) | 1,591 → 1,615 | 809 → 3,881 | 1,231 → 4,175 | 6,364 → 6,540 (6,460) |
| 33B TP4 14/2 | 28,977 | 6,409 → 5,416 (3,649 → 1,666) | 1,591 → 1,615 | 809 → 3,881 | 1,231 → 4,175 | 3,182 → 3,270 (3,230) |

- Sum both list counts for every valid packed tile p at row `p//G`, restarting p at each native boundary. Valid Q tiles change from `ceil(G*T_total/128)` to `sum ceil(G*L_i/128)`. Logical pairs times G divided by visited tile area rise from 68.9% to 81.3% at G=5 and 69.1% to 81.7% at G=7.
- SM90 changes from grid `(ceil(G*T_total/128), Hkv, 1)` to `(floor((G*T_total+127*R)/128)*Hkv, 1, 1)`. Excess blocks exit after decoding. The 589-token 3B example changes from (24,4,1) to (104,1,1). Above 256 sequences upstream can compute additional lookup metadata. See `flash_fwd_sm90.py:317–350`, `tile_scheduler.py:974–990,1288–1305` and `interface.py:76,1037–1075`.
- Schedule bytes per batch change from `4*M*(2+E_partial+E_full)` (global M and maximum list widths, each at least one) to `4*(2*sum M_i+2*sum(M_i*N_i)+3*(R+1))` including C once. Across each cohort this gives 12,384 → 15,144 bytes, peak 2,508 → 2,668. Both also use `16*T_total` bytes for four aux vectors. Excludes allocator overhead, JIT workspace and transient host tables.

Tree separation reduces visits in 14 of 15 batches (15.2–15.5% overall) and converts more interactions to full tiles. For [14,11,12,12] it raises visits from 2 to 4 at G=5. Tail waste, grid decoding, load imbalance and rectangular index storage can offset lower mask and memory traffic. No GPU gain has been measured.

Keep compact execution as the default. Before considering a switch, verify both lists and offsets on uneven and tail-heavy trees, then qualify actual H100 outputs against independent path attention and compact FA4 for MHA, packed GQA, windows, softcap and isolation perturbations. Check output order, launch counts, binding cost, memory and warm end-to-end behavior separately from first-use JIT.

---

> Historical K1 design and preparation record. Current multi-root execution, pins, artifact qualification and publication requirements are in [README.md](README.md), [QUALIFICATION.json](QUALIFICATION.json) and [RELEASE.md](RELEASE.md). The status below records the original CPU-only task.

# K1 — prepared GPU parity plan (PREPARED, NOT EXECUTED in this task)

Status: **PREPARED — not executed**. This task ran on a CPU-only laptop; no CUDA
execution was performed or authorized. Everything below that requires hardware
is marked `pending GPU`.

## Upstream versions

The [upstream references](NOTICE.md) identify the stock Hugging Face kernel and its vendored FlashAttention source (version `4.0.0.beta30`).

The DSL is **JIT** (CuTe DSL; `nvidia-cutlass-dsl==4.2.0` per the pinned
`flash_attn/cute/interface.py` header). There is no AOT artifact: first-call JIT
compile time must be recorded separately from warm execution in any later timing.

## Verified source capability (pinned source, read at the commits above)

- `flash_attn/cute/mask.py::call_mask_mod` — user `mask_mod` is invoked as
  `mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors)` (plus trailing
  `aux_scalars` when provided) and its Boolean result maps to
  `acc_S = acc_S if cond else -inf` per element. Scalar per-element on SM90
  (`mask_vec_size > 1` is rejected on Sm80/90/120 in `flash_fwd.py`).
- `flash_attn/cute/interface.py::_resolve_causal_local_window` — setting
  `mask_mod` forces `causal=False, local=False`; the mod must encode logical
  causal + window itself. We pass `causal=False` and no `window_size`.
- `flash_attn/cute/interface.py::_flash_attn_fwd` — `pack_gqa=None` →
  `qhead_per_kvhead > 1` (GQA native, no K/V expansion); `softcap` handled via
  `utils.create_softcap_scoremod` = `softcap * tanh(score / softcap)` applied to
  the pre-mask score (same order as the L1 oracle: scale → softcap → mask →
  softmax); arch 9.x supported; `softmax_scale=None` defaults to `1/sqrt(D)`.
- `flash_attn/cute/utils.py::compute_fastdiv_mods` +
  `flash_attn/cute/pack_gqa.py::pack_gqa_layout` — with `aux_tensors` present,
  `q_idx`/`kv_idx` passed to `mask_mod` are wrapped to **token indices**
  (PackGQA folds `qhead_per_kvhead` into the seqlen mode; divmod by seqlen).
  For our single packed sequence (b=1, no cu_seqlens) they are physical indices
  in `[0, T)`.
- `tests/cute/mask_mod_definitions.py` (same pin) — aux indexing idiom
  `aux[batch[0], head[0], m_idx[0]]`, clamped reads `read_aux_clamped` via
  `seqlen_info.offset_q/offset_k/seqlen_q/seqlen_k` for padded tile lanes;
  `tests/cute/test_mask_mod.py::scalar_limit_mask` — `aux_scalars` idiom
  `cutlass.Int32(aux_scalars[0])`.

## Chosen packing

**Single packed sequence + branch-id aux tensors**: pinned `flash_attn_func`
with batch size 1 over the original contiguous unique `(T, H, D)` Q/K/V
(`unsqueeze(0)` view — no copy, no expansion, no pages), `mask_mod=branch_mask_mod`,
`aux_tensors=[seg_id, seg_prefix_len, positions]` (3 × `T` int32, built once per
batch by `build_metadata`), `aux_scalars=(window,)`. The alternative (per-question
varlen via `flash_attn_varlen_func` + `cu_seqlens`) was verified expressible too,
but either duplicates the shared prefix K/V per branch (forbidden) or still needs
per-segment aux inside each question sequence; the single packed sequence matches
the C5 single contiguous T axis directly. Mask-only: masked tiles still execute
(comparator); sparse scheduling is K2a/K2b, out of scope here.

## Prepared parity procedure (pending GPU — H100 / SM90)

Environment: CUDA 12.x H100 (cc 9.0), torch with CUDA, `nvidia-cutlass-dsl==4.2.0`,
pinned FA4 importable (`from flash_attn.cute.interface import flash_attn_func`
from the Hub rev above or the Dao-AILab pin).

Command (from repo root, on the H100 runner):

```bash
PYTHONPATH=src:. python -m pytest tests/test_fa4_attn.py -q
# GPU test included: -k fa4_gpu_parity_prepared ; CPU-only run skips it automatically
```

Checks in `test_fa4_gpu_parity_prepared` (all pending GPU):

1. BF16 Q/K/V `(T, H, D)` on the original packed batch (q1 3-branch + q2 + q3 rows
   from `pack_shared_prefix`), head dims **64 and 128**, **MHA** (Hq=Hkv=2) and
   **GQA** (Hq=2/Hkv=1, Hq=4/Hkv=2), explicit `scale=0.17`, `softcap` ∈ {None, 30.0},
   `window` ∈ {None, 3}; `shared_prefix_attn_fa4` vs L1 oracle
   `flash_core_eval.attention.shared_prefix_attn` (fp32 compute) with
   `atol=2e-2, rtol=2e-2` on the `(T, Hq, D)` output.
2. Sibling/cross-question perturbation on GPU: perturb V at keys masked for a
   q1-branch query → that query's FA4 output unchanged (`atol=1e-5`).
3. Record JIT compile time of the first `mask_mod` call separately from warm calls.

Also verify on GPU (source-level expectation, executable check): with `pack_gqa`
auto-on, the `q_idx` handed to `mask_mod` is the token index (source:
`compute_fastdiv_mods` + `mask.py` divmod wrap); the numeric parity above is the
executable proof.

## Explicitly unsupported / rejected here

- No dense production mask, no expanded branch K/V, no pages, no gathered copies.
- No sparse scheduling (K2b), no new MMA/softmax/scheduler.
- SM90 only for this arm (cc 9.x); no Blackwell/SM100 claims.
- bf16/fp16 Q/K/V only; head dim multiple of 8, ≤ 256; fp8 rejected (SM100-only).
- fp32/other dtypes, non-CUDA devices, missing FA4 install → explicit errors.

## K2a — sparse tile metadata (CPU-verified in this branch; GPU execution is K2b)

`sparse_tiles.py` builds the compact `BlockSparseTensorsTorch` metadata for the
same single packed sequence (b=1, `cu_seqlens=None`, fixed-length path):
`mask_block_cnt (1,1,M)` / `mask_block_idx (1,1,M,E)` int32 (partial tiles, the
kernel applies the K1 `branch_mask_mod` per element), `full_block_cnt` /
`full_block_idx` (fully visible tiles, run with `mask_mod=None`),
`block_size == (tile_m, tile_n)` (SM90: `block_size[1]==tile_n`,
`block_size[0]` a multiple of `tile_m`; tile sizes from
`interface.py::_tile_size_fwd_sm90` with causal/local forced off by `mask_mod`),
head dim 1 (broadcast; required for `pack_gqa`, so GQA needs no per-head
metadata), index lists ascending so the tail KV block gets the kernel's
`mask_seqlen` masking, `cu_total_m_blocks`/`cu_block_idx_offsets` left `None`
(varlen-only). CPU tests prove the expanded full/partial/skipped tiles equal
the L1 `build_visibility` / K1 `expand_visibility` exactly (no allowed pair
skipped, no forbidden pair admitted) across adversarial layouts, windows and
tile sizes, and that metadata is compact vs a dense mask. Cached per
(batch, tile, window) config via `SparseMetadataCache`, not per layer.

## K2b — sparse tile scheduling connected to the ACTUAL FA4 op (PREPARED, not executed)

Status: **PREPARED — not executed** (CPU-only task; no CUDA run authorized).
`sparse_attn.py` implements the sparse arm and the CPU routing/metadata tests
executed here; the three-way GPU comparison below is pending GPU.

Invocation (one call, original contiguous unique Q/K/V, batch size 1):

```python
flash_attn_func(
    q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),   # (1,T,H,D) views, no copy
    softmax_scale=scale, softcap=softcap,             # native params preserved
    causal=False, pack_gqa=None,                      # mask_mod forces causal/local off; native GQA
    mask_mod=branch_mask_mod,                         # K1 element predicate (mask-list tiles)
    aux_tensors=[seg_id, seg_prefix_len, positions],  # K1 batch metadata, built once per batch
    aux_scalars=(window_scalar(window),),             # per-layer logical window
    block_sparse_tensors=meta.as_block_sparse_tensors_torch(),  # K2a BlockSparseTensorsTorch
)
```

On SM90 the kernel runs full-list blocks with `mask_mod=None`, mask-list
blocks with `branch_mask_mod`, and skips fully masked tiles
(`block_sparse_utils.py::consume_block_sparse_loads`, `flash_fwd_sm90.py` at the
Dao-AILab pin). SM90 constraints enforced before any call
(`validate_sparse_for_invocation`): `block_size[1] == tile_n`,
`block_size[0] % tile_m == 0` (tile sizes from `interface.py::_tile_size_fwd_sm90`
with the `block_size[0]` feedback, mirrored by `sm90_fwd_tile_size`), block-sparse
head dim 1 (broadcast; required with `pack_gqa`), ascending compact lists,
varlen fields `None` on the fixed-length path. Device metadata (K1 aux tensors +
K2a sparse tensors) is built/uploaded once per `(batch, head_dim, window, device)`
via `sparse_attn.get_device_metadata` — no per-layer CPU tensor creation.
The K1 mask-only arm (`branch_mask.shared_prefix_attn_fa4`) is preserved as a
separate hypothesis sharing the same `_fa4_invoke` path with
`block_sparse_tensors=None`.

### Exact K2b commands

CPU (executed in this task, torch 2.15.0 CPU venv):

```bash
# from repo root, read-only reuse of an existing CPU venv:
PYTHONPATH=src:. <venv>/bin/python -m pytest tests/test_fa4_attn.py -q
# -> 630 passed, 2 skipped (the two PREPARED GPU tests)
# PREPARED tile metrics (executed tile counts vs theoretical allowed pairs):
PYTHONPATH=src:. <venv>/bin/python -m pytest tests/test_fa4_attn.py -q -s -k k2b_prepared
```

H100 / SM90 (pending GPU — run only when authorized):

```bash
PYTHONPATH=src:. python -m pytest tests/test_fa4_attn.py -q
# the two GPU tests now execute:
#   test_fa4_gpu_parity_prepared            (K1 mask-only vs L1 oracle)
#   test_fa4_sparse_gpu_parity_prepared     (K2b three-way: sparse vs mask-only vs L1 oracle
#                                            on the SAME Q/K/V, BF16, D in {64,128},
#                                            MHA Hq=Hkv=2 + GQA (2,1),(4,2), scale=0.17,
#                                            softcap in {None,30.0}, window in {None,3},
#                                            sibling perturbation isolation, tile metrics)
PYTHONPATH=src:. python -m pytest "tests/test_fa4_attn.py::test_fa4_sparse_gpu_parity_prepared" -q -s
# record first-call JIT compile time separately from warm calls (DSL is JIT, no AOT)
```

### PREPARED metrics (CPU-computed this task; re-print with the `-s -k k2b_prepared` command above)

Executed tile counts vs theoretical allowed pairs (exact K1/L1 predicate), e.g.
`packed-q1-3branches-plus-lm`, window=None, tile (4,4): T=14, total_tiles=16,
executed=8 (full=1, partial=7), skipped=8, allowed_pairs=55,
executed_tile_pairs=128, metadata_int32=24 vs dense_mask_entries=196. SM90 tiles
on a synthetic 16x16 independent-row layout (T=256), head_dim=64 tile (192,128):
total=4, executed=3 (partial=3), skipped=1, allowed_pairs=2176,
metadata_int32=10 vs dense 65536; head_dim=128 tile (128,128): executed=2,
skipped=2. Every allowed pair sits in an executed (full/partial) tile — exact
equality of the sparse expansion with `build_visibility` is asserted in the tests.

### K2b source-evidence basis (pins above; TODO.md §14 K0-FA4 record)

`interface.py::_flash_attn_fwd` accepts `block_sparse_tensors` together with
`mask_mod` on arch 9.x; `block_sparsity.normalize_block_sparse_config` /
`infer_block_sparse_expected_shapes` define the `(B,H,M[,E])` int32 shapes
(`E <= N`, compact) and the SM90 `block_size` rules; `block_sparse_utils.py`
defines full-list (no element mod) vs mask-list (element mod) execution and the
ascending-list/`mask_seqlen` tail handling; `mask.py::call_mask_mod` and
`_resolve_causal_local_window` define the mask_mod contract used by K1. No
source evidence indicates an SM90 blocker for this combination; the numerical
proof on hardware remains pending GPU.
