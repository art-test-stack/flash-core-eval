# CORE comparison controls

Use the grouped SDPA Nanochat result as the primary performance and numerical baseline
and the independent native full-vocabulary forward as a secondary diagnostic.
The untimed audit establishes the numerical reference for each cell. Strict qualification
requires identical decisions and greedy tokens, maximum loss or margin drift
≤ 0.001 and task and CORE drift ≤ 0.000001 against the reference.
Report qualification separately from timing eligibility.
The grouped Nanochat comparison requires one SDPA control. An omitted
`attn_implementation` inherits the resident model's backend. If the control
is missing, ambiguous or incomplete, `vs_nanochat` is omitted (unavailable).
Matching fresh or reused samples report the ratio of median Nanochat latency
to median cell latency. Nanochat FA4 remains a competitor. The independent full-head audit still runs.
Keep shape-matched BF16 and FP32 observations separate.

The stock oracle is the [pinned nanochat implementation](external/nanochat.py).
Use the bundle SHA-256 in `dataset/build.py` and its v1 baselines. Synthetic
golden renders live in `tests/test_dataset.py`. No input clearance is bundled with these configurations.

## Historical inputs

The historical comparisons used planning and grid controls from #42, direct schedules and scoring experiments from #43, observations from #44 and interleaving from #45.

The `benchmarks/h100-core-evidence` archive preserves historical identifiers, source hashes and results, including
inequivalent methods excluded from comparisons.

## Run a comparison

For the [public comparison](../docs/usage.md#h100-comparison), run one of these commands from the checkout.

```bash
python -m benchmarks.run --questions 506
python -m benchmarks.run --full
python -m benchmarks.run --model Nanbeige/Nanbeige4-3B-Base --questions 128
```

These commands load stock CORE and default to the pinned Nanbeige model. The public run reports fresh and prepared timings, with cached input preparation outside the timers. It skips the separate cold and warm disk experiments.

### Single-pass comparison on a live checkpoint

Run this from the benchmark checkout with the candidate wheel installed.
Initialize the pretrained model and tokenizer once. Bind a Hugging Face model
with `ModelAdapter(model, tokenizer)` or use `nanochat(model, tokenizer)` or
`torchtitan(model, tokenizer)` from `flash_core_eval.integrations`.
Use the same precision context for all four calls. Set `checkpoint_id` to
the verified weights digest. The runner compares this identifier and the
prepared record digest before dispatching each evaluator.

```python
import json
from pathlib import Path
from flash_core_eval import load_prepared
from flash_core_eval.data import CORE_TASKS, stock_artifact
from benchmarks.run import single_pass

root, config = stock_artifact(CORE_TASKS, 500)
data = load_prepared(root, config, tokenizer=adapter.tokenizer, strict=True,
                     max_context=adapter.capabilities.max_context)
with Path("cap500.jsonl").open("x", buffering=1) as output:
    reference, row = single_pass(adapter, data, "nanochat", checkpoint=checkpoint_id)
    print(json.dumps(row, allow_nan=False), file=output)
    limits = dict(flash=128, harness="auto:4", lighteval="auto")
    for engine, limit in limits.items():
        _, row = single_pass(adapter, data, engine, checkpoint=checkpoint_id,
                             batch_size=limit, reference=reference)
        print(json.dumps(row, allow_nan=False), file=output)
```

Each call warms up on one complete question per task, then times the prepared
workload once. Flash uses public automatic dispatch and device-resident inputs.
Grouped nanochat supplies the reference. For an independent full-forward
reference, run `"native"` first and include `"nanochat"` among the competitors.
Harness resizes over length-sorted requests with `auto:N`. LightEval probes
once with `auto` and applies its own rounding. Both accept fixed limits.
The benchmark preserves native probe sizes and propagates scoring failures.
Warmup and measurement receive the same batch setting.
Use `seconds` for the comparison, including native probes. The diagnostic
`seconds_without_probes` subtracts their synchronized duration. Inspect
`probe.history` for sizing decisions and `input_shapes` for actual scored batches.
Save each model separately and keep the reference paired with its checkpoint.
The reports include centered score differences as fractions, decisions and
available greedy tokens. Harness and LightEval return LM match flags only.
This protocol measures drift without the repeated timings or separate
numerical qualification described above.

If removing the common token prefix leaves one multiple-choice answer
empty and another nonempty, preparation scores all answers in full.
Single-pass comparisons exclude a question only if an option still has
an empty scoring span. Left crops at the model's context limit are retained
when the target and its first predictor survive. All engines use the same
prepared tokens. Reports identify the source and effective workloads,
`excluded_question_ids` and retained `cropped_rows` as question/option pairs.
Report a filtered panel as a subset score. Missing tasks, invalid spans
and additional crops or skips fail the comparison.

### Controlled local studies

Use an already staged HF Llama checkpoint and a local rendered artifact.
For each artifact the operator supplies the SHA-256 of the approved
`manifests/<config>.json` bytes and the policy and exclusion digests covering
**every target and demonstration**. The latter two are trusted attestations.
The CLI checks the manifest digest before reading examples and the loader
checks each shard before decoding. It cannot independently authorize a draw.
Never pass a protected population for filtering. Keep tuning, confirmation
and final scoring disjoint. The [release comparison](../README.md#how-fast) covers a subset of each task.

From a checkout with the bench extra installed, supply the approved values
in these shell variables. Use a tiny synthetic model for local checks.

```bash
clearance=(--artifact "$ARTIFACT" --manifest-sha256 "$MANIFEST" \
  --policy-sha256 "$POLICY" --exclusions-sha256 "$EXCLUSIONS")
python -m benchmarks.run benchmarks/configs/local.toml --checkpoint "$TINY" "${clearance[@]}" --profile
python -m benchmarks.run benchmarks/configs/external.toml --checkpoint "$TINY" "${clearance[@]}" --engine flash --engine nanochat
```

Add an experiment by setting options directly and listing only the desired
axes in its `grid`. Each experiment expands independently. Select one expanded
entry with `--cell` (zero based). Failure returns a nonzero exit and a reason.
For a live module, call `benchmarks.run.benchmark(model, tokenizer, dataset, cells)`
with already cleared prepared inputs. GPT-Lab takes a `gptlab_adapter` in
place of the model. The disk and checkpoint scopes belong to the CLI.

| Config | Study |
| --- | --- |
| [release](configs/release.toml) | Four evaluators on the same eligible questions, up to 23 per task for local replay |
| public | Four inputs per forward with portable scoring and model context |
| outputs | Grouped Nanochat SDPA and paired aggregate/detailed controls at context 4096 |
| local | Native batches of 1, 2 and 4, grouped prompts and packed Torch |
| comparison | 40 cap16 contrasts from #45 |
| routing | cap256 grouped attention, scoring and state limits |
| providers | FA3 and FA4 controls, masks, scheduling, suffixes, routing, nine Direct schedules, scoring, residency, compilation and budgets |
| geometry | Select one `--study` among lm, collapsed, long, schema, mixed, distinct, one-option, schema-low and schema-high |
| external | Independent optional engines on the same fixed requests |
| placement | Native and shared controls on the same cleared input at each size and allocation |

Stock cap renders choose demonstrations before replay. A seed orders questions
within tasks. A nested study takes `questions` or `per_task` from the eligible
full render without redrawing demonstrations. `task` restricts a nested draw.
A fixed numeric `questions` request fails if too few are available. `per_task`
is an upper bound. Verify the workload digest, total and task counts before
comparing with an earlier run. Never substitute questions to fill a batch.
Inspect `batch_comparable` before using a batch-size result. Every DP
shard must fill the stated limit in at least two forwards in one evaluation.

## Configuration and measurement

The runner supplies a fixed limit of four inputs when a grid omits
`batch_size`. Direct `FlashCoreEval` calls require an explicit limit. Flash cells
default to exact scoring. Set `scoring = "auto"` to use the public scoring policy.
Omit `max_seq_len` to use the model’s context limit. Dataset loading,
native reference and provider replay use the same effective context as FlashCoreEval,
bounded by model capacity and by 258 on laptops. An explicit limit applies
across the comparison. A cropped or skipped request invalidates the comparison.
Set `attention_backend` and `routing` directly in a benchmark cell or grid.
The runner bypasses automatic backend selection and fallback so each measurement
uses the requested configuration. No experiment name selects code. `options` and
`selection` retain the request. `effective`, `sizing`, `attention` and
`scoring` describe the qualified policy, limits and observed work.

```toml
# Example hardware assumption for the historical H100 BF16 comparison only
[environment]
peak_tflops = 989.5

[[experiments]]
batch_size = 96
scoring = "auto"
grid.lifecycle = ["fresh", "reused"]
```

Model, tokenizer, checkpoint identity, mesh, dataset loading, workload
selection and reference evaluation precede the sample loop. Keep the
checkpoint, context, seed and selected questions fixed within a comparison.
For milestone 1 preserve the frozen 506 questions across 22 tasks, seed 7
and context 4096. Never shuffle an already selected panel a second time.

`public.toml` fixes the input limit at four and leaves context and scoring to the evaluator. Add
`grid.return_details = [false, true]` to its experiment to pair output modes.
`outputs.toml` fixes the context and pairs both the public policy and the
explicit adaptive FA4 policy. Supply the already ordered panel to `benchmark()`.
For the CLI on the cleared release render before selection, set `per_task = 23`
and `seed = 7` in defaults. Check the original order and content digests,
299 option questions, 207 LM questions and 765 greedy tokens. Repeats never
increase the independent question count.

| Lifecycle | Work inside each evaluation timer |
| --- | --- |
| `fresh` | Construct the benchmark evaluator on the resident adapter, prepare the requested configuration and run `evaluate()`. This includes validation, ordering, collation, input transfers, backend binding, scoring plans, inference, decisions and aggregation. External engines build requests, bind the native provider and score. |
| `reused` | Prepare once outside sample timing. Run only `evaluate()` or the already bound provider on live weights. All warmups and repeats use that plan. |
| `both` or omitted | Time a fresh call followed immediately by a second evaluation of that same plan. Each iteration starts a new pair. Only paired records report `paired_speedup`, the median of fresh seconds divided by corresponding reused seconds. |

Native probing, sorting, collation and transfers stay in whichever provider
call performs them. Reports include probe starting sizes and selections.
The CLI reports empty-cache and warm-cache load-to-result separately for
cells including fresh evaluation. Those timers also include dataset loading,
any tokenization and cache construction needed, and nested selection.
OS page cache state is uncontrolled. Startup and first-call latency
(including lazy compilation) are separate from steady-state samples.

Each sample synchronizes before the start barrier, resets per-device CUDA
peaks and reads the clock. The operation runs without benchmark hooks.
A final device fence completes the work before the second clock read.
Memory queries, maximum elapsed time across workers, evidence checks and
JSONL writes follow the timer. Production owns any communication needed
for evaluation. Supply the training mesh for parallel execution.
External DP remains unsupported. A reused-only plan stays resident
while other cells run, so compare memory under the same grid.

## Hardware study commands for future authorization only

For the matched study, stage the [pinned Nanbeige4-3B-Base checkpoint](run.py) and the approved 33B
checkpoint separately. Run each with the same eligible artifact, starting at
TP1 where feasible, then TP2 and TP4 with DP1. For fixed allocation use
1×4, 2×2 and 4×1. The historical 59-question control requires its own approved
render. The file-size memory check is a lower-bound screen. Verify actual
weight, workspace and activation requirements before launch.

```bash
torchrun --nproc-per-node=2 -m benchmarks.run benchmarks/configs/placement.toml --device cuda --placement 2x1 --checkpoint "$MODEL_3B" "${clearance[@]}"
torchrun --nproc-per-node=4 -m benchmarks.run benchmarks/configs/placement.toml --device cuda --placement 2x2 --checkpoint "$MODEL_33B" "${clearance[@]}"
python -m benchmarks.run benchmarks/configs/geometry.toml --device cuda --study long --checkpoint "$MODEL_3B" "${clearance[@]}"
```

Use the official local artifact loader with `CORE_EVAL_LOCAL_KERNELS` for
shared attention, `CORE_EVAL_SCORING_KERNEL` for the standalone CUDA head,
and `CORE_EVAL_FA3_KERNEL` for the FA3 stable ABI. Direct requires the offline
`core_eval_direct_sm90` extension from `kernels/shared_prefix_attention/fa3`.
Vanilla FA4 requires flash-attn-4 4.0.0b45. Tiled scoring requires Triton 3.6.0.
No binary is distributed here. `research/prefix.py` and `research/projection.py`
isolate KV prefill, LSE composition, fixed-state replay, tile choices and
candidate reuse. Bind them anew when weights change. Fused NLL takes supplied
logits. Equal-length cancellation produces margins only.

## Reading the result

Compare matching workload, checkpoint and clearance hashes. Only complete
cells qualify for timing summaries. Coverage, decisions, validity and Flash
plan fingerprints are checked outside each timer. Failure records preserve
earlier evidence. Numerical changes are reported separately and do not by
themselves invalidate timings.

The untimed pass in `observe.py` reads prepared forwards, observes scoring
and uses scoped call observation and module hooks. It checks row membership,
logical positions, visible prefix and branch paths, predictor-target pairs,
attention and score execution. Specialized CUDA calls require matching
launch evidence. The compiled native control requires recognizable attention
launches. This verifies the qualification run. Timed calls do not collect
kernel traces or re-observe provider batches. Per-call dispatch and hardware
instruction counts cannot be inferred. The optional profiler attributes
operators and correlated CUDA launches on another call of the same bound
`_run` operation, including the selected output mode and placement. Incomplete kernel
timing is unavailable. Metal exposes callable completion only.

| Former production information | Benchmark source and purpose |
| --- | --- |
| ExecutionCounts, batch geometry | Frozen rows supply logical tokens. Verified input shapes and occupied positions supply physical and unpadded work. Actual completed Transformer calls include completed automatic probes separately. |
| ForwardStats, attention and scoring detail, dispatch counters | Check the model, per-layer calls, bound providers, reductions and specialized CUDA scopes during qualification. Reject missing execution and fallback. No schedule or internal backend statistics are required. |
| Question audits | Public decisions and greedy IDs plus observed choice scores and losses. Rank-only results use invariant margins. LM token losses come from a separate projection of captured states. Provider reconstructions are labeled in `score_source`. Diagnostic scores do not establish which numerical operations ran in production. |
| Phase timers and profiling hooks | Synchronized wall time, CUDA allocator peaks by rank and optional PyTorch profiling. Internal production phase times are unavailable. |
| Manual sharding and result reconciliation | FlashCoreEval owns assignment and global results. Check TP agreement and count one copy of each DP replica's diagnostic work. |

Question and logical-token rates use the same fixed requests. Physical-token
rates use scored input positions, including padding. Probe work is identified
separately. Batch fullness is a control for fixed-size studies.

For Llama, analytical linear-layer FLOPs count a multiply-add as two FLOPs.
With depth L, width D, query and KV head counts Q and K, head dimension H
and intermediate width I, each Transformer position costs
`2 L D (2 (Q + K) H + 3 I)`. Sum positions across DP once, independent of TP.
Use actual physical positions or exclude padding for the unpadded estimate.
Shared prefixes count once and omitted suffixes contribute no positions.
Add `2 × D` per projected vocabulary or candidate dot product. Count
replicated work on every TP worker. Sum sharded work across valid rows only.
Full-head comparators exclude padded projections in the unpadded estimate. Completed automatic probes contribute separately to both.
The estimates exclude attention score/value products, masking, normalization,
activations, softmax, reductions, communication and memory traffic.

`physical_tflops` and `unpadded_tflops` are global estimated FLOPs divided
by critical-rank seconds and 1e12. MFU is a fraction obtained by dividing
each rate by GPU count times the shared per-GPU peak. Missing peak leaves
MFU null. When candidate or probe work contributes, `historical_*_mfu`
also reports the previous convention excluding both. Multiply by 100 for
the archived percentage scale. Other model families omit unsupported estimates.

External packages are optional. Source revisions and file digests reside in
`external/`. Nanochat exposes both its raw stock evaluator and fixed token
replay. DCLM uses the pinned Foundry ICL metrics with HF forwards. Harness
and LightEval use native likelihood methods at fixed token splits, with fixed
or automatic batching. Their native LM match flags suffice for timed scoring.
Input checks and independent greedy recovery run outside timing. No service comparison is enabled.
For historical GPU, Metal and sampling studies, use the procedures from the same checkout as the runner.

### External normalization

Harness and LightEval default to `softmax_dtype = "float32"` in the public comparison. For a [controlled local study](#controlled-local-studies), set `softmax_dtype = "native"` on their cells to let each provider normalize in its own dtype. Check `effective.normalization` for the observed dtypes and `sizing.fp32_diagnostic` for differences on the same logits. The independent model comparison still runs.

The [native grid](configs/native_softmax.toml) uses 1,024 questions and batch sizes 8, 16 and 32. It requires the local artifact and digests described above.

### Output and numerical comparisons

| Timed path | Materialized results |
| --- | --- |
| Flash, including the native PyTorch controls | Task aggregates and coverage. `return_details = true` also returns ordered decisions and greedy LM IDs. |
| Grouped or split Nanochat | Upstream losses and predictions, option decisions, greedy LM IDs and aggregates. Only a verified grouped SDPA cell can anchor speedups. |
| Harness and LightEval | Native likelihoods and match flags. The adapter returns decisions and aggregates. Greedy IDs are recovered only during qualification. |
| DCLM | Native metric decisions, LM match flags and aggregates. |

Read `result_materialization` beside each speedup. `nanochat_output_match`
compares the returned individual fields, independent of provider internals.
For an unambiguous Flash pair differing only in `return_details`, the detailed
record gives `materialization.median_extra_s` per lifecycle, the median of
same-iteration detailed minus aggregate seconds. A negative value is possible.
This estimate requires stable matching geometry, agreement between untimed
reporting modes in each cell, and matching per-task counts and aggregate
scores across both audits and every timed call. Otherwise
`materialization_unavailable` gives the reason, including a missing or
ambiguous control. The original timings and drift remain available. A shared
difference from the independent native reference does not invalidate this
comparison.
Use current detailed controls for the closest comparison with historical
Flash measurements, which included individual results. Milestone 1 reported median same-round ratios. This runner divides the two
median latencies for Nanochat speedups. Keep historical and current estimates
separate even when both return individual decisions.

Every timed result is checked against the same cell's untimed detailed output,
including first use (compared once the audit exists), cache replays, warmups
and samples. `timed_observations` reports task counts, signed accuracy and
centered changes and the aggregate score pair. Detailed changes use
`[before, after]` for winners and LM outcomes and
`[offset, before, after]` for greedy IDs. Missing evidence is unavailable.
Equal counts cannot establish equal predictions. `geometry_matches_audit`
identifies Flash layout changes. `aggregate_matches_audit` checks each Flash
call against its own detailed audit. `reporting_agreement` separately compares
untimed aggregate and detailed output. Structural failures invalidate timing.
Numerical disagreements remain visible without removing valid timings.

Set a Flash cell's `lifecycle = "full"` to measure the one-shot
`evaluate_full()` call, including temporary preparation and exact scoring. It
requires the complete `full` artifact and cannot use a capped or nested workload.
The CLI resolves the existing local artifact, with its normal integrity checks.
Synthetic in-process fixtures may supply a complete prepared dataset. This mode
retains each temporary plan only through fingerprint verification after timing.
Optional profiling remains available for
prepared cells, while full lifecycle cells use untimed structural qualification.

Flash cells cap the token budget at its first feasible value,
include reusable CUDA allocator memory, and recheck workspace feasibility on every
fresh preparation. Paired measurements reuse each immediately preceding fresh
plan. Preparation, validation, cleanup and reporting retain their separate timing
boundaries.

Distributed cache measurements use one isolated directory per experiment shared
by all workers. Multi-host runs require that directory on a shared filesystem.
Cold and warm loads share the directory, and cleanup follows a worker barrier.
User caches are untouched. Exported Flash evidence identifies rows with
`(DP replica, local forward, local row)`. Grouped Nanochat SDPA comparisons require
actual complete option membership in one forward per question. Missing or
ambiguous eligible baselines produce an explicit unavailable reason.


Use `--vocabulary-head sharded` with a TP placement to partition the benchmark
checkpoint's linear head before measurement. Startup requires enough memory
to load the replicated head. In-process callers supply a ModelAdapter with its
local `vocab_range`. External engines require a replicated head. Native diagnostic
scoring combines per-shard log normalizers, owned targets and maxima outside
the timed calls. Work estimates count all valid vocabulary rows once for a
partitioned head and once per TP worker for a replicated head. Candidate work
uses observed local projections, excluding padded rows.
