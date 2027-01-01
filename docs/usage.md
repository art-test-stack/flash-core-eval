# Flash CORE Eval usage guide

## Output projection

Hugging Face models require explicit projection and [attention](#attention-and-rotary-positions) declarations. Replace the old two-argument
binding with a bound adapter. Choose one declaration to match the outer model's
actual forward, including its operations after `lm_head`.

```python
from flash_core_eval import FlashCoreEval, ModelAdapter

# Direct head output
adapter = ModelAdapter(model, tokenizer, attention="standard", project="head")
evaluator = FlashCoreEval(adapter, batch_size=128)

# For a different model whose forward multiplies by a live scale
scaled = ModelAdapter(model, tokenizer, attention="native", project=lambda head, h: head(h) * model.logit_scale)
```

`project="head"` declares that the head itself produces the final logits.
For an output softcap, scaling, dtype conversion or other postprocessing, pass
`project(head, hidden)`. It receives the live head and selected rows of shape
`(N, width)`. Return the complete `(N, vocab)` logits in native order and
precision. Call the module to preserve its bias and hooks. Apply every output
transformation exactly once, including trimming at the native point if it
affects the transform. Scoring excludes padded vocabulary rows. HF output
softcap metadata requires a callback even if the native model ignores the
field. In that case the callback can simply return `head(hidden)`.

The model must permit independent, reordered and chunked predictor rows.
This applies to the head, callbacks and hooks. Direct HF and generic module replay
uses three dimensions with one sequence position per row. TorchTitan
keeps its flat layout. Dependence on specific
batch sizes, other sequence positions or skipped outer-forward state is
unsupported. Keep global PyTorch forward hooks and pre-hooks disabled.
Outer hooks that need logits, tensor subclasses, class monkeypatches and
hooks changed during evaluation are unsupported. Use equivalent declarations
on all distributed workers. Rebind after
structural changes. Verify selected logits against your native forward.

For a verified linear head, the evaluator can read weights directly and
project only candidate columns for complete single-token choices sharing
a predictor. Hooks and overrides disable this bypass. A callback uses Torch
and the full unsharded vocabulary on selected rows. Automatic scoring can
still rank the resulting logits at a shared predictor. `scoring="exact"`
normalizes the declared logits over the valid vocabulary. It cannot recover
omitted transformations. Floating-point results may vary with projection
shape. The TorchTitan and nanochat bindings already declare their outputs.

## Evaluate successive checkpoints

```python
from flash_core_eval import FlashCoreEval, ModelAdapter

adapter = ModelAdapter(model, tokenizer, attention="standard", project="head")
evaluator = FlashCoreEval(
    adapter,
    device=device,                # Optional, defaults to the model device.
    device_mesh=training_mesh,    # Omit for a single device.
    tasks="core",
    max_per_task=128,
    batch_size=96,
    seed=7,
)
evaluator.prepare_eval()  # Optional. The first evaluate() also prepares.
result = evaluator.evaluate()
# Update the same module's weights in place.
later = evaluator.evaluate(return_details=True)
final = evaluator.evaluate_full()
final.print_summary()
```

For a single device, use `FlashCoreEval(adapter, batch_size=96).evaluate()`.
BF16 works the same way. The evaluator follows the model’s compute dtype
or the active PyTorch autocast context. If you use autocast, prepare and
evaluate in the same precision context.

Select one task or a comma-separated list such as `"hellaswag,arc-easy,copa"`.
Use `"core"` for the complete suite.

The default report contains aggregate counts and scores. Pass `return_details=True`
to include decisions, greedy LM predictions, skipped questions and cropped rows.
Each decision gives the winning option ID (-1 for LM) and correctness. Both modes return `counts`, per-task
accuracy and centered scores, and any requested weighted or stratified estimates.
Complete stock task coverage gives `result.core`. Subsets, incomplete runs and
stratified selections give `result.subset_score`. Use `result.aggregate` for either.

Omit `seed` for stock order. A seed shuffles each task independently, preserving
the rendered demonstrations, tokens and target spans. To provide a local artifact
or the result of `load_prepared`, pass it to `prepare_eval(dataset)`.

Preparation validates the tokenizer and binds the selected inputs, layouts,
attention and predictor mappings. Changes to the supplied data or tokenizer
have no effect on a prepared workload. Prepare again to change them or the
evaluation settings. Create a new evaluator after replacing the model, changing
its structure or moving devices. Evaluate between training steps without
concurrent mutation. Each call reads live weights and restores training flags.
No activations, logits or predictions survive in the monitor.

`max_per_task` chooses the stock render. Omit it to keep a supplied configuration.
Use `-1` for full CORE. A positive N needs a `capN` render with enough examples for the
task's demonstrations. The cap applies before few-shot selection. For example, render 64
offline with `python -m dataset.build build --bundle BUNDLE --out DIR --configs cap64`.
A mismatched prepared dataset raises an error. Stratified sampling uses its own ranks and
`stratified_cap` on full CORE.

`FlashCoreEval` requires `batch_size` to limit model inputs per forward on each data-parallel
replica. Pass a positive integer or a task mapping such as `{"piqa": 32, "default": 96}`.
Here, PIQA uses 32 and all other tasks use 96. Without `"default"`, list every evaluated
task or `prepare_eval()` raises `missing batch_size for task`. Mixed batches use the
smallest limit among their tasks. An ordinary option, LM row, eligible prompt or compact
tree counts as one input. Token budgets and hardware safeguards can shorten batches.
The laptop limits are four expanded rows and context 258.
Set `max_batch_tokens` independently to bound padded or packed width.

`prepare_eval()` selects attention automatically and stores the choice for each batch.
Calling `evaluate()` without preparing first uses the same policy.
Explicit layout settings such as `strategy="ordinary"` still select their portable implementations.
The public method selects `attention_backend` and `routing` automatically.

## Exhaustive evaluation

Call `evaluator.evaluate_full()` directly, even before training evaluation.
It loads the full stock render for the configured tasks on demand, ignores
the cap and sampling ranks, and uses the seed only for ordering. It normalizes
choice likelihoods over the valid vocabulary and uses global greedy predictions
for LM tasks. Equivalent mixed-precision implementations can differ in rounding.
Pass `return_details=True` for individual results. The temporary local plan
lives for one call. Its inputs and mappings can coexist with the reusable
training plan. A capped training artifact cannot supply the full population.

## Device and parallel training

An explicit `device` must match the model. The evaluator never moves it.
For integrations that permit attention substitution, automatic planning follows the device.
- On SM90 with BF16 and a known head dimension supported by FA4, the evaluator
  uses sparse FA4 for batches with nonempty answer branches and causal
  variable-length FA4 otherwise.
- On MPS, it tries the Metal kernel with single-root packing.
- CPU uses native attention. Other CUDA architectures warn and use native attention.

If optimized attention is unavailable during preparation, the evaluator warns and
rebuilds the plan with portable attention across all ranks. Errors during a model
forward still propagate. Benchmark cells keep their requested backends.

Supply the training mesh with named `dp` and/or `tp` axes, or pass existing
process groups such as `{"dp": dp_group, "tp": tp_group}`. All workers call
the same method with the same reporting mode. DP distributes whole questions.
TP peers share the workload and must have replicated final hidden states.
During preparation, TP batch sizing reads local attention and MLP projection
widths, including replicated K/V heads. When a projection is opaque, it
uses the configured global width as a conservative bound.

For DDP, synchronize buffers before calling. The evaluator uses the live
module directly. Only the reporting rank prints a summary.

A replicated output head needs no extra configuration. For a local linear
head storing the contiguous global vocabulary interval `[start, stop)`, use

```python
from flash_core_eval import FlashCoreEval, ModelAdapter

adapter = ModelAdapter(model, tokenizer, attention="standard", project="head", vocab_range=(start, stop))
evaluator = FlashCoreEval(adapter, batch_size=96, device=device, device_mesh=training_mesh)
result = evaluator.evaluate()
result.print_summary()
```

Keep the model's vocabulary size global. The ranges must cover it exactly
once per TP group. Uneven ranges and extra trailing local padding are valid.
The evaluator uses Torch reductions for these heads. It does not infer a
mesh or DTensor layout. The training runtime owns group lifetime and recovery
from interrupted model forwards, failed collectives or lost workers.

## Cache and benchmark files

`load_prepared(..., cache_dir=...)` writes reusable `.corebin` files directly in that
directory. If omitted, each call reads `FCE_CACHE_DIR` and expands a leading `~`.
An unset or empty value selects `~/.cache/flash-core-eval`. To reuse existing files,
point the setting at their directory. Flash CORE Eval leaves old directories in place.
Hugging Face and PyTorch manage their own caches independently.

The [comparison runner](../benchmarks/README.md) accepts a local checkpoint or a Hub model.
Use `--evidence results.jsonl` to resume completed configurations.

## Optional preparation settings

- Use `max_rows` for expanded options, `max_questions_per_forward` for
  complete groups and `max_predictor_states` for bounded output projections.
  A hard physical limit can shorten a batch. `residency="device"` retains
  model inputs and score mappings on the model device.
- `scoring="rank"` uses candidate logits only when complete single-token
  alternatives have a common predictor. All other choices use normalized NLL.
  Greedy LM evaluation uses the highest logit without normalization.

## Attention and rotary positions

For Hugging Face decoders choose one mode independently of output projection.
All workers need equivalent declarations. Both modes require causal, prefix-stable
outputs. Right padding, dropping an unused suffix and batching unrelated examples
must leave scored positions independent. Bidirectional prefixes and noncausal
models violate these requirements even with native attention.

- `attention="standard"` permits replacing attention after the model computes
  Q, K, V and rotary embeddings. Each query sees its own causal path including
  shared ancestors, excluding sibling branches and other questions. A window
  of width W includes the current query and up to W−1 predecessors. GQA,
  per-layer scales and supported windows are preserved. Ordinary causal and
  window mask generation is suppressed to avoid dense masks.
- `attention="native"` keeps the decoder's attention on independent rows,
  including compatible prompt sharing for single-token choices. Use it for
  decoder-owned causal restrictions or key biases. It disables automatic
  substitution on every device, including full evaluation. Forced replacement
  and packed layouts are incompatible. The projection declaration still applies.

Observable residual masks, additive biases, noncausal calls and unsupported
arguments block substitution. A hand-built mask can be opaque even if it is
redundantly causal. Transformers 5.15.1 SDPA ignores a supplied attention
softcap, so substitution rejects that call. Verified eager attention can apply
the cap before softmax. Output softcaps belong in the projection callback.

The caller must check the actual native computation. Private mask construction
can hide restrictions before interception. For example, Transformers 5.15.1
folds `block_sequence_ids` into a mask function whose registry flags can match
ordinary packing. Such bidirectional overlays are unsupported in both modes.
The model must consume supplied
logical positions on every layer and use the declared scale and window.
Compare native and packed outputs for your model before relying on substitution.

### Exclusive execution

Pause training, other evaluations and mutations of the live model during
evaluation. During HF substitution, also pause unrelated Transformers forwards
in the process. The attention and mask registries are shared. The evaluator
lock only serializes cooperating calls. It cannot isolate arbitrary forwards.
Use separate processes if overlap is necessary. Internal evaluation scopes may
nest, independent evaluations and nested overrides are unsupported. Evaluator
changes unwind on errors, including partial setup. The model owns side effects
such as counters and buffer writes. Use evaluation-safe hooks and forwards.

### Logical positions

The model keeps its own rotary embedding implementation (RoPE). In a packed batch,
each answer continues at the end of its prompt. The Hugging Face adapter passes
those logical positions as `position_ids`.

The adapter rejects unsupported RoPE configurations when binding the model.
Packed preparation checks the layout, selected backend and the Hugging Face
rotary module. On the first packed forward the adapter checks that the model
passes the expected rotary inputs to each attention layer. The Hugging Face
check requires the original position tensor and embedding objects. A model
that copies or rewrites them needs its own adapter.

If a layer bypasses the selected attention operation, evaluation raises before
scoring that batch. These checks are automatic and add no probe forward.
They verify routing. A custom layer could still ignore the supplied embeddings
internally.

## TorchTitan

With TorchTitan 0.5.0 installed, pass the live eager decoder and its tokenizer.
This optional binding targets dense Llama 3 and Qwen 3 on one device.

```python
from flash_core_eval import FlashCoreEval
from flash_core_eval.integrations import torchtitan

evaluator = FlashCoreEval(torchtitan(model, tokenizer), batch_size=128)
evaluator.prepare_eval()

# Between training steps
evaluator.evaluate().print_summary()
```

Use the unsharded decoder with full causal FlexAttention or varlen attention and
the standard linear output head. Keep the training compilation separate.
The decoder applies its own rotary embeddings, Q/K normalization and final norm.
Packed evaluation temporarily replaces the inner attention calls. Native varlen
requires CUDA. The tokenizer must declare a BOS ID. If the TorchTitan tokenizer
has none, pass a compatible tokenizer with the checkpoint's intended BOS.

## nanochat

Pass the original eager GPT and tokenizer from your nanochat checkout on one device.
Keep the compiled training callable separate. No model edits are required.

```python
from flash_core_eval import FlashCoreEval
from flash_core_eval.integrations import nanochat

evaluator = FlashCoreEval(nanochat(model, tokenizer), batch_size=128)
evaluator.prepare_eval()

# Between training steps
evaluator.evaluate().print_summary()
```

The binding targets nanochat's `smear_gate` and `flash_attn.flash_attn_func` calls.
Packed choices read the last embedding of their own prefix. New questions start
without a predecessor. The selected states use nanochat's vocabulary crop and
FP32 tanh softcap. Use the default Torch scoring backend.

## Custom PyTorch models

The path-based `ModelAdapter` API is experimental. Confirm that your model meets the attention, position and output requirements below before using it in a training loop.

Bind the original eager model after materializing its weights and setting up any parallelism.
Compile the training call separately. Both calls read the same live parameters.

```python
import torch
from flash_core_eval import FlashCoreEval, ModelAdapter

evaluator = FlashCoreEval(
    model, tokenizer, max_per_task=128, batch_size=96,
    adapter=ModelAdapter(
        attention="blocks.*.attn.attention_fn",
        rope="rope_cache",
        lm_head="output",
    ),
)
evaluator.prepare_eval()
train_model = torch.compile(model, dynamic=False)

# Between training steps
evaluator.evaluate().print_summary()
```

The example assumes each block calls `self.attention_fn` on Q, K and V after rotary
embedding. If a layer calls a global function directly, assign it to an instance
attribute in its constructor and call that attribute instead. The Python signatures
stay unchanged. The adapter resolves `*` over a layer sequence or `ModuleDict`
at binding. The path can name a function, a bound method or a kernel module.
For a module, only its `forward` is replaced temporarily.

| Native call | Layout | Packed evaluation |
| --- | --- | --- |
| PyTorch SDPA | `BHTD` | `is_causal=True`, no explicit mask. Preserves `scale` and supports GQA. |
| SDPA-style wrapper | `THD` or `TBHD` | Set `attention_layout` explicitly. Q, K, V and the result share the layout. `THD` flattens rows in batch order. |
| FlashAttention | `BTHD` | `causal=True`. Preserves `softmax_scale`, `softcap` and each layer’s `window_size`. |

Use zero dropout during evaluation. Direct PyTorch SDPA is recognized automatically.
For SDPA wrappers, set `attention_layout` to `BHTD`, `THD` or `TBHD`. Other callables
default to the `BTHD` FlashAttention convention. Pass options explicitly using
keywords after Q, K and V. Do not hide scale or window defaults inside a wrapper.
The adapter rejects `functools.partial` because substitution would lose bound values.
A FlashAttention window of `(127, 0)` includes 127 previous tokens plus the current
token. Layers can alternate with full causal attention, `(-1, -1)` or `(-1, 0)`.
Arbitrary masks, right-looking windows and unknown arguments fail on substitution.

- **Positions.** Use `positions="position_ids"` to pass logical positions as a
  named forward argument. Both IDs and positions have shape `(batch, sequence)`.
  Supply `max_context` if the config does not declare the context length.
  Alternatively, supply a static cache or `rope=("cos_cached", "sin_cached")`.
  Set `rope_axis` to the sequence dimension if it differs from zero.
  The model must read these attributes on each forward and slice from position zero.
  The adapter reindexes the tables for packed answers. The model keeps its own
  interleaved or split-half rotation.
- **Output.** By default, return the linear head (`lm_head`) output directly, without in-place changes. For a structured
  output or transformed logits, supply `project(head, hidden)`. This stops the
  forward before the named head and calls your function with the live head and
  selected states of shape `(N, width)`. Return the native logits `(N, vocab)`,
  including any transformations after the head. For example, use
  `project=lambda head, x: head(x).float()` if the model casts logits to FP32.
  The head must take one hidden tensor and expose a vocabulary weight matrix.
  This path uses Torch scoring with an unsharded vocabulary.
- **Dimensions.** Set `max_context` and `vocab_size` when the cache length and
  output width exceed the valid limits and the configuration omits them. CUDA
  sizing needs `model.config.num_attention_heads`, `model.config.n_heads` or
  an explicit `geometry=ModelGeometry(...)` from `flash_core_eval.model`.
  For a sharded vocabulary, provide the global vocabulary size and `vocab_range`.

To compare native and packed execution on a small input, use
`prepare_eval(strategy="combined")` and `prepare_eval(strategy="packed")`.
Each selected function must run exactly once per substituted forward. The path must
cover all layers. When the model declares its depth, the adapter checks the count.
It cannot prove that the model reads the selected cache. Compare packed and native
results on a small sample before training. Run evaluation between steps, never
concurrently with training. The adapter temporarily replaces instance attributes
and restores them even if a forward raises.

## H100 comparison

The [four evaluators](../benchmarks/configs/release.toml) share one set of tokenized inputs. By default the public commands use CUDA, an H100-compatible model, a 4,096-token context limit, seed 7, one warmup and four timed rounds.

### Setup

The wheel includes the [shared-prefix attention code](../kernels/shared_prefix_attention/torch-ext/shared_prefix_attention/). For training on Hopper, install the `hopper` extra alongside CUDA PyTorch. There is no separate kernel download from the Hub. The recorded run used shared-prefix attention on four of eight forwards and ordinary variable-length FlashAttention on the other four.

The comparison commands require the benchmark checkout.

- From the checkout, install PyTorch with CUDA support, then run `python -m pip install -e '.[bench]' -r kernels/shared_prefix_attention/requirements.txt`. The run used PyTorch 2.11.0+cu128, Transformers 5.6.2 and FlashAttention 4.0.0b30.
- Make these providers and their dependencies importable in that environment. The recorded run used [nanochat](https://github.com/karpathy/nanochat/tree/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd), [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/2b2c5eab4806f2f54d4131289a6eadb01eb50d69) and [LightEval](https://github.com/huggingface/lighteval/tree/b97a6533bec22c4184b88526366fdf5d73d502c9).
- By default the runner downloads the pinned [Nanbeige4-3B-Base weights and tokenizer](https://huggingface.co/Nanbeige/Nanbeige4-3B-Base/tree/8eeb73458b8e0ae66f612ef32eca7b1e47f63f47) and the stock CORE bundle. The preset declares direct head output and standard causal attention. For another direct-head model, use `--model owner/model-name --project head --attention standard` or `--checkpoint /path/to/model --project head --attention standard`. Use `--attention native` to preserve the decoder attention. For transformed logits pass a bound adapter to the [Python runner](../benchmarks/README.md#compare-a-live-model).

Run a [README comparison command](../README.md#run-the-comparison). The first run renders and tokenizes the full dataset, even for a sample, to keep the original few-shot examples. The runner caches those inputs. Automatic scoring ranks eligible single-token choices and handles samples with no such choices.

- `--questions N` draws N questions in total, cycling through tasks after shuffling each task independently. With at least 23 eligible questions in each task, 506 gives 23 from each of 22 tasks.
- `--full` removes the sample limit. The benchmark starts with all 91,037 questions and excludes a question from every evaluator if any answer is cropped or unscorable. Check `population` and `questions` in the JSON results for the starting and evaluated counts. Full comparisons need substantially more time and memory.

### Replay the original sample

The reported figures used a fixed selection to keep reserved questions out and give every framework the same inputs. That file is separate from the model. The same seed on the public population can select different questions.

To replay a frozen selection, pass the prepared inputs to [the Python runner](../benchmarks/README.md#compare-a-live-model). Compare the `workload` digest with the original run. The original run interleaved 19 configurations. Running four changes the spacing of measurements.

### What the numbers mean

nanochat groups each question's answers in one forward. Harness and LightEval use their own likelihood batching with a limit of eight rows. They return decisions and greedy match flags. Flash CORE Eval used automatic batching, adaptive variable-length FlashAttention 4, PyTorch scoring and individual results. The current grid sets `batch_size=96`.

The first timing includes preparing the evaluator and running it. The second reuses the plan. Both include scoring and returning results. Loading the checkpoint and dataset, numerical audits and printing are outside the clock. After one warmup, divide the number of questions by each median time in seconds to get questions per second. For the README speedups, take the median of the four same-round latency ratios. The runner's ratio of medians can differ slightly.

**Questions per second = TFLOP/s ÷ TFLOP per question.** The README chart uses prepared runs. Divide the estimated physical FLOPs for the panel by 10¹² and then by either 506 questions or the median prepared time in seconds.

LightEval and LM Evaluation Harness scored the same 1,173 requests. Harness reused logits for requests that shared the same input up to the final target token. It ran 902 input rows (403,170 positions including padding). LightEval ran 1,173 rows (636,368 positions). LightEval sustained a slightly higher compute rate, but each question required more work on average.

| Evaluator | TFLOP per question | TFLOP/s with preparation | TFLOP/s prepared | Prepared questions/s |
| --- | ---: | ---: | ---: | ---: |
| nanochat | 8.92 | 275.0 | 280.4 | 31.4 |
| LightEval | 9.04 | 332.8 | 377.5 | 41.8 |
| LM Evaluation Harness | 5.72 | 306.0 | 368.8 | 64.5 |
| Flash CORE Eval | 3.46 | 400.4 | 449.2 | 129.7 |

These estimates come from the recorded layouts. Each multiply-add counts as two operations. The calculation includes linear layers, output projections and both attention products. For padded inputs, attention uses the causal triangle at the padded width. Shared prompts count once and sibling answers cannot attend to each other. The runner's linear-only estimates omit attention.

The scaling experiment returns aggregate results with a limit of 96 model inputs per GPU. Prepared evaluations took 3.915, 1.988 and 1.001 seconds on one, two and four H100s respectively.

### Batch size study

The [throughput plot](../assets/batch-throughput.png) combines the original FP32 scoring sweep and a follow-up with native BF16 normalization for Harness and LightEval. Both used the same frozen 1,024 questions. The follow-up used temporary benchmark adapters on the historical checkout. These measurements predate the current runner’s [native normalization option](../benchmarks/README.md#external-normalization).

Throughput is 1,024 divided by the median time of three prepared evaluations. Preparation is outside the timer for every point. Each column gives the requested input limit. Frameworks batch different units, so a limit of 16 can represent different numbers of questions. Grouped nanochat ran one question per forward and reached 23.0 questions/s.

| Questions/s | 4 | 8 | 16 | 32 | 64 | 128 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flash CORE Eval, FP32 scoring | 77.5 | 106.5 | 114.2 | 118.7 | 119.7 | 121.4 |
| Harness, FP32 | 40.8 | 57.8 | OOM | — | — | — |
| Harness, native BF16 | — | 68.6 | 71.7 | OOM | — | — |
| LightEval, FP32 | 11.6 | 32.3 | OOM | — | — | — |
| LightEval, native BF16 | — | 42.5 | 45.3 | OOM | — | — |

The 506-question study used automatic batching for Flash and completed in **eight forwards**. In the 1,024-question sweep, **B=8** meant eight packed inputs per forward, each representing one question. It took 128 forwards. The two samples also averaged different numbers of scored tokens per question (8,500 ÷ 506 ≈ 16.8 and 18,816 ÷ 1,024 ≈ 18.4). Only comparisons within the fixed sweep isolate the effect of changing the batch limit on the same questions.

OOM means an observed out-of-memory failure. A dash means no measurement. Flash used a 65,536-token limit and averaged 113.8 inputs per forward at a requested limit of 128. Limits of 256 and 512 produced the same layout and were not timed separately.

At batch size 32 the failing BF16 allocations were 21.69 GiB for LightEval’s output projection and 21.11 GiB for Harness’s `log_softmax`. Both scale with the padded sequence length and the full vocabulary. The completed runs met the timing requirements but failed the strict numerical agreement check against the native reference.

### Use the optimized settings in training

For a direct-head BF16 Hugging Face model on H100, prepare the batches once before training.
The backend selects the packed layout automatically.

```python
from flash_core_eval import FlashCoreEval, ModelAdapter

adapter = ModelAdapter(model, tokenizer, attention="standard", project="head")
evaluator = FlashCoreEval(adapter, max_per_task=128, batch_size=96)
evaluator.prepare_eval()

# At each evaluation step
result = evaluator.evaluate()
```

<details>
<summary>Single-H100 settings with a fixed input limit</summary>

The comparison also kept inputs on the GPU, set explicit limits for each
forward and output projection, and returned individual answers. These are
benchmark choices. BF16 itself requires none of them.

```python
adapter = ModelAdapter(model, tokenizer, attention="standard", project="head")
evaluator = FlashCoreEval(adapter, max_per_task=128, max_seq_len=4096, batch_size=96)
evaluator.prepare_eval(
    residency="device",
    scoring="rank",
    max_batch_tokens=65536,
    max_predictor_states=1024,
)
result = evaluator.evaluate(return_details=True)
```

This example uses the fixed limit from the scaling experiment.
See [Replay the original sample](#replay-the-original-sample) for the frozen questions.

</details>

## Source line counts

The [source chart](../assets/source-lines.png) counts Python, Rust, C++, CUDA, Objective-C++ and Metal files. Each physical line with code counts once. Pygments 2.21.0 identifies comments and docstrings. Blank lines are excluded and preprocessor directives count as code.

The [wheel configuration](../pyproject.toml) includes `src/flash_core_eval`, `dataset` and the Python package under `kernels/shared_prefix_attention/torch-ext`. That package is excluded from the optional kernel total. Kernel directories include their own tests. The benchmark total is split between `external`, `research` and the remaining runner and tools. Each file appears in one group.
