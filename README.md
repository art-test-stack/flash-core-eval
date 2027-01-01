<div align="center">

[![Stars](https://img.shields.io/github/stars/art-test-stack/flash-core-eval.svg?style=for-the-badge)](https://github.com/art-test-stack/flash-core-eval/stargazers)
[![License MIT](https://img.shields.io/badge/license-MIT-blue.svg?style=for-the-badge)](LICENSE)
![Beta 1](https://img.shields.io/badge/release-0.1.0%20Beta%201-orange.svg?style=for-the-badge)
[![CI](https://img.shields.io/github/actions/workflow/status/art-test-stack/flash-core-eval/tests.yml?label=CI&style=for-the-badge)](https://github.com/art-test-stack/flash-core-eval/actions/workflows/tests.yml)

<pre>
 ______   __         ______     ______     __  __        ______     ______     ______     ______  &#32;
/\  ___\ /\ \       /\  __ \   /\  ___\   /\ \_\ \      /\  ___\   /\  __ \   /\  == \   /\  ___\ &#32;
\ \  __\ \ \ \____  \ \  __ \  \ \___  \  \ \  __ \     \ \ \____  \ \ \/\ \  \ \  __&lt;   \ \  __\ &#32;
 \ \_\    \ \_____\  \ \_\ \_\  \/\_____\  \ \_\ \_\     \ \_____\  \ \_____\  \ \_\ \_\  \ \_____\
  \/_/     \/_____/   \/_/\/_/   \/_____/   \/_/\/_/      \/_____/   \/_____/   \/_/ /_/   \/_____/

                             ______     __   __   ______     __                                   &#32;
                            /\  ___\   /\ \ / /  /\  __ \   /\ \                                  &#32;
                            \ \  __\   \ \ \'/   \ \  __ \  \ \ \____                             &#32;
                             \ \_____\  \ \__|    \ \_\ \_\  \ \_____\                            &#32;
                              \/_____/   \/_/      \/_/\/_/   \/_____/                            &#32;
</pre>
</div>

**Flash CORE Eval** runs [CORE](https://arxiv.org/abs/2406.11794) on the model you’re training. It reads the current weights in memory, so you can evaluate between optimizer steps without saving or reloading a checkpoint.

Flash CORE Eval packs compatible questions into a single forward pass. For multiple-choice tasks, it computes each shared prefix once and applies a causal attention mask that isolates candidate continuations from one another. The LM head projects only the hidden states required for scoring.

> [!WARNING]
> **Research preview. Support for custom models outside Hugging Face Transformers is limited.** The reference model is [Nanbeige4-3B-Base](https://huggingface.co/Nanbeige/Nanbeige4-3B-Base) on H100.
>
> Other training frameworks may need changes to how they expose attention, position IDs or the output head. The [custom PyTorch adapter](#other-models-experimental) is experimental. Compare its results against your model’s native forward pass before using it in a training loop. We’re working on a more model-agnostic API.

## Installation

Requires Python 3.12+.

```bash
uv add flash-core-eval
# or
pip install flash-core-eval==0.1.0b1
```

For FlashAttention 4 on NVIDIA Hopper GPUs, install the `hopper` extra instead.

```bash
uv add 'flash-core-eval[hopper]'
# or
pip install 'flash-core-eval[hopper]==0.1.0b1'
```

## Use it in your training loop

Bind your live Hugging Face model and tokenizer once. Use `project="head"` only when the model returns the output head's logits directly. For scaling, softcapping or other final operations, [declare the complete projection](docs/usage.md#output-projection). Use [`attention="standard"`](docs/usage.md#attention-and-rotary-positions) for compatible causal substitution or `attention="native"` for independent causal rows. Evaluate between training steps. Pause other forwards that share the model or the Transformers registries during interception.

```python
from flash_core_eval import FlashCoreEval, ModelAdapter

adapter = ModelAdapter(model, tokenizer, attention="standard", project="head")
evaluator = FlashCoreEval(adapter, max_per_task=128, batch_size=96)
evaluator.prepare_eval()  # Optional. The first evaluate() can prepare the plan.

# At each evaluation step
result = evaluator.evaluate()
result.print_summary()

# At the end of training
evaluator.evaluate_full().print_summary()
```

`batch_size` is required. It limits model inputs per forward on each data-parallel replica. You can also set [per-task limits](docs/usage.md#evaluate-successive-checkpoints). `max_per_task` caps the sample from each task. `evaluate_full()` ignores the cap and uses full-vocabulary scoring.

Installation downloads no CORE data. The first preparation using the stock dataset downloads the full CORE archive even for a subset. The default cache is `~/.cache/flash-core-eval/`. Set `FCE_CACHE_DIR` to change it.

### Try Nanbeige on one H100

This example requires the `hopper` extra and Hugging Face Transformers (`uv add transformers`). Load the reference model in BF16. The evaluator selects attention automatically when it prepares the batches.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from flash_core_eval import FlashCoreEval, ModelAdapter

name = "Nanbeige/Nanbeige4-3B-Base"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(
    name, dtype=torch.bfloat16, attn_implementation="sdpa"
).to("cuda")

adapter = ModelAdapter(model, tokenizer, attention="standard", project="head")
evaluator = FlashCoreEval(adapter, max_per_task=128, batch_size=96, max_seq_len=4096)
evaluator.prepare_eval()
evaluator.evaluate().print_summary()
```

On a compatible H100, batches with nonempty answer branches use sparse FlashAttention 4. Other batches use causal variable-length FlashAttention 4. If the optimized kernels are unavailable during preparation, the evaluator warns and uses portable attention. For a timed comparison on identical inputs, use the [benchmark runner](#run-the-comparison).

[Usage guide](docs/usage.md) · [Multi-GPU training](docs/usage.md#device-and-parallel-training) · [H100 settings](docs/usage.md#h100-comparison)

## How fast?

### Framework comparison · 506 questions

This [historical comparison](docs/usage.md#replay-the-original-sample) ran Nanbeige4-3B-Base on one H100 with BF16 model computation, FP32 scoring and a 4,096-token context limit. Each evaluator saw the same 23 questions per task across 22 tasks.

> **Automatic batch sizing is on the roadmap.** For this release, `FlashCoreEval` requires an explicit `batch_size`. The [release benchmark](benchmarks/configs/release.toml) uses `batch_size=96`.

The original comparison used an experimental automatic batch sizing algorithm that has since been removed. Flash processed 506 questions in eight forwards, averaging 63.25 questions per forward. Harness and LightEval used a fixed limit of eight rows per forward. Each nanochat forward grouped the answers to one question.

![Historical comparison on 506 questions using one H100. Flash used automatic batching (now removed) and reached 115.6 questions/s with preparation (new plan) and 129.7 questions/s when prepared (reused plan). Harness and LightEval used B=8.](assets/throughput.png)

**End-to-end evaluation latency for all 506 questions**

Each time is the median of four timed rounds after one warmup, with the model and dataset already loaded. Both modes run the model on all 506 questions, score the answers and return the results.

- **With preparation (new plan)** — The timer includes building the evaluation plan. For Flash, this includes grouping inputs into batches.
- **Prepared (reused plan)** — The timer starts with the plan already built. The evaluator recomputes every prediction, as it would at the next training checkpoint.

<div align="center">

| Evaluator | Latency<br>New plan | Latency<br>Reused plan | Flash speedup<br>Reused plan | Est. TFLOP/s<br>Reused plan |
| :--- | ---: | ---: | :---: | ---: |
| nanochat | 16.414 s | 16.096 s | 4.13× | 280.4 |
| LightEval | 13.743 s | 12.115 s | 3.10× | 377.5 |
| LM Evaluation Harness | 9.456 s | 7.846 s | 2.01× | 368.8 |
| **Flash CORE Eval** | **4.377 s** | **3.902 s** | — | **449.2** |

</div>

For each round, we divided each evaluator’s prepared latency by Flash’s prepared latency. **Flash speedup** is the median of those four ratios. **Estimated TFLOP/s** uses the median prepared latency.

The measured Flash configuration used [shared-prefix attention](docs/usage.md#use-the-optimized-settings-in-training) with FlashAttention 4 and returned individual answers.

Compared with nanochat, Flash CORE Eval used **61% fewer FLOPs per question** and sustained **60% more FLOPs per second**. [Both estimates](docs/usage.md#what-the-numbers-mean) include attention and padding.

![Estimated work per question and compute rate on one H100 for prepared evaluations (reused plan). With automatic batching (now removed), Flash CORE Eval used 3.46 TFLOP per question at 449.2 TFLOP/s, compared with nanochat’s 8.92 at 280.4.](assets/tflops.png)

Mixed precision can change close calls. Flash and nanochat disagreed on 9 of 506 questions. The centered subset score moved by +0.52 percentage points.

### Scaling across GPUs · 506 questions

For the data-parallel runs, each GPU handled its share of the 506 questions with a limit of 96 inputs per forward. With a reused plan, returning aggregate scores took **3.92 s on one H100 and 1.00 s on four**.

![Prepared evaluations (reused plan) on one, two and four H100s reached 129.2, 254.5 and 505.3 questions per second.](assets/Flash-CORE-Eval-scaling.png)

### Throughput by batch size · 1,024 questions

This earlier sweep used **fixed batch limits** and **prepared evaluations only (reused plan)**. The release candidate’s 1,024-question validation is pending.

Each point uses the median of three rounds on the same 1,024 questions across all 22 tasks. At `B=8`, Flash processed eight inputs per forward and needed 128 forwards, yielding **106.5 questions/s**. At `B=128` it reached **121.4 questions/s**.

![Throughput for prepared evaluations (reused plan) on 1,024 questions by fixed batch limit. Flash reached 106.5 questions/s at B=8 and 121.4 at B=128. Native BF16 Harness and LightEval reached 71.7 and 45.3 at B=16.](assets/batch-throughput.png)

Harness and LightEval ran out of memory at 16 with FP32 normalization. Both completed at 16 with native BF16 normalization. At 32, the full vocabulary tensors still exceeded the available memory. LightEval failed in the output projection and Harness in `log_softmax`. Flash projects only the positions needed for scoring.

[Batch measurements and methodology](docs/usage.md#batch-size-study)

### Run the comparison

The `bench` extra installs Hugging Face Transformers only. To compare frameworks, follow the [benchmark setup](docs/usage.md#setup) from a repository checkout. The runner defaults to Nanbeige4-3B-Base. For Harness and LightEval the public comparison uses FP32 normalization. [Native normalization](benchmarks/README.md#external-normalization) is available for controlled studies.

```bash
python -m benchmarks.run --questions 506
python -m benchmarks.run --questions 1024
python -m benchmarks.run --full
```

`--questions` sets the total sample size. All three commands use the [release grid](benchmarks/configs/release.toml) with fixed batch limits of 96 inputs for Flash and eight rows for Harness and LightEval. The [historical sample](docs/usage.md#replay-the-original-sample) and [batch sweep](docs/usage.md#batch-size-study) used separate frozen selections.

## Other models (experimental)

The reference Hugging Face path uses a Llama-style decoder with default RoPE, grouped-query attention and a linear vocabulary head. Packed evaluation also needs each attention layer to use the Transformers attention registry. Loading a model with `AutoModelForCausalLM` alone does not establish compatibility.

For [TorchTitan](docs/usage.md#torchtitan) and [nanochat](docs/usage.md#nanochat), pass the eager model and tokenizer to the corresponding binding.

For a custom PyTorch model, the experimental `ModelAdapter` takes paths relative to your eager module. Here each block calls `attention_fn` after applying RoPE. The model reads a static RoPE cache with positions along the first dimension and returns the linear head output directly from `forward()`.

```python
from flash_core_eval import FlashCoreEval, ModelAdapter

adapter = ModelAdapter(
    attention="blocks.*.attn.attention_fn",
    rope="rope_cache",  # Or ("cos", "sin") for separate tables
    lm_head="output",
)
evaluator = FlashCoreEval(model, tokenizer, adapter=adapter, max_per_task=128, batch_size=96)
evaluator.prepare_eval()
evaluator.evaluate().print_summary()
```

For a structured output or transformed logits, supply [`project(head, hidden)`](docs/usage.md#custom-pytorch-models) to reproduce the native projection on selected states.

If you’re integrating a different architecture, we’d like to see how your model calls attention, supplies positions and computes final logits. A small example of those three operations will help us simplify the API while keeping the model’s own forward pass in control.

## What ships in the wheel?

The Python wheel contains **7,961 lines of code** across the evaluator, dataset tools and FA4 shared-prefix attention. Optional kernels, Rust utilities, benchmarks and tests stay in the repository.

![Source lines by directory. The wheel includes 5,876 lines in flash_core_eval, 1,085 in dataset and 1,000 in shared-prefix attention. Optional components account for 3,072 lines and development code for 12,071.](assets/source-lines.png)

[How lines are counted](docs/usage.md#source-line-counts)

## References

- [DataComp-LM](https://arxiv.org/abs/2406.11794) and [nanochat’s CORE implementation](https://github.com/karpathy/nanochat/blob/92d63d4e8bb4df75c3b71618f31ddde2378b2bcd/nanochat/core_eval.py) for the evaluation protocol.
- [PyTorch](https://pytorch.org/) and [FlashAttention](https://github.com/Dao-AILab/flash-attention) for the model and attention kernels.
- [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) and [LightEval](https://github.com/huggingface/lighteval) for the framework comparisons.
- [ManyTools](https://manytools.org/hacker-tools/ascii-banner/) for the ASCII banner.

Thanks to everyone who built and open-sourced these projects. The H100 experiments ran on [Modal](https://modal.com/).

If Flash CORE Eval makes it into your training loop, a mention in your write-up would be lovely :)

```bibtex
@misc{testard2026flashcoreeval,
  author = {Testard, Arthur},
  title  = {{Flash CORE Eval}: fastest open-source framework for {CORE} evaluation during {LLM} pretraining},
  year   = {2026},
  url    = {https://github.com/art-test-stack/flash-core-eval}
}
```

## License

[MIT](LICENSE). Upstream dependencies retain [their own licenses](kernels/shared_prefix_attention/NOTICE.md).
