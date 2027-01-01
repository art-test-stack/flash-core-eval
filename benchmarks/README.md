# Compare CORE evaluators

After [setup](../docs/usage.md#setup), run from the repository root.

```bash
python -m benchmarks.run --questions 506
python -m benchmarks.run --full --checkpoint /path/to/model --project head --attention standard --evidence results.jsonl
```

The pinned preset declares direct head logits and standard causal attention. Other model IDs and local
checkpoints require both `--project head` and `--attention standard` or
`--attention native`. Use the CLI for direct logits. Standard permits compatible
causal substitution. Native keeps the decoder attention on independent rows. For transformed outputs use the Python runner below
with a [projection callback](../docs/usage.md#output-projection).

The [release settings](configs/release.toml) use one shared model and one tokenized
workload. Each CLI round times preparation plus scoring (`fresh`), then scoring
with the same plan (`reused`). Tokenization and model loading are outside both.
Use `--engine` to select providers. Each configuration emits one JSON record.

## Compare a live model

Pass a bound model adapter and a prepared dataset to the same runner.

```python
from benchmarks.run import benchmark

rows = benchmark(
    adapter, dataset,
    {"nanochat": None, "flash": [32, 64, 128], "harness": [8, "auto:4"], "lighteval": [8, "auto"]},
    warmups=1, repeats=1, checkpoint=checkpoint_id, evidence="results.jsonl",
)
```

This warms up on one question per task and times one prepared pass. It keeps
left crops with intact targets and excludes whole questions with empty targets.
Reuse the evidence path and checkpoint identity to skip completed configurations.
Older records without the declarations require a new evidence file. The runner
checks attention mode, native attention implementation and callback use. Include
the specific callback semantics in the checkpoint identity when they change.
CUDA OOMs are recorded and retried on the next invocation.

## External normalization

nanochat scores all options of one question per forward. The runner reports
speedups and decision changes against it when included. Harness and LightEval
receive identical token splits and handle their own batching. Automatic probes
count toward latency. Normalization defaults to FP32 for both providers.
Pass `softmax_dtype="native"` to use their model output dtype. Both return
greedy match flags. Only nanochat and Flash return individual greedy token IDs.
