# Flash CORE Eval roadmap

## Release validation

- [ ] **Q-H100** — Validate the release candidate on 1,024 questions across all 22 tasks using the [release grid](benchmarks/configs/release.toml). Record the commit, environment, workload digest and batch limits. Report fresh and reused plan timings separately.
- [ ] Compare predictions, greedy tokens and centered scores against grouped nanochat. Report numerical qualification against the independent native reference separately from speedups. Keep historical automatic batching results distinct from fixed-batch release results.

## Research

### R4 — Validate pretraining learning curves and model rankings (planned)

**Research question:** Does optimized Flash CORE Eval preserve the progress and relative performance of models measured by nanochat throughout pretraining?

- Evaluate successive GPT-Lab checkpoints from multiple runs with both evaluators. Freeze questions, few-shot prompts and scoring spans across checkpoints and runs. Compare runs at matched training budgets.
- At each checkpoint, report signed centered score drift (Flash minus nanochat), per-task drift and prediction disagreement rates. Report the standard deviation of drift over time and the error in each successive score change (the difference between consecutive drifts).
- Measure Spearman rank correlation across checkpoints within each run and the pairwise ranking reversal rate between runs at matched budgets. Report ties separately and show how reversals vary with the nanochat score gap.
- Repeat with independently sampled question sets at fixed per-task counts, keeping each set paired and frozen as above. Compare evaluator differences in scores and score changes with nanochat’s sampling variability across sets.

**Deliverable:** Paired learning curves and a summary of when evaluator choice changes conclusions about training progress or which model performs better.

### R3 — Compare sampling estimators

- [ ] Extend the existing CPU fixture study to trained checkpoints. Compare seeded random and nested embedding-stratified samples across several seeds at matched per-task caps or compute budgets.
- [ ] Use frozen full-population prompts and compare estimates with full CORE. Report bias, variance, RMSE, interval coverage where estimable, runtime and per-task results. Evaluate cap-dependent few-shot prompts separately.

## Model integration and batching

- [ ] Improve portability beyond the reference models. Check attention, positions and output transformations against each model’s native forward pass before using packed evaluation in training.
- [ ] Revisit automatic batch sizing. The current API requires an explicit `batch_size`.
- [ ] Simplify data loading, scoring, kernel wrappers and tests once an end-to-end baseline is available for comparison.

## Kernel qualification and distribution

Check existing evidence before scheduling any new runs. Use the [common benchmark runner](benchmarks/README.md) and distinguish source, build, dispatch and numerical checks.

- [ ] **K1/K2, S2, I1/I2** — Identify gaps in Hopper parity evidence for masked and sparse FA4, candidate projection and exact conditional scoring. Verify both isolated kernels and evaluator dispatch against the Torch reference.
- [ ] **K4b / Q-METAL** — Complete isolated Metal parity and timing checks. Qualify the ahead-of-time build when the toolchain permits. Keep these results separate from the M2 end-to-end measurements.
- [ ] **K5** — Resolve packaging per backend. Verify local builds, exported signatures, ABI compatibility, loading and model parity before publishing artifacts.
- [ ] **K3b — awaiting design approval.** Decide whether to implement the FA3 two-range forward pass, its `fwd_packed` interface, supported configurations and handling of multiple prefix groups. See the [FA3 proposal](https://github.com/art-test-stack/gpt-core-eval/blob/c3c57fbfce077b5ec36b5f9ad35d862a8934ff47/TODO.md#L526-L530).

## Working constraints

- Follow [AGENTS.md](AGENTS.md) for resource limits, reviews and verification. Remote compute, CUDA execution and publication require explicit approval. Verify redistribution rights for each task before sharing dataset artifacts.
- Keep stock CORE rendering, scoring and aggregation intact. Treat sampling estimators as opt-in. Preserve training state and restore temporary model changes even if evaluation fails.
- See the [original implementation plan](https://github.com/art-test-stack/gpt-core-eval/blob/c3c57fbfce077b5ec36b5f9ad35d862a8934ff47/TODO.md) for task IDs, design decisions, acceptance criteria and historical handoffs. Current usage is documented in the [usage guide](docs/usage.md).
