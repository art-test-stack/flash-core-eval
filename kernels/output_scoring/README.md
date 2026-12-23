---
library_name: kernels
license: mit
tags:
- kernels
---

# output-scoring (K5 — project configuration only, no build performed)

Official [HF Kernels](https://huggingface.co/docs/kernels) (kernel-builder)
project for the output-scoring ops (S2a + S2b, contracts C4/C6, TODO §10/§11 K5).
This change adds **project-root configuration only**: `build.toml`, `flake.nix`,
`flake.lock`, the `torch-ext/` registration skeleton and this card. No build, no
upload, no Hub access was performed.

## Logical ops and backend

Single compiled backend — CUDA (`cuda/candidate_scores.cu`), exposed through the
dev host binding `cuda/output_scoring.py`:

- `candidate_scores(hidden, weight, bias?, states, targets, valid_vocab, softcap, compute_dtype, output_dtype)`
  -> `(logits (E,), err (1,))` — S2a rank-only candidate projection, one launch,
  no full-vocab projection, no LSE.
- `state_lse(hidden, weight, bias?, valid_vocab, softcap, compute_dtype, output_dtype)`
  -> `lse (S,)` — S2b ONE streamed full trimmed-vocab online LSE per unique
  predictor state, no full logits materialized.
- `state_argmax(...)` -> `argmax (S,)` int64 — S2b streamed native LM argmax,
  first index wins exact ties, no repeated transformer pass.

## Layout (per official writing-kernels doc + pinned examples)

```text
output_scoring/
├── build.toml                  # edition 6, version 1, license MIT, backends ["cuda"]
├── flake.nix                   # kernel-builder.lib.genKernelFlakeOutputs { inherit self; path = ./.; }
├── flake.lock                  # pins kernel-builder (copied from pinned example)
├── CARD.md                     # builder-filled card template (upstream skeleton)
├── README.md                   # this card
├── torch-ext/
│   ├── torch_binding.h/.cpp    # TORCH_LIBRARY registration skeleton (registration.h is builder-generated)
│   └── output_scoring/__init__.py  # python glue: candidate_scores/state_lse/state_argmax via generated ._ops
├── cuda/                       # backend subtree (S2a/S2b-owned, untouched)
└── tests/                      # backend tests (untouched)
```

`build.toml` follows the upstream `kernels-community` `relu` compiled
pattern: `[general]` (name/version/edition 6/license/backends `["cuda"]`) +
`[general.hub].repo-id` + `[torch] src` (the torch-ext binding) + one
`[kernel.candidate_scores]` section with `language = "cpp-cuda"`,
`depends = ["torch"]`, `src = ["cuda/candidate_scores.cu"]`. `cuda-capabilities`
is intentionally unset (builder default = all supported capabilities, per the
docs).

## Backend status (accurate; no support claims)

- **CUDA (this project):** source-only / experimental. The `.cu` follows the
  pinned `relu_cuda` conventions and its CPU/torch-mirror tests pass (see
  `cuda/README.md`), but **no CUDA build or execution was performed or
  authorized on this host (no GPU, no nvcc)** — all hardware results are
  pending, not passed. The kernel-builder build itself is pending (no Nix /
  nvcc here). The streamed-vocab reduction is a hypothesis; no throughput is
  claimed until measured on hardware.

## Provenance / pins

- Official docs: https://huggingface.co/docs/kernels/builder/writing-kernels
- [Upstream examples](https://github.com/huggingface/kernels-community) include `relu` for compiled kernels, `metal-flash-sdpa` for Metal and `flash-attn4` for CuTe DSL.
- [flake.lock](flake.lock) pins the kernel builder used by the upstream Metal example. The builder defines the schema in `kernels-common/src/config/v6.rs`.
- License: [MIT](../../LICENSE).

## Validation performed (schema-only, portable commands)

```bash
# 1) TOML syntax
python -c \
  "import tomllib; tomllib.load(open('kernels/output_scoring/build.toml','rb')); print('tomllib OK')"

# 2) Official schema validation via the installed kernels package (0.19.1)
python -c \
  "from kernels._rust import Build; b = Build.open('kernels/output_scoring'); \
   print('Build.open OK, backends =', [str(x) for x in b.general.backends])"
```

Actual outputs are recorded in the K5 PR description / final report. Reference
examples (`relu`, `metal-flash-sdpa`, `flash-attn4`) validate OK with
the same command.

## Pending (not done here)

- Any build (`kernel-builder build` / `nix build`) — needs Nix + nvcc; absent here.
  A build-only `nvcc` compile check of `cuda/candidate_scores.cu` (no GPU needed)
  is prepared but not run.
- CUDA GPU execution/parity (prepared GPU tests in `tests/test_output_scoring.py` skip without a device).
- Hub namespace authorization + repo creation for `art-test-stack/output-scoring`; no upload performed.
- Runtime loading contract (`get_kernel(owner/repo, revision=<sha>)` /
  `get_local_kernel` + `LOCAL_KERNELS`) — integration task I2/K5.
- Build-time reconciliation of `cuda/candidate_scores.cu`'s `PYBIND11_MODULE`
  with the builder's `TORCH_LIBRARY` registration (noted in `torch-ext/torch_binding.cpp`).
