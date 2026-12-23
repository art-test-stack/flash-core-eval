---
library_name: kernels
license: mit
tags:
- kernels
---

# shared-prefix-attn (K5 — project configuration only, no build performed)

Official [HF Kernels](https://huggingface.co/docs/kernels) (kernel-builder)
project for the shared-prefix attention op (contract C5, TODO §9/§11 K5). This
change adds **project-root configuration only**: `build.toml`, `flake.nix`,
`flake.lock`, the `torch-ext/` registration skeleton and this card. No build,
no upload, no Hub access was performed.

## Logical op and backends

One logical op — `shared_prefix_attn(q, k, v, *, segments, positions, scale,
softcap, window)` over the original contiguous unique Q/K/V (contract C5) — with
two backend source trees:

- `metal/` — genuine native Metal shader (`shared_prefix_attn.metal`, entry
  points `sp_attn_{f32,f16,bf16}`) + torch-extension host (`metal_attn.mm`),
  compiled backend (`cpp-metal`). Dev binding: `metal/metal_attn.py`.
- [Shared-prefix attention for CUDA](../shared_prefix_attention/) is a separate
  torch-noarch project. The evaluator selects it through the existing FA4 backend.

## Project arrangement (coordinator decision — options in the PR description)

At `build.toml` **edition 6** a project has exactly ONE framework section:
`kernels-common/src/config/v6.rs` @ `huggingface/kernels` defines
`Build { general, #[serde(flatten)] framework: Framework, kernels }` with
`enum Framework { Torch, TorchNoarch, TvmFfi }`, and `[general].backends` only
accepts hardware backends (`cann/cpu/cuda/metal/neuron/rocm/tpu/xpu`). Probed
with the installed `kernels` 0.19.1 validator (`kernels._rust.Build.open`):

- `[torch]` + `[torch-noarch]` in one file -> `ValueError: ... unknown field `torch-noarch``
- `backends = ["torch-noarch"]` -> `ValueError: ... Unknown variant torch-noarch. Expected one of cann, cpu, cuda, metal, neuron, rocm, tpu, xpu`

So a compiled backend and a torch-noarch DSL **cannot** share one project.
Pinned examples agree: `kernels-community` `relu` (compiled, multi
backend: `[torch]` + `[kernel.*]` per backend) and `metal-flash-sdpa`
(`[torch]` + `[kernel.sdpa_metal]` `cpp-metal`) are compiled projects;
`flash-attn4` (CuTe DSL) is a separate `[torch-noarch]` project with
`backends = ["cuda"]` and no `[torch]` section.

This project builds the compiled Metal backend. The standalone
[CUDA package](../shared_prefix_attention/) owns its own source and schema.

## Layout (per official writing-kernels doc + pinned examples)

```text
shared_prefix_attn/
├── build.toml                  # edition 6, version 1, license MIT, backends ["metal"]
├── flake.nix                   # kernel-builder.lib.genKernelFlakeOutputs { inherit self; path = ./.; }
├── flake.lock                  # pins kernel-builder (copied from pinned example)
├── CARD.md                     # builder-filled card template (upstream skeleton)
├── README.md                   # this card
├── torch-ext/
│   ├── torch_binding.h/.cpp    # TORCH_LIBRARY registration skeleton (registration.h is builder-generated)
│   └── shared_prefix_attn/__init__.py  # python glue: shared_prefix_attn via generated ._ops
├── metal/                      # backend subtree (K4a-owned, untouched)
└── tests/                      # backend tests (untouched)
```

## Backend status (accurate; no support claims)

- **Metal (this project):** source-only / experimental. The shader + host were
  qualified on M2 only through the dev loop (`torch.mps.compile_shader`, see
  `metal/README.md`). The kernel-builder **AOT metallib build is pending** —
  this host has no Metal toolchain (`xcrun metal` needs the downloadable
  MetalToolchain component) and no Nix; no build was attempted here.
- **FA4 (separate noarch project):** source-only / experimental. The
  CuTe DSL is **JIT** (first-call compile must be timed separately from warm
  execution); SM90 execution is pending (no GPU/nvcc on this host).
- No performance or support claims are made for any backend.

## Provenance / pins

- Official docs: https://huggingface.co/docs/kernels/builder/writing-kernels
- [Upstream examples](https://github.com/huggingface/kernels-community) include `relu` for compiled kernels, `metal-flash-sdpa` for Metal and `flash-attn4` for CuTe DSL.
- [flake.lock](flake.lock) pins the kernel builder used by the upstream Metal example. The builder defines the schema in `kernels-common/src/config/v6.rs`.
- License: [MIT](../../LICENSE).

## Validation performed (schema-only, portable commands)

```bash
# 1) TOML syntax
python -c \
  "import tomllib; tomllib.load(open('kernels/shared_prefix_attn/build.toml','rb')); print('tomllib OK')"

# 2) Official schema validation via the installed kernels package (0.19.1)
python -c \
  "from kernels._rust import Build; b = Build.open('kernels/shared_prefix_attn'); \
   print('Build.open OK, backends =', [str(x) for x in b.general.backends])"
```

Actual outputs are recorded in the K5 PR description / final report. Reference
examples (`relu`, `metal-flash-sdpa`, `flash-attn4`) validate OK with
the same command; negative probes (mixed framework sections, `torch-noarch` as a
backend, edition 5, missing license) fail with the errors quoted above.

## Pending (not done here)

- Any build (`kernel-builder build` / `nix build`) — needs Nix + toolchains; absent here.
- Metal toolchain (`xcodebuild -downloadComponent MetalToolchain`) for AOT metallib.
- nvcc / CUDA GPU for FA4 SM90 qualification (build-only nvcc check possible when available).
- Hub namespace authorization + repo creation for `art-test-stack/shared-prefix-attn`
  (and the FA4 noarch sibling); no upload performed or authorized.
- Runtime loading contract (`get_kernel(owner/repo, revision=<sha>)` /
  `get_local_kernel` + `LOCAL_KERNELS` for pre-publication tests) — integration tasks I1/K5.
- Build-time reconciliation of `metal/metal_attn.mm`'s `PYBIND11_MODULE` with the
  builder's `TORCH_LIBRARY` registration (noted in `torch-ext/torch_binding.cpp`).
