# Upstream acknowledgments

The shared-prefix branch predicate, sparse tile construction and host metadata binding in this project are distributed under the repository’s [MIT license](../../LICENSE).

The implementation calls independently installed FlashAttention primitives and relies on their matrix multiplication, online softmax, grouped-query packing and sparse execution. Upstream files are supplied by their separately installed distributions.

| Dependency | Pinned research identity | License reference |
| --- | --- | --- |
| FlashAttention | `flash-attn-4==4.0.0b30` | [BSD-3-Clause](https://github.com/Dao-AILab/flash-attention/blob/9d61d35ba876834539af7df369fbabef1ad1e5d7/LICENSE) |
| HF stock FA4 source inspected for API correspondence | `kernels-community/flash-attn4` | [Stock kernel project](https://github.com/huggingface/kernels-community/tree/4003e9fbc75c7c769d32ba85c3d3c3c677159ea3/flash-attn4) |
| Quack | `quack-kernels==0.6.4` | [Apache-2.0](https://github.com/Dao-AILab/quack/blob/main/LICENSE) |
| NVIDIA CuTe DSL | `nvidia-cutlass-dsl==4.6.2` and matching 4.6.2 library wheels | [NVIDIA CuTe DSL license](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/license.html) |
| HF kernel builder | [Builder lockfile](flake.lock) | [Builder license](https://github.com/huggingface/kernels/blob/cc2f64bb00ee6ba65331972d9adf8e31c941c985/LICENSE) |

NVIDIA's core CUTLASS project uses BSD-3-Clause, while its CuTe DSL subtree has separate terms. The installed DSL wheel's license and notices govern that prerequisite. Publication of this project's custom source does not relicense its dependencies. The release payload excludes upstream wheels, checkpoints, prepared CORE inputs and experimental logs.
