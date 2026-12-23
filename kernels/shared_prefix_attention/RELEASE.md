# Shared-prefix attention release procedure

The proposed public repository is `ai-testack/shared-prefix-attention`, repository type `kernel`, version branch `v1`, release label `v1-rc1`. The official uploader places the kernel card on `main` and artifacts on the version branch. Publication requires the owner's separate approval and HF kernel creation permission. Namespace identity alone does not establish that permission.

## Historical qualification

The artifact recorded in [QUALIFICATION.json](QUALIFICATION.json) was tested using the official local loader outside the source checkout and the installed evaluator wheel. Its Python implementation files match the recorded source revision byte for byte. `QUALIFICATION.json` records those hashes, the built files and tested configurations. Real H100 runs covered BF16 D=128, MHA, GQA, multiple independent roots, root isolation and TP local head counts 10/2, 28/4 and 14/2.

The existing artifact came from the official builder's generated `setup.py build_kernel` development workflow. Its metadata records source and builder provenance but lacks the Nix-generated file digest. HF documentation says development builds from this workflow must not be uploaded. A Nix release build with its generated digest, checked provenance and compatible layout is still required. [Official development-build restriction](https://huggingface.co/docs/kernels/builder/local-dev) · [Required metadata and repository type](https://huggingface.co/docs/kernels/kernel-requirements)

## Build and inspect before upload

Use an isolated Linux Nix environment with the HF binary cache configured. The tracked `flake.lock` pins the official builder. Do not replace the clean release build's metadata with metadata copied from a development build. Commit the reviewed source and lockfile before building so provenance identifies the actual clean tree.

```sh
cd kernels/shared_prefix_attention
kernel-builder check-config .
kernel-builder list-variants .
kernel-builder build-and-copy --max-jobs 1 --cores 2 -L .
test -f build/torch-cuda/metadata.json
kernel-builder check-builds .
```

The command syntax was checked against the pinned official builder. The single `torch-cuda` noarch variant is SM90-only. Torch 2.11/CUDA 12.8 is the qualified execution stack. The variant name itself does not establish compatibility with every Torch or CUDA version.

Run the digest check before importing or uploading the variant. Set `VERIFY_PYTHON` to the Python executable in a separate CPU verification environment with `kernels==0.19.1`. The accelerator environment retains the qualified 0.14.0 loader.

The checked-in `QUALIFICATION.json` describes the earlier payload and will reject this revision. Preserve it. Set `QUALIFICATION` to a separately reviewed manifest for the exact build source. A successful digest check alone does not qualify a release.

```sh
"$VERIFY_PYTHON" -I verify_release.py build/torch-cuda "${QUALIFICATION:?}" "$(git rev-parse HEAD)"
```

Record the returned `metadata_sha256` for the post-upload check. The verifier uses the official digest implementation to validate the variant file set, both provenance commits and the tested implementation bytes. Differences in the executable payload require fresh accelerator qualification. Different generated loader glue also needs isolated import and dispatch verification.

Keep the Nix-produced card and variant directory together for upload. Include the repository root `LICENSE` (MIT) and upstream attribution in the card/source release. Keep all upstream prerequisites separately installed using `requirements.txt`. Pin the candidate's source revision, builder revision, generated file digest and all prerequisite versions in the review record.

Official `kernel-depends` can reuse Hub exports, but this implementation imports the pinned FA4 CuTe internals. Replacing the explicit upstream wheel with the stock HF export requires an API contract and compatibility verification. The existing candidate keeps those dependencies explicit.

## Publication operation after approval

Run the upload command below from the repository root.

Proposed visibility is public. Omit `--private` only after that visibility is approved. The uploader may require HF account approval to create kernel repositories. Requesting or changing account permissions is a separate external action.

```sh
kernel-builder upload kernels/shared_prefix_attention \
  --repo-id ai-testack/shared-prefix-attention --repo-type kernel \
  --branch v1 --output-json publication-receipt.json
```

Resolve the version branch to the immutable commit after upload. The upload receipt records the branch and URL.

```sh
python -I - <<'PY'
from huggingface_hub import HfApi

print(HfApi().kernel_info("ai-testack/shared-prefix-attention", revision="v1").sha)
PY
```

Use the full commit in reproducible examples and final verification. The source release should include the reviewed card, build files, lockfile, requirements, license, attribution and custom implementation. Uploaded artifacts must exclude checkpoints, prepared CORE inputs, credentials and experimental logs.

## Clean-cache verification after approval

The pinned loader requires `trust_remote_code=True` for the fixed personal repository. Its list form does not implement newer repository-allowlist semantics. The isolated Linux environment must install the exact prerequisites and the released evaluator wheel outside the checkout. Use a new empty HF cache, no local source on `PYTHONPATH`, and no `CORE_EVAL_LOCAL_KERNELS` override for the download check.

Repeat the digest check above on the downloaded variant with `--expected-metadata-sha256` set to the recorded hash before importing any downloaded code. Then load the immutable revision with the pinned runtime loader.

Set `KERNEL_REVISION` to the captured immutable upload commit. Confirm downloaded source hashes, generated metadata digest and installed dependency versions before executing. The clean-cache download and import are only the first check. Complete a genuine H100 sparse dispatch with captured real Q/K/V, then run the installed evaluator on the frozen real CORE smoke subset, preserving exact tokenization, scored spans, full question coverage, finite outputs and backend identity. Reuse the pre-publication root/sibling isolation checks and D=128 MHA/GQA diagnostics. Record artifact loading, first-use JIT, warmup and timed evaluation separately. Retain finite numerical differences as measured outcomes.

For the installed evaluator, point `CORE_EVAL_LOCAL_KERNELS` to the downloaded immutable snapshot only after the standalone Hub load succeeds. This keeps artifact resolution outside runtime evaluation while letting the wheel use those exact bytes. Confirm genuine custom dispatch and absence of a local-source import. Download or import alone does not establish GPU execution.

D=64 release dispatch, expanded software compatibility and sharded vocabulary normalization remain outside the initial claim. Public upload, Nix release artifact and clean-cache Hub execution are genuine remaining release requirements.
