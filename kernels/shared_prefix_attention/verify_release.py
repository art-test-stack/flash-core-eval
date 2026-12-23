"""Verify a CUDA noarch variant produced by the official Nix build, without loading it."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from kernels._rust import Digest, Metadata


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(variant, qualification, source_revision, expected_metadata_sha256=None):
    if not re.fullmatch(r"[a-f0-9]{40}", source_revision):
        raise ValueError("the approved source commit must be a full Git SHA")
    metadata_path = variant / "metadata.json"
    metadata_sha256 = sha(metadata_path)
    if expected_metadata_sha256 is not None and metadata_sha256 != expected_metadata_sha256:
        raise ValueError("metadata differs from the reviewed local Nix build")
    metadata = Metadata.read_from_file(metadata_path)
    if metadata.digest is None:
        raise ValueError("missing official kernel digest")
    metadata.digest.validate(Digest.hash_variant(metadata.digest.algorithm, variant))

    raw = json.loads(metadata_path.read_text())
    qa = json.loads(qualification.read_text())
    backend = raw["backend"]
    if (raw["name"] != qa["proposed_repo_id"].split("/")[-1] or raw["version"] != qa["kernel_version"]
            or raw["license"] != "MIT" or backend["type"] != "cuda" or backend["archs"] != ["9.0"]):
        raise ValueError("kernel name, version, license or hardware does not match the RC")
    if raw["provenance"]["kernel"] != dict(commit=source_revision, dirty=False):
        raise ValueError("artifact provenance does not match the approved clean source")
    builder = raw["provenance"]["kernel-builder"]
    if builder["commit"] != qa["builder_revision"] or builder["dirty"] is not False:
        raise ValueError("artifact provenance does not match the pinned clean builder")

    for name, expected in qa["implementation_sha256"].items():
        if sha(variant / name) != expected:
            raise ValueError(f"{name} differs from the H100-qualified executable payload")
    return {"metadata_sha256": metadata_sha256, "source_revision": source_revision,
            "builder_revision": builder["commit"], "variant": variant.name,
            "recorded_payload_files": len(qa["implementation_sha256"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", type=Path)
    parser.add_argument("qualification", type=Path)
    parser.add_argument("source_revision")
    parser.add_argument("--expected-metadata-sha256")
    args = parser.parse_args()
    record = verify(args.variant, args.qualification, args.source_revision, args.expected_metadata_sha256)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
