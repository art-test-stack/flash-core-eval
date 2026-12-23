"""Canonical rank sidecar wire format shared with the offline builder."""
import hashlib
import json
from typing import Sequence

RANK_SCHEMA_VERSION = 1
RANK_COLUMNS = ["task", "question_id", "stratum", "rank"]


def canonical_rank_bytes(row: dict) -> bytes:
    return (
        json.dumps({k: row[k] for k in RANK_COLUMNS}, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def rank_content_hash(rows: Sequence[dict]) -> str:
    """sha256 over canonical rank rows sorted by (task, rank) — R1-compatible."""
    h = hashlib.sha256()
    h.update(
        json.dumps({"schema_version": RANK_SCHEMA_VERSION, "columns": RANK_COLUMNS},
                   separators=(",", ":")).encode("utf-8")
        + b"\n"
    )
    for row in sorted(rows, key=lambda r: (r["task"], r["rank"])):
        h.update(canonical_rank_bytes(row))
    return "sha256:" + h.hexdigest()
