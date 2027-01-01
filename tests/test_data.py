"""Deterministic small CPU tests for D2: runtime loading of rendered rows (C1),
the corebin v1 prepared cache (C2), stock tokenization semantics, cache-hit
bypass, invalidation, malformed-input rejection,
atomic/concurrent I/O, flat-record collation parity with layout (C3) and the
Python/Rust readers reading identical bytes to identical semantics.

Stock references (inspected): nanochat karpathy/nanochat@92d63d4e8bb4df75c3b71618f31ddde2378b2bcd
(nanochat/core_eval.py, nanochat/tokenizer.py) and art-test-stack/gpt-lab@3a2b132a442c0896edd6c2f976c3ca43e885bf5c
(src/gpt_lab/evaluate/core.py).

Run: PYTHONPATH=src:. python3.12 -m pytest tests/test_data.py -q
Rust build options and explicit artifact paths: see rust/README.md.

D3 integration is CPU-only, with no download or publication.
The pytest run itself stages the artifact with the real D1 builder (see
_d3_artifact below) and exercises staged artifact -> runtime -> prepared cache
-> Python/Rust readers + collation (tests at the bottom of this file).
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import shutil
import struct
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from flash_core_eval import data as D
from flash_core_eval.data import (
    DataError,
    RustUnavailableError,
    load_prepared,
    prepared_fingerprint,
    read_prepared,
    read_prepared_rust,
    resolve_artifact,
    write_corebin,
)
from flash_core_eval.layout import plan_ordinary

REPO = Path(__file__).resolve().parents[1]
RUST_EXTENSION = ".pyd" if sys.platform == "win32" else ".so"
RUST_LIBRARY = {"darwin": "libcorebin_py.dylib", "win32": "corebin_py.dll"}.get(
    sys.platform, "libcorebin_py.so")


# ---------------------------------------------------------------------------
# Tiny deterministic fixtures
# ---------------------------------------------------------------------------


class TinyTokenizer:
    """Char-level deterministic tokenizer with the stock nanochat protocol:
    ``tokenizer(texts, prepend=bos_id)`` prepends BOS, ``get_bos_token_id()``.
    """

    def __init__(self, name="tiny-char", revision="rev1"):
        self.name_or_path = name
        self.init_kwargs = {"revision": revision}
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.unk_token_id = 3
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"

    def core_eval_tokenizer_identity(self):
        return {"algorithm": "ord-plus-four-v1", "bos": self.bos_token_id}

    def __len__(self):
        return 128

    @property
    def vocab_size(self):
        return 128

    def get_bos_token_id(self):
        return self.bos_token_id

    @staticmethod
    def _id(ch: str) -> int:
        return ord(ch) + 4  # printable ASCII -> distinct ids >= 36... offset by 4

    def __call__(self, texts, prepend=None, append=None):
        out = []
        for t in texts:
            ids = [self._id(c) for c in t]
            if prepend is not None:
                ids = [prepend] + ids
            if append is not None:
                ids = ids + [append]
            out.append(ids)
        return out


def tok_ids(text: str, bos: int = 1) -> list[int]:
    return [bos] + [TinyTokenizer._id(c) for c in text]


def _canonical_rows_hash(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r, sort_keys=True, separators=(",", ":")).encode())
    return "sha256:" + h.hexdigest()


def make_artifact(root: Path, config: str, cap, rows: list[dict], tasks: list[dict]) -> Path:
    """Write a tiny C1 artifact: data/<config>/*.parquet + manifests/<config>.json."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    ddir = root / "data" / config
    ddir.mkdir(parents=True, exist_ok=True)
    cols = {c: [r.get(c) for r in rows] for c in D.COLUMNS}
    table = pa.table(
        {
            "task": pa.array(cols["task"], pa.string()),
            "question_id": pa.array(cols["question_id"], pa.string()),
            "source_index": pa.array(cols["source_index"], pa.int64()),
            "type": pa.array(cols["type"], pa.string()),
            "prompt": pa.array(cols["prompt"], pa.string()),
            "choices": pa.array(cols["choices"], pa.list_(pa.string())),
            "gold": pa.array(cols["gold"], pa.int64()),
            "full": pa.array(cols["full"], pa.string()),
            "demo_ids": pa.array(cols["demo_ids"], pa.list_(pa.string())),
            "delimiter": pa.array(cols["delimiter"], pa.string()),
        }
    )
    ppath = ddir / "train-00000-of-00001.parquet"
    pq.write_table(table, ppath)
    sha = D._sha256_file(ppath)
    manifest = {
        "schema_version": 1,
        "artifact": "core-eval stock CORE rendered dataset (contract C1) [tiny fixture]",
        "config": config,
        "cap": cap,
        "source": {
            "repo": "https://github.com/karpathy/nanochat",
            "revision": "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd",
            "evaluator_files": ["nanochat/core_eval.py", "scripts/base_eval.py"],
            "bundle_url": "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip",
            "content_hash": "fixture-bundle-hash",
        },
        "builder": {"name": "tiny-fixture", "version": 1},
        "columns": D.COLUMNS,
        "num_rows": len(rows),
        "tasks": tasks,
        "files": [{"path": f"data/{config}/train-00000-of-00001.parquet", "sha256": sha}],
        "fingerprint": "fixture-fp-" + hashlib.sha256(_canonical_rows_hash(rows).encode()).hexdigest()[:16],
        "fingerprint_kind": "content fingerprint (fixture)",
        "content_sha256": _canonical_rows_hash(rows),
        "redistribution_status": "test fixture",
    }
    mdir = root / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / f"{config}.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return root


def choice_pair(root, tok, options):
    """Two competing answers to a single prompt, with the original option order."""
    row = dict(tiny_rows()[0], prompt="Q", choices=["Q" + option for option in options], gold=0)
    task = dict(TINY_TASKS[0], N_t=1, n_selected=1, random_baseline=0.5)
    art = make_artifact(root / "pair", "cap16", 16, [row], [task])
    return load_prepared(art, "cap16", tokenizer=tok, cache_dir=root / "cache")


def tiny_rows() -> list[dict]:
    """Two mc questions, one schema question, one lm question (C1 rows)."""
    rows = [
        # mc: rendered per-option prompts share the stem prefix
        dict(task="mcq", question_id="mcq/0", source_index=0, type="mc",
             prompt="Q0? ", choices=["Q0? A", "Q0? B", "Q0? C"], gold=1, full="",
             demo_ids=[], delimiter=" "),
        dict(task="mcq", question_id="mcq/1", source_index=1, type="mc",
             prompt="Q1? ", choices=["Q1? x", "Q1? yy"], gold=0, full="",
             demo_ids=["mcq/0"], delimiter=" "),
        # schema: rendered options share the continuation suffix
        dict(task="schemaq", question_id="schemaq/0", source_index=0, type="schema",
             prompt="", choices=["ctx1 cont", "ctx2 cont"], gold=0, full="",
             demo_ids=[], delimiter=" "),
        # lm: prompt without continuation, full with continuation
        dict(task="lmq", question_id="lmq/0", source_index=0, type="lm",
             prompt="ctx", choices=[], gold=-1, full="ctx ans",
             demo_ids=[], delimiter=" "),
    ]
    return rows


TINY_TASKS = [
    dict(task="mcq", type="mc", dataset_uri="mcq.jsonl", N_t=2, n_selected=2, random_baseline=0.4),
    dict(task="schemaq", type="schema", dataset_uri="schemaq.jsonl", N_t=1, n_selected=1, random_baseline=0.5),
    dict(task="lmq", type="lm", dataset_uri="lmq.jsonl", N_t=1, n_selected=1, random_baseline=0.0),
]


@pytest.fixture()
def artifact(tmp_path) -> Path:
    return make_artifact(tmp_path / "art", "cap16", 16, tiny_rows(), TINY_TASKS)


@pytest.fixture()
def tok():
    return TinyTokenizer()


@pytest.fixture()
def prepared(artifact, tok, tmp_path):
    return load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")


def expected_prepared(tok: TinyTokenizer):
    """Hand-computed expected flat rows for tiny_rows() (uncropped)."""
    bos = tok.get_bos_token_id()
    out = []
    # mcq/0: options Q0? A / Q0? B / Q0? C share prefix "Q0? " -> 5 tokens incl bos
    cp = len(tok_ids("Q0? "))
    for i, ch in enumerate(["A", "B", "C"]):
        ids = tok_ids(f"Q0? {ch}")
        out.append(dict(qid="mcq/0", task="mcq", option=i, kind="mc", ids=ids,
                        s=cp, e=len(ids), gold=1, cropped=0))
    cp = len(tok_ids("Q1? "))
    for i, opt in enumerate(["x", "yy"]):
        ids = tok_ids(f"Q1? {opt}")
        out.append(dict(qid="mcq/1", task="mcq", option=i, kind="mc", ids=ids,
                        s=cp, e=len(ids), gold=0, cropped=0))
    # schemaq/0: common suffix " cont" (5 chars)
    sf = len(tok_ids(" cont")) - 1
    for i, opt in enumerate(["ctx1 cont", "ctx2 cont"]):
        ids = tok_ids(opt)
        out.append(dict(qid="schemaq/0", task="schemaq", option=i, kind="schema", ids=ids,
                        s=len(ids) - sf, e=len(ids), gold=0, cropped=0))
    # lmq/0: span = [len(without), len(with))
    wo, wi = tok_ids("ctx"), tok_ids("ctx ans")
    out.append(dict(qid="lmq/0", task="lmq", option=0, kind="lm", ids=wi,
                    s=len(wo), e=len(wi), gold=-1, cropped=0))
    del bos
    return out


# ---------------------------------------------------------------------------
# Roundtrip, exact records, warm-cache bypass
# ---------------------------------------------------------------------------


def test_cache_root_and_warm_reload(artifact, tok, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CORE_EVAL_CACHE_DIR", str(tmp_path / "legacy"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("FCE_CACHE_DIR", raising=False)
    default = tmp_path / ".cache" / "flash-core-eval"
    assert D.default_cache_dir() == default
    monkeypatch.setenv("FCE_CACHE_DIR", "")
    assert D.default_cache_dir() == default and not default.exists()

    monkeypatch.setenv("FCE_CACHE_DIR", "~/prepared")
    cache = tmp_path / "prepared"
    assert D.default_cache_dir() == cache and not cache.exists()
    cold = load_prepared(artifact, "cap16", tokenizer=tok)
    assert Path(cold.source).parent == cache and Path(cold.source).is_file()
    monkeypatch.setenv("FCE_CACHE_DIR", "~/other")
    monkeypatch.setattr(D, "FileLock", lambda *_: pytest.fail("warm cache required a writer lock"))
    warm = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    assert warm.source == cold.source
    assert not (tmp_path / "other").exists()


def test_roundtrip_exact_and_warm_bypass(artifact, tok, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    with patch.object(D, "_encode_batch", wraps=D._encode_batch) as encode:
        ds1 = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    assert [len(call.args[1]) for call in encode.call_args_list] == [3, 2, 2, 2]

    exp = expected_prepared(tok)
    assert ds1.n_rows == len(exp)
    rows = ds1.rows()
    for got, e in zip(rows, exp):
        assert got.question_id == e["qid"]
        assert got.task == e["task"]
        assert got.option == e["option"]
        assert got.kind == e["kind"]
        assert list(got.token_ids) == e["ids"]
        assert got.score_start == e["s"] and got.score_end == e["e"]
        assert got.gold == e["gold"] and got.cropped == e["cropped"]
        assert got.token_ids[0] == tok.get_bos_token_id()  # BOS preserved
        assert got.score_start >= 1  # predictor of token i is i-1; no negative predictors

    # cache file embeds the fingerprint; only .corebin is written (never .pt)
    files = [p for p in cache.iterdir() if p.suffix != ".lock"]
    fp = prepared_fingerprint(D.load_manifest(artifact, "cap16"), "cap16", tok)
    assert files == [cache / f"{fp}.corebin"]
    assert not list(cache.rglob("*.pt"))

    for name in ("iter_rendered_rows", "_sha256_file", "_encode_batch", "write_corebin"):
        monkeypatch.setattr(D, name, lambda *a, **kw: pytest.fail("warm load ran cold preparation"))
    ds2 = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    assert ds2.content_digest() == ds1.content_digest()
    assert ds2.file_sha256() == ds1.file_sha256()
    assert ds2.rows() == rows


def test_private_mapped_storage_survives_replacement(artifact, tok, tmp_path):
    import gc
    import numpy as np

    cache = tmp_path / "cache"
    first = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    other = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    path = Path(first.source)
    digest = D._sha256_file(path)
    assert first.file_sha256() == digest
    assert isinstance(first._data.token_ids.base.obj, mmap.mmap)
    for name in ("token_ids", "row_offsets", "qid_idx", "task_idx", "score_start", "score_end", "gold", "cropped"):
        assert np.shares_memory(getattr(first, name).numpy(), getattr(first._data, name))

    first.token_ids[0] += 1
    first.score_start.numpy()[0] -= 1
    assert first.row(0) != other.row(0)
    assert first.file_sha256() == D._sha256_file(path) == digest
    assert other.rows() == load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache).rows()

    tokens = other.token_ids[:3]
    expected = tokens.tolist()
    del other
    write_corebin(path, first._data)
    gc.collect()
    assert tokens.tolist() == expected
    assert read_prepared(path).token_ids[0] == expected[0] + 1


def test_rows_materialize_only_requested_questions(artifact, tok, tmp_path, monkeypatch):
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    all_rows = ds.rows()
    read = ds.row
    visited = []

    def record(i):
        visited.append(i)
        return read(i)

    monkeypatch.setattr(ds, "row", record)
    assert ds.rows([]) == []
    assert ds.rows(["lmq/0", "mcq/0"]) == [all_rows[7], *all_rows[:3]]
    assert visited == [7, 0, 1, 2]
    with pytest.raises(DataError, match="unknown question"):
        ds.rows(["missing"])

    order = D.seeded_order(dict(zip(ds.question_ids, ds.tasks)), seed=7)
    for size in (1, 2, 5):
        shards = [ds.rows(order[rank::size]) for rank in range(size)]
        for rank, rows in enumerate(shards):
            assert rows == [r for q in order[rank::size] for r in all_rows if r.question_id == q]


def test_rows_keep_interleaved_in_memory_options():
    ds = D.PreparedDataset(D.PreparedData(
        token_ids=[1, 2, 1, 3, 1, 4], row_offsets=[0, 2, 4, 6],
        question_ids=["a", "b", "a"], options=[1, 0, 0], tasks=["t"] * 3, kinds=["mc"] * 3,
        score_start=[1] * 3, score_end=[2] * 3, gold=[0] * 3, cropped=[0] * 3,
    ))
    a1, b, a0 = ds.rows()
    assert ds.rows(["a"]) == [a1, a0]
    assert ds.rows(["b", "a"]) == [b, a1, a0]


def test_preparation_rejects_missing_rendered_columns(artifact, tok, tmp_path):
    import pyarrow.parquet as pq

    path = next((artifact / "data" / "cap16").glob("*.parquet"))
    pq.write_table(pq.read_table(path).drop(["demo_ids"]), path)
    manifest = D.load_manifest(artifact, "cap16")
    manifest["files"][0]["sha256"] = D._sha256_file(path)
    (artifact / "manifests" / "cap16.json").write_text(json.dumps(manifest))
    with pytest.raises(DataError, match="missing columns.*demo_ids"):
        load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")


def test_shared_preparation_per_cache_key(artifact, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    cache = tmp_path / "cache"
    # Both distinct builds must enter the tokenizer before either can finish.
    started = threading.Barrier(2, timeout=10)

    class Tokenizer(TinyTokenizer):
        def __call__(self, texts, prepend=None):
            if not hasattr(self, "started"):
                self.started = True
                started.wait()
            return super().__call__(texts, prepend=prepend)

    def load(context):
        return load_prepared(artifact, "cap16", tokenizer=Tokenizer(), cache_dir=cache, max_context=context)

    with (patch.object(D, "write_corebin", wraps=write_corebin) as writes,
          patch.object(D, "_sha256_file", wraps=D._sha256_file) as hashes,
          patch.object(D, "_encode_batch", wraps=D._encode_batch) as encode,
          ThreadPoolExecutor(4) as pool):
        results = list(pool.map(load, [32, 32, 64, 64]))
    assert writes.call_count == hashes.call_count == 2
    assert encode.call_count == 2 * len(tiny_rows())
    assert results[0].source != results[2].source
    for first, second in (results[:2], results[2:]):
        assert first.source == second.source and first.rows() == second.rows()


def test_read_prepared_rejects_wrong_max_context(artifact, tok, tmp_path):
    cache = tmp_path / "cache"
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache, max_context=64)
    cpath = next(cache.glob("*.corebin"))
    with pytest.raises(DataError):
        read_prepared(cpath, max_context=4)  # rows longer than 4 -> incompatible
    ok = read_prepared(cpath, max_context=64)
    assert ok.n_rows == ds.n_rows


# ---------------------------------------------------------------------------
# Fingerprint invalidation
# ---------------------------------------------------------------------------


def test_fingerprint_invalidation(artifact, tmp_path):
    cache = tmp_path / "cache"
    tok = TinyTokenizer()
    original = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    other_tok = TinyTokenizer(name="tiny-char-v2", revision="rev2")
    changed_tok = load_prepared(artifact, "cap16", tokenizer=other_tok, cache_dir=cache)
    changed_ctx = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache, max_context=100)

    # dataset content change invalidates
    rows2 = tiny_rows() + [dict(task="mcq", question_id="mcq/2", source_index=2, type="mc",
                               prompt="Q2? ", choices=["Q2? a", "Q2? b"], gold=0, full="",
                               demo_ids=[], delimiter=" ")]
    art2 = make_artifact(tmp_path / "art2", "cap16", 16, rows2, TINY_TASKS)
    changed_art = load_prepared(art2, "cap16", tokenizer=tok, cache_dir=cache)
    paths = {Path(ds.source) for ds in (original, changed_tok, changed_ctx, changed_art)}
    assert len(paths) == 4 and paths == set(cache.glob("*.corebin"))
    assert len(changed_art.rows(["mcq/2"])) == 2
    assert load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache).source == original.source


# ---------------------------------------------------------------------------
# Malformed / incomplete input rejection + cache invalidation
# ---------------------------------------------------------------------------


def _fix_trailer(raw: bytearray) -> bytearray:
    raw[-32:] = hashlib.sha256(bytes(raw[:-32])).digest()
    return raw


def test_malformed_corebin_rejected(artifact, tok, tmp_path):
    cache = tmp_path / "cache"
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    cpath = next(cache.glob("*.corebin"))
    raw = bytearray(cpath.read_bytes())

    def expect_error(b, why):
        p = tmp_path / ("bad-%s.corebin" % hashlib.sha256(bytes(b)).hexdigest()[:8])
        p.write_bytes(bytes(b))
        with pytest.raises(DataError):
            read_prepared(p, max_context=None)
        return why

    cases = []
    cases.append(expect_error(raw[: len(raw) // 2], "truncated"))
    cases.append(expect_error(raw[:47], "smaller than header"))
    b = bytearray(raw); b[0] = ord("X"); cases.append(expect_error(b, "bad magic"))
    b = bytearray(raw); b[8:12] = struct.pack("<I", 2); cases.append(expect_error(b, "bad version"))
    b = bytearray(raw); b[20:24] = struct.pack("<I", 1); cases.append(expect_error(b, "reserved"))
    b = bytearray(raw); b[40:48] = struct.pack("<Q", len(raw) + 8); cases.append(expect_error(_fix_trailer(b), "size mismatch"))
    b = bytearray(raw); b[60] ^= 0xFF; cases.append(expect_error(b, "integrity"))
    # score_start = 0 on row 0 (predictor would be -1)
    off = 48 + 4 * ds._data.n_rows * 0  # compute section offset properly below
    T = len(ds._data.token_ids); R = ds.n_rows
    span_off = 48 + 4 * T + 8 * (R + 1) + 4 * R + 4 * R
    b = bytearray(raw); b[span_off:span_off + 4] = struct.pack("<i", 0)
    cases.append(expect_error(_fix_trailer(b), "score_start 0"))
    # span beyond row length
    b = bytearray(raw); b[span_off + 4:span_off + 8] = struct.pack("<i", 10_000)
    cases.append(expect_error(_fix_trailer(b), "span OOB"))
    # string index OOB
    qoff = 48 + 4 * T + 8 * (R + 1)
    b = bytearray(raw); b[qoff:qoff + 4] = struct.pack("<i", 999)
    cases.append(expect_error(_fix_trailer(b), "string idx OOB"))
    # cropped = 2
    coff = 48 + 4 * T + 8 * (R + 1) + 4 * 5 * R
    b = bytearray(raw); b[coff] = 2
    cases.append(expect_error(_fix_trailer(b), "cropped=2"))
    # negative token id
    b = bytearray(raw); b[48:52] = struct.pack("<i", -5)
    cases.append(expect_error(_fix_trailer(b), "negative token"))
    # non-contiguous question ids: swap qid_idx of row 0 and the lm row (last)
    b = bytearray(raw)
    b[qoff:qoff + 4], b[qoff + 4 * (R - 1):qoff + 4 * R] = b[qoff + 4 * (R - 1):qoff + 4 * R], b[qoff:qoff + 4]
    cases.append(expect_error(_fix_trailer(b), "non-contiguous qid"))
    # non-utf8 string byte
    soff = 48 + 4 * T + 8 * (R + 1) + 5 * R + R + 8 * (len(ds.strings) + 1)
    b = bytearray(raw); b[soff] = 0xFF
    cases.append(expect_error(_fix_trailer(b), "bad utf8"))
    assert len(cases) == 14

    # corrupt cache entry -> treated as miss, atomically re-prepared (invalidation)
    bad = tmp_path / "corrupt.corebin"
    bad.write_bytes(b"garbage-not-a-corebin")
    bad.replace(cpath)
    from concurrent.futures import ThreadPoolExecutor

    invalid = threading.Barrier(2, timeout=10)
    read = D._read_backend

    def synchronized_read(*args, **kwargs):
        try:
            return read(*args, **kwargs)
        except DataError:
            invalid.wait()  # Both readers saw the same invalid inode before either can replace it.
            raise

    with (patch.object(D, "_read_backend", synchronized_read),
          patch.object(D, "write_corebin", wraps=write_corebin) as writes,
          ThreadPoolExecutor(2) as pool):
        futures = [pool.submit(load_prepared, artifact, "cap16", tokenizer=tok, cache_dir=cache)
                   for _ in range(2)]
        assert all(f.result().content_digest() == ds.content_digest() for f in futures)
    assert writes.call_count == 1
    assert cpath.read_bytes()[:8] == D.COREBIN_MAGIC


# ---------------------------------------------------------------------------
# Atomic writes + concurrent readers
# ---------------------------------------------------------------------------


def test_atomic_write_interrupted_and_concurrent(artifact, tok, tmp_path):
    cache = tmp_path / "cache"
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    cpath = next(cache.glob("*.corebin"))
    digest = ds.content_digest()

    # interrupted write leaves only a .part temp file; the real entry stays valid
    part = cpath.parent / (cpath.name + ".tmp-deadbeef.part")
    part.write_bytes(cpath.read_bytes()[:100])
    assert read_prepared(cpath).content_digest() == digest
    part.unlink()

    # concurrent readers while a writer atomically replaces the file
    errors = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            try:
                if read_prepared(cpath).content_digest() != digest:
                    errors.append("digest mismatch")
            except Exception as e:  # noqa: BLE001
                errors.append(repr(e))

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for _ in range(20):
        write_corebin(cpath, ds._data)  # same content, atomic replace
    stop.set()
    for t in threads:
        t.join()
    assert errors == []
    assert read_prepared(cpath).content_digest() == digest
    # no leftover temp files after clean writes
    assert [p.name for p in cache.iterdir() if p.suffix != ".lock"] == [cpath.name]


# ---------------------------------------------------------------------------
# Collation from flat records == layout collation (C3)
# ---------------------------------------------------------------------------


def test_flat_collation_matches_layout(artifact, tok, tmp_path):
    cache = tmp_path / "cache"
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    bos = tok.get_bos_token_id()
    rows = ds.rows()
    n = ds.n_rows
    for start in range(0, n, 4):  # max_rows=4 per forward
        idx = list(range(start, min(start + 4, n)))
        flat = ds.batch(idx, pad_token_id=bos, max_rows=4, max_tokens=1024, max_context=258)
        planned = plan_ordinary([rows[i] for i in idx], max_rows=4, max_tokens=1024,
                                max_context=258, pad_token_id=bos)
        assert len(planned) == 1
        ref = planned[0]
        assert torch.equal(flat.input_ids, ref.input_ids)
        assert torch.equal(flat.positions, ref.positions)
        assert torch.equal(flat.attention_mask, ref.attention_mask)
        assert torch.equal(flat.score_spans, ref.score_spans)
        assert flat.width == ref.width and flat.logical_tokens == ref.logical_tokens
        assert flat.pad_token_id == bos  # stock pads with BOS
        for a, b in zip(flat.row_meta, ref.row_meta):
            assert (a.question_id, a.option, a.kind, a.gold, a.task, a.cropped,
                    a.score_start, a.score_end, a.segment) == \
                   (b.question_id, b.option, b.kind, b.gold, b.task, b.cropped,
                    b.score_start, b.score_end, b.segment)


# ---------------------------------------------------------------------------
# Crop behavior + explicit unscorable spans (stock left-crop, keep tail)
# ---------------------------------------------------------------------------


def test_mc_full_answers_only_for_an_empty_suffix():
    class JoinedSpace(TinyTokenizer):
        def __call__(self, texts, prepend=None):
            # The trailing space of the prompt merges with the first answer token.
            return super().__call__([s.replace(" A", "@") for s in texts], prepend=prepend)

    rows = tiny_rows()[:2]
    rows[0]["choices"] = ["Q0? ABC", "Q0? AB"]
    rows[1]["choices"] = ["Q1? AB", "Q1? AC"]
    data = D.prepare_rows([D.RenderedRow(**r) for r in rows], JoinedSpace())
    targets = [list(r.token_ids[r.score_start:r.score_end]) for r in D.PreparedDataset(data).rows()]
    assert targets == [tok_ids(s)[1:] for s in ("@BC", "@B", "B", "C")]


def test_crop_and_unscorable(tmp_path):
    long_stem = "L" + "q" * 40 + "? "
    rows = [
        dict(task="mcq", question_id="mcq/big", source_index=0, type="mc",
             prompt=long_stem, choices=[long_stem + "a", long_stem + "bb"], gold=0,
             full="", demo_ids=[], delimiter=" "),
        # lm whose continuation alone is longer than max_context -> unscorable
        dict(task="lmq", question_id="lmq/big", source_index=1, type="lm",
             prompt="ctx", choices=[], gold=-1, full="ctx " + "z" * 40,
             demo_ids=[], delimiter=" "),
    ]
    art = make_artifact(tmp_path / "art", "full", None, rows,
                        [dict(task="mcq", type="mc", dataset_uri="m.jsonl", N_t=1, n_selected=1, random_baseline=0.5),
                         dict(task="lmq", type="lm", dataset_uri="l.jsonl", N_t=1, n_selected=1, random_baseline=0.0)])
    tok = TinyTokenizer()
    mc_len = len(tok_ids(long_stem + "a"))  # > 8
    ds = load_prepared(art, "full", tokenizer=tok, cache_dir=tmp_path / "cache",
                       max_context=8)
    r0, r1, r2 = ds.rows()
    # mc rows: cropped to last 8 tokens, span shifted, score_start >= 1
    assert r0.cropped and len(r0.token_ids) == 8
    full_ids = tok_ids(long_stem + "a")
    assert list(r0.token_ids) == full_ids[-8:]
    shift = mc_len - 8
    assert r0.score_start == max(len(tok_ids(long_stem)) - shift, 1)
    assert r0.score_end == 8
    assert r1.option == 1 and r1.cropped
    # lm row: continuation (40+ z's) longer than max_context -> unscorable empty span
    assert r2.cropped and r2.score_start == r2.score_end == 1 and not r2.scorable
    assert r2.score_start >= 1
    # and the prepared file is rejected when read with a smaller max_context
    cpath = next((tmp_path / "cache").glob("*.corebin"))
    with pytest.raises(DataError):
        read_prepared(cpath, max_context=4)


# ---------------------------------------------------------------------------
# Cap/config compatibility validation
# ---------------------------------------------------------------------------


def test_cap_config_validation(artifact, tok, tmp_path):
    cache = tmp_path / "cache"
    load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)  # ok
    with pytest.raises(DataError):  # artifact is cap16, asking for full
        load_prepared(artifact, "full", tokenizer=tok, cache_dir=cache)
    with pytest.raises(DataError):  # cap 500 incompatible with config cap16 (stock 16)
        load_prepared(artifact, "cap16", tokenizer=tok, max_per_task=500, cache_dir=cache)
    with pytest.raises(DataError):  # unknown config
        load_prepared(artifact, "cap999", tokenizer=tok, cache_dir=cache)
    load_prepared(artifact, "cap16", tokenizer=tok, max_per_task=16, cache_dir=cache)  # cap matches -> ok


# ---------------------------------------------------------------------------
# Hub snapshot guards (monkeypatched; no network): repo_type="dataset",
# dataset APIs only (never model_info), exact immutable revision, path reuse
# ---------------------------------------------------------------------------


def test_hub_snapshot_guards(artifact, monkeypatch, tmp_path):
    import huggingface_hub

    calls = {"dataset_info": 0, "model_info": 0, "snapshot": []}
    rev = "a" * 40

    def fake_dataset_info(self, repo_id, revision=None, **kw):
        calls["dataset_info"] += 1
        assert revision == rev
        return huggingface_hub.DatasetInfo(id=repo_id, sha=rev)

    def fake_model_info(self, repo_id, revision=None, **kw):
        calls["model_info"] += 1
        raise AssertionError("model_info must never be used for datasets")

    def fake_snapshot_download(repo_id=None, repo_type=None, revision=None, cache_dir=None, **kw):
        calls["snapshot"].append(dict(repo_id=repo_id, repo_type=repo_type, revision=revision))
        return str(artifact)

    monkeypatch.setattr(huggingface_hub.HfApi, "dataset_info", fake_dataset_info)
    monkeypatch.setattr(huggingface_hub.HfApi, "model_info", fake_model_info)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(D, "_SNAPSHOT_PATHS", {})

    ref = resolve_artifact("some-owner/core-dataset", "cap16", revision=rev)
    assert ref.repo_type == "dataset" and ref.repo_id == "some-owner/core-dataset"
    assert calls["snapshot"][0]["repo_type"] == "dataset"
    assert calls["snapshot"][0]["revision"] == rev
    assert calls["model_info"] == 0 and calls["dataset_info"] == 1
    # snapshot path reused on second resolve (no second download)
    ref2 = resolve_artifact("some-owner/core-dataset", "cap16", revision=rev)
    assert ref2.root == ref.root and len(calls["snapshot"]) == 1

    with pytest.raises(DataError):
        resolve_artifact("some-owner/core-dataset", "cap16", revision="main")  # not immutable
    with pytest.raises(DataError):
        resolve_artifact("some-owner/core-dataset", "cap16")  # revision required


# ---------------------------------------------------------------------------
# Rust readers: same bytes, same semantics (CLI = Rust-invoked, extension =
# Rust-importable), strict mode never silently falls back
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def rust_bin(tmp_path_factory):
    binary = os.environ.get("CORE_EVAL_RUST_BIN")
    if binary and Path(binary).is_file():
        return Path(binary)
    if shutil.which("cargo"):
        target = tmp_path_factory.mktemp("corebin")
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(target)
        subprocess.run(
            ["cargo", "build", "--release", "--offline", "--manifest-path", str(REPO / "rust/corebin/Cargo.toml")],
            env=env, check=True, capture_output=True, timeout=900,
        )
        binary = target / "release/corebin-dump"
        if binary.is_file():
            return binary
    pytest.skip("Rust corebin-dump binary unavailable (cargo missing or build failed)")


@pytest.fixture(scope="session")
def rust_module(tmp_path_factory):
    """Build (if needed) and return the dir containing importable corebin_py."""
    module_dir = os.environ.get("CORE_EVAL_RUST_MODULE_DIR")
    module = "corebin_py" + RUST_EXTENSION
    if module_dir and (Path(module_dir) / module).is_file():
        return Path(module_dir)
    if shutil.which("cargo"):
        target = tmp_path_factory.mktemp("corebin_py")
        env = dict(os.environ)
        env["CARGO_TARGET_DIR"] = str(target)
        env["PYO3_PYTHON"] = sys.executable
        if sys.platform == "darwin":
            env["RUSTFLAGS"] = ("-C link-args=-undefined -C link-args=dynamic_lookup "
                                "-C link-args=-Wl,-platform_version,macos,14.0,14.0")
        try:
            subprocess.run(
                ["cargo", "build", "--release", "--offline", "--manifest-path",
                 str(REPO / "rust/corebin_py/Cargo.toml")],
                env=env, check=True, capture_output=True, timeout=900,
            )
            dylib = target / "release" / RUST_LIBRARY
            if dylib.is_file():
                shutil.copy(dylib, target / module)
                return target
        except subprocess.CalledProcessError:
            pass
    pytest.skip("corebin_py extension not built (cargo/pyo3 unavailable)")


def test_rust_cli_reads_same_bytes(rust_bin, artifact, tok, tmp_path):
    cache = tmp_path / "cache"
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    cpath = next(cache.glob("*.corebin"))
    out = subprocess.run([str(rust_bin), str(cpath)], capture_output=True, text=True, check=True)
    payload = json.loads(out.stdout)
    assert payload["ok"] is True
    assert payload["n_rows"] == ds.n_rows
    assert payload["file_sha256"] == ds.file_sha256()
    assert payload["content_digest"] == ds.content_digest()  # same semantics, not just same bytes
    assert payload["token_ids"] == ds.token_ids.tolist()
    assert payload["strings"] == ds.strings
    for i, r in enumerate(payload["rows"]):
        row = ds.row(i)
        assert r["question_id"] == row.question_id and r["task"] == row.task
        assert r["option"] == row.option and r["score_start"] == row.score_start
        assert r["score_end"] == row.score_end and r["gold"] == row.gold
        assert bool(r["cropped"]) == row.cropped and r["len"] == row.length
    # malformed input rejected by Rust too
    bad = tmp_path / "bad.corebin"
    bad.write_bytes(cpath.read_bytes()[:50])
    proc = subprocess.run([str(rust_bin), str(bad)], capture_output=True, text=True)
    assert proc.returncode != 0


def test_rust_module_reads_same_bytes(rust_module, artifact, tok, tmp_path, monkeypatch):
    monkeypatch.setenv("CORE_EVAL_RUST_MODULE_DIR", str(rust_module))
    cache = tmp_path / "cache"
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    cpath = next(cache.glob("*.corebin"))
    task_types = {t["task"]: t["type"] for t in TINY_TASKS}
    ds_r = read_prepared_rust(cpath, max_context=258, task_types=task_types, strict=True)
    assert ds_r.content_digest() == ds.content_digest()
    assert ds_r.rows(["lmq/0", "mcq/0"]) == ds.rows(["lmq/0", "mcq/0"])
    assert [list(r.token_ids) for r in ds_r.rows()] == [list(r.token_ids) for r in ds.rows()]
    # The evaluator uses mapped columns even with a working Rust extension.
    from flash_core_eval.evaluator import _load_dataset
    monkeypatch.setenv("FCE_CACHE_DIR", str(cache))
    mapped = _load_dataset((artifact, "cap16"), tok, None, 258, True)[0]
    assert isinstance(mapped._data.token_ids.base.obj, mmap.mmap)
    assert mapped.rows() == ds_r.rows()
    # load_prepared with backend="rust" on a warm hit uses the extension
    ds2 = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache, backend="rust", strict=True)
    assert ds2.source == f"rust:{cpath}"
    assert ds2.content_digest() == ds.content_digest()


def test_strict_rust_never_silent_fallback(artifact, tok, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache)
    cpath = next(cache.glob("*.corebin"))

    def boom():
        raise ImportError("no rust module here")

    monkeypatch.setattr(D, "_load_rust_module", boom)
    with pytest.raises(RustUnavailableError):
        read_prepared_rust(cpath, strict=True)
    with pytest.raises(RustUnavailableError):
        load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache, backend="rust", strict=True)
    # Non-strict fallback uses the mapped Python reader.
    ds2 = read_prepared_rust(cpath, strict=False)
    assert ds2.source == ds.source
    assert isinstance(ds2._data.token_ids.base.obj, mmap.mmap)
    assert ds2.content_digest() == ds.content_digest()


# ---------------------------------------------------------------------------
# D3 integration (TODO section 6 D3): REAL D1 builder (dataset/build.py) ->
# staged local artifact -> D2 runtime (this module) -> prepared corebin cache
# -> Python + Rust readers -> collation.  See module docstring for the
# reproduction command. Rust builds are shared within the pytest session.
# ---------------------------------------------------------------------------

def _d3_artifact(tmp_path) -> Path:
    """Stage a tiny stock-compatible artifact with the REAL D1 builder.

    Uses dataset/build.py::build_all on a tiny synthetic bundle (no download,
    no publication) for the stock configs cap16/cap500/full.
    """
    sys.path.insert(0, str(REPO))  # for the `dataset` package
    from dataset import build as B
    from test_dataset import write_d3_bundle

    bundle_dir = tmp_path / "d3_bundle"
    write_d3_bundle(bundle_dir)
    out = tmp_path / "d3_core_dataset"
    bundle = B.load_bundle(bundle_dir)
    try:
        B.build_all(bundle, out, ["cap16", "cap500", "full"])
    finally:
        bundle.close()
    return out


def _expected_prepared_from_rendered(artifact, tok) -> list[tuple]:
    """Independent stock reference for C1 -> C2 (written from the contract, not
    from prepare_rows): BOS prepended to every row; mc span = common *prefix*
    of the option token sequences; schema span = common *suffix*; lm span =
    [len(without), len(with)) with the strict-prefix assertion.  Tiny rows, so
    no crop at max_context=258.
    """
    bos = tok.get_bos_token_id()

    def enc(texts):
        return [[bos] + [TinyTokenizer._id(c) for c in t] for t in texts]

    def cprefix(seqs):
        m = min(len(s) for s in seqs)
        i = 0
        while i < m and all(s[i] == seqs[0][i] for s in seqs):
            i += 1
        return i

    def csuffix(seqs):
        m = min(len(s) for s in seqs)
        i = 0
        while i < m and all(s[-1 - i] == seqs[0][-1 - i] for s in seqs):
            i += 1
        return i

    out = []
    for r in D.iter_rendered_rows(artifact):
        if r.type in ("mc", "schema"):
            toks = enc(list(r.choices))
            if r.type == "mc":
                c = cprefix(toks)
                spans = [(c, len(t)) for t in toks]
            else:
                c = csuffix(toks)
                spans = [(len(t) - c, len(t)) for t in toks]
            for opt, (t, (s, e)) in enumerate(zip(toks, spans)):
                out.append((r.question_id, r.task, opt, r.type, t, s, e, r.gold, 0))
        else:
            wo, wi = enc([r.prompt, r.full])
            assert len(wo) < len(wi) and wi[: len(wo)] == wo, r.question_id
            out.append((r.question_id, r.task, 0, "lm", wi, len(wo), len(wi), -1, 0))
    return out


def test_d3_staged_artifact_exact_records_and_warm_bypass(tmp_path):
    """(a) real D1 artifact read through D2: exact stock-derived prepared
    records (token IDs, spans, golds, IDs) + repeated instrumented warm hits;
    (c) user-facing cap16/cap500/full mapping and full population preserved."""
    art = _d3_artifact(tmp_path)
    tok = TinyTokenizer()
    cache = tmp_path / "cache"
    n_prepared = {}
    for cfg in ("cap16", "cap500", "full"):
        ref = resolve_artifact(art, cfg)
        assert ref.repo_type == "local"
        assert ref.revision == "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd"  # manifest source revision
        exp = _expected_prepared_from_rendered(ref, tok)
        with (patch.object(D, "_sha256_file", wraps=D._sha256_file) as hashes,
              patch.object(D, "_encode_batch", wraps=D._encode_batch) as encode):
            ds = load_prepared(art, cfg, tokenizer=tok, cache_dir=cache)
        assert hashes.call_count == len(ref.manifest["files"])
        assert encode.call_count == ref.manifest["num_rows"]
        # exact stock-derived prepared records
        assert ds.n_rows == len(exp)
        for got, e in zip(ds.rows(), exp):
            assert (got.question_id, got.task, got.option, got.kind, list(got.token_ids),
                    got.score_start, got.score_end, got.gold, got.cropped) == e
            assert got.token_ids[0] == tok.get_bos_token_id()  # BOS preserved
            assert got.score_start >= 1  # predictor of token i is i-1
        n_prepared[cfg] = ds.n_rows
        # manifest identity attached for downstream (E1) aggregation
        assert ds.config == cfg and ds.task_table
        assert {t["task"]: t["N_t"] for t in ds.task_table}["mc_task"] == 20
        with patch.object(D, "iter_rendered_rows", side_effect=AssertionError("warm cache miss")):
            for _ in range(3):
                ds2 = load_prepared(art, cfg, tokenizer=tok, cache_dir=cache)
                assert ds2.content_digest() == ds.content_digest()
    # one git-ignored-style cache entry per config fingerprint, .corebin only
    files = sorted(p.name for p in cache.iterdir() if p.suffix != ".lock")
    assert len(files) == 3 and all(f.endswith(".corebin") for f in files)
    assert not list(cache.rglob("*.pt"))
    # (c) cap mapping: cap16 selects 16 of 20 mc questions; cap500/full keep all
    man16 = D.load_manifest(art, "cap16")
    assert man16["cap"] == 16 and D.load_manifest(art, "cap500")["cap"] == 500
    assert D.load_manifest(art, "full")["cap"] is None
    q_full = {r.question_id for r in D.iter_rendered_rows(resolve_artifact(art, "full")) if r.task == "mc_task"}
    q_16 = {r.question_id for r in D.iter_rendered_rows(resolve_artifact(art, "cap16")) if r.task == "mc_task"}
    assert q_full == {f"mc_task/{i}" for i in range(20)}  # full population preserved
    assert len(q_16) == 16 and q_16 <= q_full
    assert n_prepared["cap500"] == n_prepared["full"] > n_prepared["cap16"]


def test_d3_cap_and_integrity_mismatch_handling(tmp_path):
    """(c) cap mismatch rejected; integrity: tampered parquet shard rejected on
    the cold path, tampered manifest cap rejected before heavy work, corrupt
    cache entry invalidated and atomically re-prepared."""
    art = _d3_artifact(tmp_path)
    tok = TinyTokenizer()
    cache = tmp_path / "cache"
    # user-facing cap parameter mapping: config cap16<->16, cap500<->500, full<->-1
    load_prepared(art, "cap16", tokenizer=tok, max_per_task=16, cache_dir=cache)
    load_prepared(art, "cap500", tokenizer=tok, max_per_task=500, cache_dir=cache)
    load_prepared(art, "full", tokenizer=tok, max_per_task=-1, cache_dir=cache)
    with pytest.raises(DataError):
        load_prepared(art, "cap16", tokenizer=tok, max_per_task=500, cache_dir=cache)
    with pytest.raises(DataError):
        load_prepared(art, "full", tokenizer=tok, max_per_task=16, cache_dir=cache)
    with pytest.raises(DataError):
        load_prepared(art, "cap999", tokenizer=tok, cache_dir=cache)
    # tampered manifest cap (config cap16 but cap field 500) -> rejected
    art2 = tmp_path / "art_tampered_cap"
    shutil.copytree(art, art2)
    mpath = art2 / "manifests" / "cap16.json"
    m = json.loads(mpath.read_text())
    m["cap"] = 500
    mpath.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    with pytest.raises(DataError):
        load_prepared(art2, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache2")
    # tampered parquet shard -> cold path rejects via manifest sha256
    art3 = tmp_path / "art_tampered_parquet"
    shutil.copytree(art, art3)
    pq = sorted((art3 / "data" / "cap16").glob("*.parquet"))[0]
    raw = bytearray(pq.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    pq.write_bytes(bytes(raw))
    with pytest.raises(DataError):
        load_prepared(art3, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache3")
    # corrupt prepared cache entry -> treated as miss, atomically re-prepared
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=cache)
    cpath = Path(ds.source)
    digest = ds.content_digest()
    del ds
    cpath.write_bytes(b"garbage-not-a-corebin")
    ds2 = load_prepared(art, "cap16", tokenizer=tok, cache_dir=cache)
    assert ds2.content_digest() == digest
    assert cpath.read_bytes()[:8] == D.COREBIN_MAGIC


def test_d3_prepared_feeds_downstream_without_raw_rows_and_collates(tmp_path):
    """(e) the prepared cache alone (no artifact/parquet/bundle access) feeds a
    downstream consumer: identical records + collation; flat-record collation
    matches layout.plan_ordinary on the real staged records."""
    art = _d3_artifact(tmp_path)
    tok = TinyTokenizer()
    cache = tmp_path / "cache"
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=cache)
    cpath = Path(ds.source)
    task_types = {t["task"]: t["type"] for t in D.load_manifest(art, "cap16")["tasks"]}

    # E1 later consumes the prepared file directly — no raw bundle/parquet access
    ds_alone = read_prepared(cpath, task_types=task_types)
    assert ds_alone.n_rows == ds.n_rows and ds_alone.content_digest() == ds.content_digest()
    rows_ref = [(r.question_id, r.option, r.kind, list(r.token_ids), r.score_start,
                 r.score_end, r.gold, r.task, r.cropped) for r in ds.rows()]
    assert [(r.question_id, r.option, r.kind, list(r.token_ids), r.score_start,
             r.score_end, r.gold, r.task, r.cropped) for r in ds_alone.rows()] == rows_ref

    # collation from the flat corebin records == layout collation (C3)
    bos = tok.get_bos_token_id()
    rows = ds.rows()
    for start in range(0, ds.n_rows, 4):
        idx = list(range(start, min(start + 4, ds.n_rows)))
        flat = ds.batch(idx, pad_token_id=bos, max_rows=4, max_tokens=1024, max_context=258)
        planned = plan_ordinary([rows[i] for i in idx], max_rows=4, max_tokens=1024,
                                max_context=258, pad_token_id=bos)
        assert len(planned) == 1
        ref = planned[0]
        assert torch.equal(flat.input_ids, ref.input_ids)
        assert torch.equal(flat.positions, ref.positions)
        assert torch.equal(flat.attention_mask, ref.attention_mask)
        assert torch.equal(flat.score_spans, ref.score_spans)
        assert flat.width == ref.width and flat.logical_tokens == ref.logical_tokens
        for a, b in zip(flat.row_meta, ref.row_meta):
            assert (a.question_id, a.option, a.kind, a.gold, a.task, a.cropped,
                    a.score_start, a.score_end, a.segment) == \
                   (b.question_id, b.option, b.kind, b.gold, b.task, b.cropped,
                    b.score_start, b.score_end, b.segment)
    # the standalone prepared dataset collates identically (the E1 path)
    b1 = ds.batch(list(range(4)), pad_token_id=bos)
    b2 = ds_alone.batch(list(range(4)), pad_token_id=bos)
    assert torch.equal(b1.input_ids, b2.input_ids) and torch.equal(b1.score_spans, b2.score_spans)


def test_d3_rust_reader_collation(tmp_path, rust_module, monkeypatch):
    monkeypatch.setenv("CORE_EVAL_RUST_MODULE_DIR", str(rust_module))
    assert D.rust_module_available()
    art = _d3_artifact(tmp_path)
    tok = TinyTokenizer()
    cache = tmp_path / "cache"
    ds = load_prepared(art, "cap16", tokenizer=tok, cache_dir=cache)
    monkeypatch.setattr(D, "iter_rendered_rows", lambda *_: pytest.fail("warm cache miss"))
    other = load_prepared(art, "cap16", tokenizer=tok, cache_dir=cache, backend="rust", strict=True)
    assert other.source == f"rust:{ds.source}"
    assert other.file_sha256() == ds.file_sha256()
    assert other.content_digest() == ds.content_digest()
    assert other.rows() == ds.rows()
    for start in range(0, ds.n_rows, 4):
        indices = list(range(start, min(start + 4, ds.n_rows)))
        expected = ds.batch(indices, pad_token_id=tok.get_bos_token_id())
        actual = other.batch(indices, pad_token_id=tok.get_bos_token_id())
        assert torch.equal(actual.input_ids, expected.input_ids)
        assert torch.equal(actual.score_spans, expected.score_spans)
        assert torch.equal(actual.attention_mask, expected.attention_mask)


# ---------------------------------------------------------------------------
# R2 — R1 rank sidecar read/validate/select (flash_core_eval.data.load_rank_sidecar)
# ---------------------------------------------------------------------------

#: deterministic hand-specified sidecar rows: taskA N_t=4 in 2 strata of 2
#: (ranks interleaved 1..4), taskB N_t=2 in a single stratum.
RANK_ROWS = [
    dict(task="taskA", question_id="taskA/0", stratum=0, rank=1),
    dict(task="taskA", question_id="taskA/1", stratum=1, rank=2),
    dict(task="taskA", question_id="taskA/2", stratum=0, rank=3),
    dict(task="taskA", question_id="taskA/3", stratum=1, rank=4),
    dict(task="taskB", question_id="taskB/0", stratum=0, rank=1),
    dict(task="taskB", question_id="taskB/1", stratum=0, rank=2),
]

RANK_TASKS = [
    dict(task="taskA", type="mc", dataset_uri="a.jsonl", N_t=4, n_selected=4, random_baseline=0.5),
    dict(task="taskB", type="mc", dataset_uri="b.jsonl", N_t=2, n_selected=2, random_baseline=0.5),
]


def rank_rows_artifact() -> list[dict]:
    """C1 rows whose question IDs match RANK_ROWS exactly (full config)."""
    rows = []
    for i in range(4):
        rows.append(dict(task="taskA", question_id=f"taskA/{i}", source_index=i, type="mc",
                         prompt=f"A{i}? ", choices=[f"A{i}? x", f"A{i}? y"], gold=0, full="",
                         demo_ids=[], delimiter=" "))
    for i in range(2):
        rows.append(dict(task="taskB", question_id=f"taskB/{i}", source_index=i, type="mc",
                         prompt=f"B{i}? ", choices=[f"B{i}? x", f"B{i}? y"], gold=0, full="",
                         demo_ids=[], delimiter=" "))
    return rows


def _clustering_from_rows(rows: list[dict]) -> list[dict]:
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    out = []
    for task, rs in by_task.items():
        strata: dict[int, int] = {}
        for r in rs:
            strata[r["stratum"]] = strata.get(r["stratum"], 0) + 1
        out.append({"task": task, "N_t": len(rs), "H_t": len(strata),
                    "strata": [{"stratum": h, "N": n} for h, n in sorted(strata.items())]})
    return out


def make_rank_sidecar(root, name, rows, *, manifest=None, config="full", seed=0,
                      meta_overrides=None, write_meta=True, parquet_rows=None) -> Path:
    """Write an R1-format rank sidecar under ``<root>/ranks/`` (parquet + json).

    The json metadata is built consistently with ``rows`` (clustering strata
    counts, num_rows, content hash via the SAME algorithm as
    data.rank_content_hash, per-file sha256); ``meta_overrides`` is a dict of
    dotted-path overrides for negative tests; ``parquet_rows`` (when given)
    writes DIFFERENT rows into the parquet than the metadata describes (tamper
    tests).  Returns the .json path (or the .parquet path when
    ``write_meta=False``).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(root)
    rdir = root / "ranks"
    rdir.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        ("task", pa.string()), ("question_id", pa.string()),
        ("stratum", pa.int32()), ("rank", pa.int32()),
    ])
    pq_path = rdir / f"{name}.parquet"
    pq.write_table(pa.Table.from_pylist([dict(r) for r in (parquet_rows or rows)], schema=schema),
                   pq_path, compression="snappy")
    if not write_meta:
        return pq_path
    meta = {
        "schema_version": D.RANK_SCHEMA_VERSION,
        "artifact": "core-eval opt-in stratified sampling ranks (test fixture)",
        "name": name,
        "config": config,
        "seed": seed,
        "dataset": {
            "manifest": f"manifests/{config}.json",
            "config": config,
            "fingerprint": (manifest or {}).get("fingerprint"),
            "content_sha256": (manifest or {}).get("content_sha256"),
            "num_rows": (manifest or {}).get("num_rows"),
        },
        "embedding": {"kind": "supplied_matrix", "source": "matrix:test", "model": None,
                      "revision": None, "dim": 8},
        "clustering": {"algorithm": "lloyd-kmeans", "tasks": _clustering_from_rows(rows)},
        "sampling": {"scheme": "nested ranks; cap n selects ranks <= min(n, N_t)", "seed": seed},
        "num_rows": len(rows),
        "files": [{"path": f"ranks/{name}.parquet", "sha256": D._sha256_file(pq_path),
                   "rows": len(rows)}],
        "content_sha256": D.rank_content_hash(rows),
        "redistribution_status": "test fixture",
    }
    for dotted, value in (meta_overrides or {}).items():
        cur = meta
        parts = dotted.split(".")
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = value
    jpath = rdir / f"{name}.json"
    jpath.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return jpath


@pytest.fixture()
def rank_artifact(tmp_path) -> Path:
    art = make_artifact(tmp_path / "art", "full", None, rank_rows_artifact(), RANK_TASKS)
    man = D.load_manifest(art, "full")
    make_rank_sidecar(art, "hand", RANK_ROWS, manifest=man, seed=3)
    return art


def test_r2_rank_sidecar_load_validate_select(rank_artifact):
    man = D.load_manifest(rank_artifact, "full")
    # explicit .json path
    sc = D.load_rank_sidecar(rank_artifact / "ranks" / "hand.json", manifest=man, config="full")
    assert sc.name == "hand" and sc.seed == 3 and sc.config == "full"
    assert sc.task_sizes == {"taskA": 4, "taskB": 2}
    assert sc.strata_sizes == {"taskA": {0: 2, 1: 2}, "taskB": {0: 2}}
    assert sc.by_task["taskA"]["taskA/0"] == (0, 1)
    assert sc.by_task["taskA"]["taskA/3"] == (1, 4)
    assert sc.content_sha256 == D.rank_content_hash(RANK_ROWS)
    assert sc.dataset_fingerprint == man["fingerprint"]
    assert sc.dataset_content_sha256 == man["content_sha256"]
    assert sc.files and sc.files[0]["path"] == "ranks/hand.parquet"
    # bare name resolved under the artifact root (R1 layout ranks/<name>.json)
    sc2 = D.load_rank_sidecar(D.resolve_rank_path("hand", rank_artifact), manifest=man)
    assert sc2.content_sha256 == sc.content_sha256 and sc2.parquet_path == sc.parquet_path
    # .parquet path picks up the sibling .json metadata
    sc3 = D.load_rank_sidecar(rank_artifact / "ranks" / "hand.parquet", manifest=man)
    assert sc3.seed == 3
    # nested selection: cap n selects ranks <= min(n, N_t), ordered by rank;
    # every larger cap includes every smaller cap
    s1, s2, s4, s99 = sc.select(1), sc.select(2), sc.select(4), sc.select(99)
    assert s1 == {"taskA": ["taskA/0"], "taskB": ["taskB/0"]}
    assert s2 == {"taskA": ["taskA/0", "taskA/1"], "taskB": ["taskB/0", "taskB/1"]}
    assert s4 == s99 == {"taskA": ["taskA/0", "taskA/1", "taskA/2", "taskA/3"],
                        "taskB": ["taskB/0", "taskB/1"]}
    for t in s99:
        assert set(s1[t]) <= set(s2[t]) <= set(s4[t])
    with pytest.raises(DataError):
        sc.select(0)
    # stratum_of lookup
    assert sc.stratum_of("taskA/2") == ("taskA", 0, 3)
    with pytest.raises(KeyError):
        sc.stratum_of("nope/0")
    # bare parquet WITHOUT metadata: permutation still enforced, metadata checks skipped
    bare = make_rank_sidecar(Path(rank_artifact).parent / "bare", "bare", RANK_ROWS, write_meta=False)
    sc4 = D.load_rank_sidecar(bare)  # no manifest, no meta
    assert sc4.meta is None and sc4.seed is None
    assert sc4.task_sizes == {"taskA": 4, "taskB": 2}
    assert sc4.select(2)["taskA"] == ["taskA/0", "taskA/1"]
    print(f"sidecar load ok: tasks={sc.task_sizes} strata={sc.strata_sizes} "
          f"content={sc.content_sha256[:19]}... nested select verified")


def test_r2_rank_sidecar_rejections(rank_artifact, tmp_path):
    man = D.load_manifest(rank_artifact, "full")
    good = rank_artifact / "ranks" / "hand.json"
    D.load_rank_sidecar(good, manifest=man)  # ok

    # swapped ranks in the parquet (still a permutation) but metadata describes the
    # original rows -> content hash mismatch
    swapped = [dict(r) for r in RANK_ROWS]
    swapped[0]["rank"], swapped[1]["rank"] = 2, 1
    p = make_rank_sidecar(tmp_path / "sw", "sw", RANK_ROWS, manifest=man, parquet_rows=swapped)
    with pytest.raises(DataError, match="content hash mismatch"):
        D.load_rank_sidecar(p, manifest=man)
    # duplicate rank -> not a permutation
    dup = [dict(r) for r in RANK_ROWS]
    dup[1]["rank"] = 1
    p = make_rank_sidecar(tmp_path / "dup", "dup", dup, manifest=man)
    with pytest.raises(DataError, match="permutation"):
        D.load_rank_sidecar(p, manifest=man)
    # duplicate question_id
    dupid = [dict(r) for r in RANK_ROWS]
    dupid[1]["question_id"] = "taskA/0"
    p = make_rank_sidecar(tmp_path / "dupid", "dupid", dupid, manifest=man)
    with pytest.raises(DataError, match="duplicate question_id"):
        D.load_rank_sidecar(p, manifest=man)
    # schema_version
    p = make_rank_sidecar(tmp_path / "sv", "sv", RANK_ROWS, manifest=man,
                          meta_overrides={"schema_version": 2})
    with pytest.raises(DataError, match="schema_version"):
        D.load_rank_sidecar(p, manifest=man)
    # dataset fingerprint mismatch vs manifest
    p = make_rank_sidecar(tmp_path / "fp", "fp", RANK_ROWS, manifest=man,
                          meta_overrides={"dataset.fingerprint": "other-fp"})
    with pytest.raises(DataError, match="fingerprint"):
        D.load_rank_sidecar(p, manifest=man)
    # strata metadata mismatch vs rows
    p = make_rank_sidecar(tmp_path / "cl", "cl", RANK_ROWS, manifest=man,
                          meta_overrides={"clustering.tasks": [{"task": "taskA", "N_t": 4, "H_t": 1,
                                                               "strata": [{"stratum": 0, "N": 4}]},
                                                              {"task": "taskB", "N_t": 2, "H_t": 1,
                                                               "strata": [{"stratum": 0, "N": 2}]}]})
    with pytest.raises(DataError, match="N_\\(t,h\\)"):
        D.load_rank_sidecar(p, manifest=man)
    # file sha256 mismatch in metadata
    p = make_rank_sidecar(tmp_path / "fs", "fs", RANK_ROWS, manifest=man,
                          meta_overrides={"files": [{"path": "ranks/fs.parquet", "sha256": "0" * 64, "rows": 6}]})
    with pytest.raises(DataError, match="sha256 mismatch"):
        D.load_rank_sidecar(p, manifest=man)
    # manifest N_t mismatch
    bad_tasks = [dict(t) for t in RANK_TASKS]
    bad_tasks[0]["N_t"] = 5
    art_bad = make_artifact(tmp_path / "art_bad", "full", None, rank_rows_artifact(), bad_tasks)
    make_rank_sidecar(art_bad, "hand", RANK_ROWS, manifest=D.load_manifest(art_bad, "full"))
    with pytest.raises(DataError, match="manifest N_t"):
        D.load_rank_sidecar(art_bad / "ranks" / "hand.json", manifest=D.load_manifest(art_bad, "full"))
    # task set mismatch between sidecar and manifest
    p = make_rank_sidecar(tmp_path / "ts", "ts", RANK_ROWS[:4], manifest=man)  # only taskA rows
    with pytest.raises(DataError, match="task set"):
        D.load_rank_sidecar(p, manifest=man)
    # missing files / bad resolve
    with pytest.raises(DataError):
        D.load_rank_sidecar(tmp_path / "nope.json", manifest=man)
    with pytest.raises(DataError):
        D.resolve_rank_path("does-not-exist", rank_artifact)
    with pytest.raises(DataError):
        D.resolve_rank_path("hand")  # bare name without artifact root
    # tampered parquet on disk (byte flip) -> file sha + content hash mismatch
    pq = rank_artifact / "ranks" / "hand.parquet"
    raw = bytearray(pq.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    pq.write_bytes(bytes(raw))
    with pytest.raises(DataError):
        D.load_rank_sidecar(good, manifest=man)


def test_r2_rank_content_hash_matches_r1(rank_artifact):
    """Cross-check: data.rank_content_hash is byte-identical to R1's
    dataset/rank.py implementation, and R1's own validator accepts our sidecar."""
    pytest.importorskip("numpy", reason="R1 module needs numpy (bench extra)")
    sys.path.insert(0, str(REPO))
    from dataset import rank as R1

    assert R1.rank_content_hash(RANK_ROWS) == D.rank_content_hash(RANK_ROWS)
    assert R1.RANK_COLUMNS == D.RANK_COLUMNS and R1.RANK_SCHEMA_VERSION == D.RANK_SCHEMA_VERSION
    rep = R1.validate_rank_set(rank_artifact / "ranks" / "hand.json", rank_artifact, config="full")
    assert rep["ok"], rep["checks"]
    # R1's own nested selection agrees with the RankSidecar selection
    rows, _meta = R1.load_rank_sidecar(rank_artifact / "ranks" / "hand.json")
    sel_r1 = R1.selection_for_cap(rows, 2)
    sc = D.load_rank_sidecar(rank_artifact / "ranks" / "hand.json",
                            manifest=D.load_manifest(rank_artifact, "full"))
    assert {t: list(v) for t, v in sel_r1.items()} == sc.select(2)


def test_r2_prepared_fingerprint_independent_of_sidecar(rank_artifact, tmp_path):
    """Rank-only changes never invalidate prepared rows: adding/replacing a rank
    sidecar under the artifact root leaves the C2 prepared fingerprint (and the
    warm cache) untouched."""
    tok = TinyTokenizer()
    cache = tmp_path / "cache"
    original = load_prepared(rank_artifact, "full", tokenizer=tok, cache_dir=cache)
    # write a SECOND sidecar with different ranks/seed into the same artifact
    # (per-task reversed ranks: still a permutation 1..N_t within every task)
    alt = []
    n_by_task = {"taskA": 4, "taskB": 2}
    for r in RANK_ROWS:
        rr = dict(r)
        rr["rank"] = n_by_task[r["task"]] - r["rank"] + 1
        alt.append(rr)
    make_rank_sidecar(rank_artifact, "alt", alt,
                      manifest=D.load_manifest(rank_artifact, "full"), seed=9)
    with patch.object(D, "iter_rendered_rows", side_effect=AssertionError("warm cache miss")):
        warm = load_prepared(rank_artifact, "full", tokenizer=tok, cache_dir=cache)
    assert warm.source == original.source
    assert list(cache.glob("*.corebin")) == [Path(original.source)]
    # both sidecars still load and select differently (rank artifact identity is
    # tracked separately from the prepared fingerprint)
    man = D.load_manifest(rank_artifact, "full")
    sc_hand = D.load_rank_sidecar(rank_artifact / "ranks" / "hand.json", manifest=man)
    sc_alt = D.load_rank_sidecar(rank_artifact / "ranks" / "alt.json", manifest=man)
    assert sc_hand.content_sha256 != sc_alt.content_sha256
    assert sc_hand.select(1) != sc_alt.select(1)


def test_real_hf_tokenizer_state_and_bos():
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    tokens = []
    for q, a in ((2, 3), (3, 2)):
        backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
            {"[UNK]": 0, "[BOS]": 1, "Q": q, "A": a}, unk_token="[UNK]"))
        tokenizer = transformers.PreTrainedTokenizerFast(
            tokenizer_object=backend, bos_token="[BOS]", unk_token="[UNK]")
        assert D.get_bos_token_id(tokenizer) == 1
        assert D._encode_batch(tokenizer, ["Q"], 1) == [[1, q]]
        tokens.append(tokenizer)
    assert D.tokenizer_fingerprint(tokens[0]) != D.tokenizer_fingerprint(tokens[1])


def test_real_gptlab_native_batch_bos(artifact, tmp_path):
    import copy
    from types import SimpleNamespace
    module = pytest.importorskip("gpt_lab.tokenizer.tokenizer")
    from gptlab import GPTLabTokenizer
    from flash_core_eval.evaluator import _load_dataset
    config = SimpleNamespace(name="local-byte", pat_str=r"(?s).", vocab_size=257,
                             special_tokens=SimpleNamespace(bos="<BOS>"))
    def make_native():
        return module.Tokenizer({bytes([i]): i for i in range(256)}, ["<BOS>"], config)
    native = make_native()
    equivalents = [native, copy.copy(native), make_native(), GPTLabTokenizer(native)]
    for i, tokenizer in enumerate(equivalents):
        cache = tmp_path / f"cache-{i}"
        ds = load_prepared(artifact, "cap16", tokenizer=tokenizer, cache_dir=cache)
        ready = load_prepared(artifact, "cap16", tokenizer=tokenizer, cache_dir=cache)
        assert ds.source == ready.source
        for index, row in enumerate(ds.rows()):
            rendered = next(r for r in tiny_rows() if r["question_id"] == row.question_id)
            texts = rendered["choices"] if row.kind != "lm" else [rendered["full"]]
            expected = native.encode_batch(texts, prepend_bos=True)[row.option]
            assert list(row.token_ids) == expected == list(ready.row(index).token_ids)
        assert D._encoding_state(tokenizer) is not None
        for prepared in (ds, ready):
            for equivalent in equivalents:
                assert _load_dataset(prepared, equivalent, None, 258, True)[0] is prepared
    assert D.tokenizer_fingerprint(native) == D.tokenizer_fingerprint(equivalents[1])
    assert D.tokenizer_fingerprint(native) == D.tokenizer_fingerprint(equivalents[2])


def test_prepared_encoding_guard(artifact, tmp_path, tok):
    from copy import deepcopy
    from types import SimpleNamespace
    from flash_core_eval.evaluator import EvaluatorError, _load_dataset

    state = {"vocab": {"a": 0, "b": 1}, "merges": ["a b"], "added_tokens": [], "padding": None}
    tok.core_eval_tokenizer_identity = None
    tok.backend_tokenizer = SimpleNamespace(to_str=lambda: json.dumps(state))
    ds = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=tmp_path / "cache")
    expected = ds.preparation_encoding_fingerprint

    def check(t):
        assert _load_dataset(ds, t, None, 258, True)[0] is ds

    replacement = deepcopy(tok)
    replacement.backend_tokenizer.to_str = lambda: json.dumps(state, sort_keys=True)
    with patch.object(json, "loads", wraps=json.loads) as parse:
        check(tok)
        check(tok)
        assert parse.call_count == 1
        check(replacement)  # equivalent, differently ordered serialization
        check(replacement)
        assert parse.call_count == 2
    for field, value in (("merges", ["b a"]), ("added_tokens", ["new"]), ("vocab", {"a": 1, "b": 0})):
        with patch.dict(state, {field: value}):
            for _ in range(2):  # a failed verification must never authorize the next call
                with pytest.raises(EvaluatorError, match="encoding"):
                    check(replacement)
        check(replacement)
    for field in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id", "mask_token_id",
                  "split_special_tokens"):
        with patch.object(replacement, field, 7, create=True), pytest.raises(EvaluatorError, match="BOS|encoding"):
            check(replacement)
        check(replacement)

    # Identical bytes but a preloaded-only wrapper ignores padding, unlike prepend.
    with patch.object(TinyTokenizer, "__call__", None), pytest.raises(EvaluatorError, match="encoding"):
        check(replacement)
    with patch.object(ds, "preparation_encoding_fingerprint", "changed"), pytest.raises(EvaluatorError, match="encoding"):
        check(replacement)
    custom = deepcopy(state)
    with patch.object(replacement, "core_eval_tokenizer_identity", lambda: {"backend": custom}):
        check(replacement)
        custom["merges"].clear()
        with pytest.raises(EvaluatorError, match="encoding"):
            check(replacement)
    check(replacement)
    with patch.object(replacement.backend_tokenizer, "to_str", lambda: json.dumps(state).encode()):
        check(replacement)  # json.loads also accepts bytes
    assert ds.preparation_encoding_fingerprint == expected


def test_unknown_tokenizer_disables_persistent_cache(artifact, tmp_path):
    from flash_core_eval.evaluator import EvaluatorError, _load_dataset

    tokenizer = TinyTokenizer()
    tokenizer.core_eval_tokenizer_identity = lambda: None
    for _ in range(2):
        ds = load_prepared(artifact, "cap16", tokenizer=tokenizer, cache_dir=tmp_path / "cache")
        assert not Path(ds.source).exists()
    assert not (tmp_path / "cache").exists()
    assert list(ds.row(0).token_ids) == expected_prepared(tokenizer)[0]["ids"]
    assert _load_dataset(ds, tokenizer, None, 258, True)[0] is ds
    tokenizer.core_eval_tokenizer_identity = None
    assert _load_dataset(ds, tokenizer, None, 258, True)[0] is ds
    tokenizer.pad_token_id = 7
    with pytest.raises(EvaluatorError, match="encoding"):
        _load_dataset(ds, tokenizer, None, 258, True)


def test_stock_keyword_forwarding_tokenizer():
    class StockTokenizer(TinyTokenizer):
        def encode(self, texts, prepend=None, append=None, num_threads=8):
            return super().__call__(texts, prepend=prepend, append=append)

        def __call__(self, texts, **kwargs):
            return self.encode(texts, **kwargs)

    assert D._encode_batch(StockTokenizer(), ["Q"], 1) == [[1, ord("Q") + 4]]


@pytest.mark.parametrize("config,valid_cap,tampered_cap", [("full", None, 16), ("cap16", 16, None)])
def test_manifest_cap_must_match_config_before_cache(tmp_path, tok, config, valid_cap, tampered_cap):
    artifact = make_artifact(tmp_path / "artifact", config, valid_cap, tiny_rows(), TINY_TASKS)
    cache = tmp_path / "cache"
    load_prepared(artifact, config, tokenizer=tok, cache_dir=cache)
    path = artifact / "manifests" / f"{config}.json"
    manifest = json.loads(path.read_text())
    manifest["cap"] = tampered_cap
    path.write_text(json.dumps(manifest))
    with (patch.object(D, "_prepared_fingerprint", side_effect=AssertionError("premature lookup")),
          pytest.raises(DataError, match="manifest cap")):
        load_prepared(artifact, config, tokenizer=tok, cache_dir=cache)


def test_strict_rust_rebuilds_corrupt_cache(rust_module, artifact, tok, tmp_path, monkeypatch):
    monkeypatch.setenv("CORE_EVAL_RUST_MODULE_DIR", str(rust_module))
    cache = tmp_path / "cache"
    expected = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache).content_digest()
    cpath = next(cache.glob("*.corebin"))
    cpath.write_bytes(b"corrupt")
    recovered = load_prepared(artifact, "cap16", tokenizer=tok, cache_dir=cache,
                              backend="rust", strict=True)
    assert recovered.content_digest() == expected
    assert recovered.source == f"rust:{cpath}"
    assert read_prepared(cpath).content_digest() == expected


def test_explicit_hf_style_bos_id_changes_prepared_cache(artifact, tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"[UNK]": 0, "[BOS1]": 1, "[BOS2]": 2, "ctx": 3, "ans": 4}, unk_token="[UNK]"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()

    class HFStyleTokenizer:
        def __init__(self, bos):
            self.backend_tokenizer = backend
            self.bos_token_id = bos

        def __len__(self):
            return self.backend_tokenizer.get_vocab_size()

        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [encoding.ids for encoding in self.backend_tokenizer.encode_batch(
                texts, add_special_tokens=add_special_tokens)]}

    first, second = HFStyleTokenizer(1), HFStyleTokenizer(2)
    assert first.backend_tokenizer.to_str() == second.backend_tokenizer.to_str()
    assert not hasattr(first, "bos_token") and not hasattr(second, "bos_token")
    cache = tmp_path / "cache"
    ds1 = load_prepared(artifact, "cap16", tokenizer=first, cache_dir=cache)
    ds2 = load_prepared(artifact, "cap16", tokenizer=second, cache_dir=cache)
    assert ds1.row(0).token_ids[0] == 1
    assert ds2.row(0).token_ids[0] == 2
    assert ds1.row(0).token_ids[1:] == ds2.row(0).token_ids[1:]
    assert ds1.source != ds2.source
    ds3 = load_prepared(artifact, "cap16", tokenizer=second, cache_dir=cache)
    assert ds3.source == ds2.source
    assert ds3.row(0).token_ids[0] == 2


def test_model_rank_text_digest_bound_to_manifest_and_prepared_routes(rank_artifact, tok, tmp_path, monkeypatch):
    manifest_path = rank_artifact / "manifests" / "full.json"
    manifest = json.loads(manifest_path.read_text())
    text_path = rank_artifact / "rank_text.json"
    text_path.write_text(json.dumps({row["question_id"]: row["prompt"] for row in rank_rows_artifact()}))
    digest = D._sha256_file(text_path)
    manifest["rank_text"] = {"path": text_path.name, "sha256": digest}
    manifest_path.write_text(json.dumps(manifest))
    path = make_rank_sidecar(rank_artifact, "model", RANK_ROWS, manifest=manifest,
        meta_overrides={"embedding.kind": "pinned_model", "embedding.source": "model:local@" + "a" * 40,
                        "embedding.model": "local", "embedding.revision": "a" * 40,
                        "embedding.rank_text_sha256": digest})
    assert D.load_rank_sidecar(path, manifest=manifest).task_sizes == {"taskA": 4, "taskB": 2}
    metadata = json.loads(path.read_text())
    metadata["embedding"]["rank_text_sha256"] = "0" * 64
    path.write_text(json.dumps(metadata))
    with pytest.raises(DataError, match="rank.text"):
        D.load_rank_sidecar(path, manifest=manifest)
    metadata["embedding"]["rank_text_sha256"] = digest
    path.write_text(json.dumps(metadata))
    cache = tmp_path / "cache"
    monkeypatch.setenv("FCE_CACHE_DIR", str(cache))
    ds = load_prepared(rank_artifact, "full", tokenizer=tok, cache_dir=cache)
    ready = load_prepared(rank_artifact, "full", tokenizer=tok, cache_dir=cache)
    assert ds.source == ready.source
    assert ds.manifest_rank_text_sha256 == ready.manifest_rank_text_sha256 == digest
    from fixtures import make_tiny_model
    from flash_core_eval import FlashCoreEval, ModelAdapter
    model = make_tiny_model(1234, 128, 32, 2, 2, 2, 16, 64)
    adapter = ModelAdapter(model, tok, attention="standard", project="head")
    for source in ((rank_artifact, "full"), ready):
        result = FlashCoreEval(adapter, batch_size=4).prepare_eval(source, ranks=path, stratified_cap=2).evaluate()
        assert result.selection == "stratified"
    metadata["embedding"]["rank_text_sha256"] = "0" * 64
    path.write_text(json.dumps(metadata))
    for source in ((rank_artifact, "full"), ready):
        with pytest.raises(DataError, match="rank.text"):
            FlashCoreEval(adapter, batch_size=4).prepare_eval(source, ranks=path, stratified_cap=2).evaluate()
    metadata["embedding"].update(kind="supplied_matrix", source="matrix:test", model=None, revision=None)
    path.write_text(json.dumps(metadata))
    assert D.load_rank_sidecar(path, manifest=manifest).task_sizes == {"taskA": 4, "taskB": 2}


def test_special_ids_resolve_without_token_strings():
    from types import SimpleNamespace
    tokenizer = SimpleNamespace(bos_token_id=0, eos_token_id=0, pad_token_id=0)
    identity = D.tokenizer_identity(tokenizer)
    assert (identity["bos_id"], identity["eos_id"], identity["pad_id"]) == (0, 0, 0)
    assert D.get_eos_token_id(tokenizer) == 0 and D.get_pad_token_id(tokenizer) == 0
    tokenizer.eos_token_id = tokenizer.pad_token_id = None
    assert D.get_eos_token_id(tokenizer) is None and D.get_pad_token_id(tokenizer) == 0
    tokenizer.get_bos_token_id = lambda: 2
    tokenizer.get_eos_token_id = lambda: 1
    tokenizer.get_pad_token_id = lambda: 0
    assert (D.get_bos_token_id(tokenizer), D.get_eos_token_id(tokenizer), D.get_pad_token_id(tokenizer)) == (2, 1, 0)
    tokenizer.get_bos_token_id = lambda: None
    with pytest.raises(DataError, match="BOS"):
        D.get_bos_token_id(tokenizer)


@pytest.mark.parametrize("eos,pad", [("<sep>", "ans"), ("<bos>", "<bos>"), (None, None)])
def test_real_hf_special_content_and_no_automatic_eos(tmp_path, eos, pad):
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"<bos>": 0, "<unk>": 1, "ctx": 2, "ans": 3, "<": 4, ">": 5, "sep": 6, "<sep>": 7}, unk_token="<unk>"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    backend.post_processor = tokenizers.processors.TemplateProcessing(
        single="<bos> $A <sep>", special_tokens=[("<bos>", 0), ("<sep>", 7)])
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend, bos_token="<bos>",
        eos_token=eos, pad_token=pad, unk_token="<unk>")
    row = dict(tiny_rows()[-1], prompt="<bos> ctx", full=f"<bos> ctx {eos or '<sep>'} ans")
    artifact = make_artifact(tmp_path / "art", "full", None, [row], [TINY_TASKS[-1]])
    ds = load_prepared(artifact, "full", tokenizer=tokenizer, cache_dir=tmp_path / "cache")
    expected = [0] + tokenizer(row["full"], add_special_tokens=False)["input_ids"]
    assert list(ds.row(0).token_ids) == expected
    assert expected[:2] == [0, 0] and expected[-1] == 3
    assert ds.row(0).score_end == len(expected)
    if eos == "<bos>":
        assert 0 in expected[ds.row(0).score_start:ds.row(0).score_end]
    assert D.get_eos_token_id(tokenizer) == tokenizer.eos_token_id
    assert D.get_pad_token_id(tokenizer) == (tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)


def test_real_hf_split_special_tokens_invalidates_cache(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {"<unk>": 0, "<bos>": 1, "ctx": 2, "ans": 3, "<": 4, ">": 5, "sep": 6, "<sep>": 7}, unk_token="<unk>"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend,
        bos_token="<bos>", eos_token="<sep>", pad_token="<sep>", unk_token="<unk>")
    row = dict(tiny_rows()[-1], prompt="ctx <sep>", full="ctx <sep> ans")
    artifact = make_artifact(tmp_path / "art", "full", None, [row], [TINY_TASKS[-1]])
    import copy
    from fixtures import make_tiny_model
    from flash_core_eval import FlashCoreEval, ModelAdapter
    from flash_core_eval.evaluator import EvaluatorError

    class WrappedTokenizer:
        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def __getattr__(self, name):
            return getattr(self.tokenizer, name)

    model = make_tiny_model(1234, 8, 32, 1, 2, 2, 16, 32)
    fingerprints = []
    for split, expected, span in ((False, [1, 2, 7, 3], (3, 4)), (True, [1, 2, 4, 6, 5, 3], (5, 6))):
        tokenizer.split_special_tokens = split
        ds = load_prepared(artifact, "full", tokenizer=tokenizer, cache_dir=tmp_path / "cache")
        ready = load_prepared(artifact, "full", tokenizer=tokenizer, cache_dir=tmp_path / "cache")
        assert ds.source == ready.source
        assert list(ds.row(0).token_ids) == list(ready.row(0).token_ids) == expected
        assert (ds.row(0).score_start, ds.row(0).score_end) == span
        fingerprints.append(Path(ds.source).stem)
        for prepared in (ds, ready):
            equivalent = copy.deepcopy(tokenizer)
            equivalent.name_or_path = "cosmetic-copy"
            equivalent("ctx", padding="max_length", truncation=True, max_length=10)
            adapter = ModelAdapter(model, WrappedTokenizer(equivalent), attention="standard", project="head")
            assert FlashCoreEval(adapter, batch_size=4).prepare_eval(prepared).evaluate().counts.questions_evaluated == 1
            for change in ("split", "backend", "eos", "pad"):
                changed = copy.deepcopy(tokenizer)
                if change == "split":
                    changed.split_special_tokens = not split
                elif change == "backend":
                    changed.backend_tokenizer.normalizer = tokenizers.normalizers.Lowercase()
                else:
                    setattr(changed, change + "_token", "<unk>")
                handle = model.model.register_forward_pre_hook(lambda *_: pytest.fail("encoding conflict reached forward"))
                try:
                    with pytest.raises(EvaluatorError, match="encoding"):
                        adapter = ModelAdapter(model, changed, attention="standard", project="head")
                        FlashCoreEval(adapter, batch_size=4).prepare_eval(prepared).evaluate()
                finally:
                    handle.remove()
            # The preparation tokenizer itself can be mutated after loading.
            tokenizer.split_special_tokens = not split
            try:
                with pytest.raises(EvaluatorError, match="encoding"):
                    adapter = ModelAdapter(model, tokenizer, attention="standard", project="head")
                    FlashCoreEval(adapter, batch_size=4).prepare_eval(prepared).evaluate()
            finally:
                tokenizer.split_special_tokens = split
    assert fingerprints[0] != fingerprints[1]


def test_unsupported_kwargs_tokenizer_fails_before_cache(artifact, tmp_path):
    class Unsupported(TinyTokenizer):
        def __call__(self, texts, **kwargs):
            return super().__call__(texts)
    with pytest.raises(DataError, match="explicit"):
        load_prepared(artifact, "cap16", tokenizer=Unsupported(), cache_dir=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_hf_style_list_of_mapping_batch_output():
    class Tokenizer:
        def __call__(self, texts, add_special_tokens=False):
            return [{"input_ids": [4, 5]} for _ in texts]
    assert D._encode_batch(Tokenizer(), ["Q"], 0) == [[0, 4, 5]]
