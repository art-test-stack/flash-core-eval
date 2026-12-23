"""Opt-in stratified-sampling rank metadata over the stock FULL rendered dataset (task R1).

This module builds **independently versioned ranking metadata** on top of the
D1 stock artifacts. It never re-renders prompts, never tokenizes, and never
touches the evaluator or attention code. Stock cap16/cap500/full configs are
unchanged: demos for any stratified cap come from the FULL-population
stock-rendered prompts (R2 concern), so no per-cap prompts are produced here.

Pipeline (all deterministic given the recorded seed + configs):
  1. Read the staged ``full`` config's task/question IDs and verify its shard
     hashes and row counts. Model embeddings use the separately hashed
     ``rank_text/full.json`` mapping of raw MC queries, LM contexts, and sorted
     unlabeled schema contexts. Scored prompts remain available only through
     an explicit rendering-inspection request.
  2. Embed question/context text through an explicit embedding source:
       * ``matrix:<path.npz|path.json>`` supplies a matrix aligned by stable
         question IDs. Exact ID coverage, finite dimensions and its content
         digest are verified without requiring a text sidecar.
       * ``model:<name>@<40-hex-revision>`` uses an immutable model commit via
         optional ``sentence-transformers`` (lazy import). Its revision and
         text digest are recorded. Tests use a deterministic encoder stub.
     The default embedding model and revision remain an open decision. Every
     generation request must provide an explicit embedding source.
  3. Within each task, form a small number of semantic strata with a minimal,
     pinned clustering strategy: deterministic Lloyd k-means over L2-normalized
     embeddings (cosine distance), seeded initial centroids (numpy
     ``default_rng(seed)`` choice without replacement), empty clusters re-seeded
     to the farthest point, convergence on unchanged assignments or
     ``--kmeans-max-iter``. Stratum count rule (documented, avoids too many
     strata for cap16):
         H_t = max(1, min(max_strata, N_t // min_stratum_size))
     with defaults ``max_strata=8``, ``min_stratum_size=32``. Small tasks get a
     single stratum (plain seeded sampling); big tasks get at most 8 strata.
  4. Seeded random permutation without replacement inside each stratum
     (``random.Random(derive_seed(seed, task, stratum))``), then a deterministic
     proportionally interleaved NESTED rank: stratum h's j-th drawn item gets the
     exact rational ideal position p = (j+1) * N_t / N_{t,h}; all N_t items are
     sorted by (p, stratum, j) and assigned ranks 1..N_t. Allocation/rounding:
     this is largest-remainder/Bresenham-style proportional interleaving; the
     per-stratum count at cap n stays within H_t+1 of the ideal n*N_{t,h}/N_t.
     Small-stratum coverage rule: a stratum h is first entered at cap
     approximately N_t / N_{t,h}; with balanced strata and H_t <= 8, cap16
     already draws from every stratum of tasks with N_t >= ~16 * max_h N_{t,h}.
     Nesting is structural: **cap n selects exactly the ranks <= min(n, N_t)**,
     so every larger cap includes every smaller cap.

Sidecar layout (independent of the rendered dataset; references it only by
fingerprint/hash)::

  <dataset_dir>/ranks/<name>.parquet   columns: task, question_id, stratum(int32), rank(int32)
  <dataset_dir>/ranks/<name>.json      metadata: schema_version, name, config, seed,
                                       dataset {manifest, fingerprint, content_sha256, num_rows},
                                       embedding {source/model/revision/dim/preprocessing},
                                       clustering {algorithm, params, per-task N_t/H_t/N_{t,h}},
                                       sampling scheme, num_rows, files[] sha256, content_sha256,
                                       redistribution_status

The rank content hash covers the canonical (task, question_id, stratum, rank)
rows sorted by (task, rank), so any tampering with the parquet is detected.

For offline CPU generation, set DATASET to the rendered dataset directory and
EMBEDDINGS to the input .npz file. Use an environment with numpy, pyarrow, pyyaml and jinja2.

  python dataset/rank.py generate --dataset "$DATASET" --config full \
      --embeddings "matrix:$EMBEDDINGS" --name stratified-seed0 --seed 0
  python dataset/rank.py validate --dataset "$DATASET" --ranks "$DATASET/ranks/stratified-seed0.json"
  python dataset/rank.py select --ranks "$DATASET/ranks/stratified-seed0.json" --cap 16

User-supplied alternative rank files (parquet, optionally with a sibling .json
metadata file) are accepted by ``validate``: ranks must be a complete
permutation of 1..N_t within every task, the ID set must match the source full
population exactly, and -- when metadata is present -- strata/population counts,
dataset fingerprint and content hashes must match the source.

Dependencies: numpy + pyarrow (both already transitive via ``datasets``; an
explicit pin in pyproject is requested from the coordinator). The optional
``sentence-transformers`` encoder path is never imported unless ``model:`` is
used. Publication is OUT OF SCOPE: CORE redistribution rights are unverified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import re
import sys
from fractions import Fraction
from pathlib import Path
from runpy import run_path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Load the dependency-free wire specification without importing Torch or the runtime.
_root = Path(__file__).resolve().parents[1]
_format = Path("flash_core_eval/_rank_format.py")
_wire = run_path(str(_root / _format if (_root / _format).is_file() else _root / "src" / _format))
RANK_SCHEMA_VERSION = _wire["RANK_SCHEMA_VERSION"]
RANK_COLUMNS = _wire["RANK_COLUMNS"]
rank_content_hash = _wire["rank_content_hash"]
canonical_rank_bytes = _wire["canonical_rank_bytes"]

DEFAULT_CONFIG = "full"
DEFAULT_SEED = 0
# Documented clustering defaults (final values are an OPEN coordinator/user decision).
DEFAULT_MAX_STRATA = 8
DEFAULT_MIN_STRATUM_SIZE = 32
DEFAULT_KMEANS_MAX_ITER = 100
DEFAULT_EMBED_BATCH_SIZE = 256
# The default embedding model/revision remains a coordinator/user decision.
# Generation requires an explicit supplied matrix or immutable model pin.


# ---------------------------------------------------------------------------
# Hashing / seeds
# ---------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_seed(*parts):
    """Deterministic cross-process integer seed from string parts (sha256-based,
    not affected by PYTHONHASHSEED)."""
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


# ---------------------------------------------------------------------------
# Source dataset (staged D1 artifact) reading -- no rendering, no tokenization
# ---------------------------------------------------------------------------
def read_manifest(dataset_dir, config=DEFAULT_CONFIG):
    mpath = Path(dataset_dir) / "manifests" / f"{config}.json"
    return json.loads(mpath.read_text(encoding="utf-8"))


def verify_dataset_files(dataset_dir, manifest):
    """Verify per-file sha256 + total row count of the staged config. Returns shard paths."""
    out = Path(dataset_dir)
    paths = []
    n = 0
    for entry in manifest["files"]:
        p = out / entry["path"]
        if not p.is_file():
            raise FileNotFoundError(f"source artifact file missing: {p}")
        actual = sha256_file(p)
        if actual != entry["sha256"]:
            raise ValueError(f"tamper detected: {entry['path']} sha256 {actual} != manifest {entry['sha256']}")
        pf = pq.ParquetFile(p)
        n += pf.metadata.num_rows
        paths.append(p)
    if manifest.get("num_rows") is not None and n != manifest["num_rows"]:
        raise ValueError(f"row count mismatch: files hold {n}, manifest {manifest['num_rows']}")
    return paths, n


def load_rank_text(dataset_dir, manifest, question_ids=None):
    """Load verified question/context text keyed by the full population's IDs."""
    entry = manifest.get("rank_text")
    if entry is None:
        raise ValueError("full artifact needs a rank_text sidecar for model embeddings")
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("rank_text path must be relative to the dataset")
    path = Path(dataset_dir) / relative
    if sha256_file(path) != entry["sha256"]:
        raise ValueError("rank_text digest mismatch")
    text = json.loads(path.read_text(encoding="utf-8"))
    if question_ids is None:
        _, tasks = load_population(dataset_dir, manifest["config"], columns=("task", "question_id"))
        question_ids = [qid for entries in tasks.values() for qid, _ in entries]
    ids = set(question_ids)
    if not isinstance(text, dict) or set(text) != ids or not all(isinstance(value, str) for value in text.values()):
        raise ValueError("rank_text must contain exactly the population IDs with string text")
    return text


def load_population(dataset_dir, config=DEFAULT_CONFIG, columns=None):
    """Read IDs with verified ranking text, or explicitly selected scored columns.

    Explicit ``columns`` keeps the rendering-inspection API available. Model
    embeddings always read the separate question/context sidecar.
    """
    manifest = read_manifest(dataset_dir, config)
    paths, _n = verify_dataset_files(dataset_dir, manifest)
    cols = list(columns) if columns is not None else ["task", "question_id"]
    tasks = {}
    seen = set()
    for p in paths:
        pf = pq.ParquetFile(p)
        missing = [c for c in cols if c not in pf.schema_arrow.names]
        if missing:
            raise ValueError(f"{p} lacks columns {missing}; rank generation needs at most "
                             "task/question_id/prompt (gold/choices/full are never read)")
        for row in pf.read(columns=cols).to_pylist():
            task, qid = row["task"], row["question_id"]
            if not qid.startswith(task + "/"):
                raise ValueError(f"question_id {qid!r} does not start with task {task!r} + '/'")
            if qid in seen:
                raise ValueError(f"duplicate question_id in source dataset: {qid}")
            seen.add(qid)
            entry = (qid, row["prompt"]) if "prompt" in row else (qid, None)
            tasks.setdefault(task, []).append(entry)
    manifest_tasks = {t["task"] for t in manifest["tasks"]}
    if set(tasks) != manifest_tasks:
        raise ValueError(f"task set mismatch: parquet {sorted(tasks)} vs manifest {sorted(manifest_tasks)}")
    if columns is None:
        text = load_rank_text(dataset_dir, manifest, seen)
        tasks = {task: [(qid, text[qid]) for qid, _ in entries] for task, entries in tasks.items()}
    return manifest, tasks


# ---------------------------------------------------------------------------
# Pluggable embedding sources
# ---------------------------------------------------------------------------
def load_supplied_embeddings(path):
    """Load a supplied embedding matrix aligned by stable question IDs.

    Formats: ``.npz`` with arrays ``question_ids`` (str) and ``embeddings`` (2D),
    or ``.json`` ``{"question_ids": [...], "embeddings": [[...], ...]}``.
    Returns (ids, matrix float64). Validates rectangular, finite, non-empty.
    """
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            if "question_ids" not in z or "embeddings" not in z:
                raise ValueError(f"{path}: npz must contain 'question_ids' and 'embeddings' arrays")
            ids = [str(x) for x in z["question_ids"].tolist()]
            mat = np.asarray(z["embeddings"], dtype=np.float64)
    elif path.suffix == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        ids = [str(x) for x in obj["question_ids"]]
        mat = np.asarray(obj["embeddings"], dtype=np.float64)
    else:
        raise ValueError(f"supplied embeddings must be .npz or .json, got {path}")
    if mat.ndim != 2 or mat.shape[0] != len(ids):
        raise ValueError(f"embeddings must be a 2D array with one row per question_id; "
                         f"got shape {mat.shape} for {len(ids)} ids")
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError("embedding matrix is empty")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate question_ids in supplied embeddings")
    if not np.isfinite(mat).all():
        raise ValueError("supplied embeddings contain non-finite values")
    return ids, mat


def embed_with_model(texts, model, revision, batch_size):
    """Encode texts with a pinned sentence-transformers model (lazy optional import).

    This path downloads/loads a real encoder; it is NOT used by the tests and
    requires the optional ``sentence-transformers`` package (dependency request
    goes to the coordinator -- it is deliberately not a runtime dependency).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise RuntimeError(
            "embedding source 'model:' requires the optional 'sentence-transformers' package "
            "and downloads the encoder; for offline/synthetic runs use 'matrix:<path>'. "
            "(Dependency to be approved/added by the coordinator.)") from e
    st = SentenceTransformer(model, revision=revision)
    emb = st.encode(list(texts), batch_size=batch_size, normalize_embeddings=True,
                    show_progress_bar=False)
    return np.asarray(emb, dtype=np.float64)


def resolve_embeddings(source, question_ids, texts, batch_size=DEFAULT_EMBED_BATCH_SIZE):
    """Resolve an embedding source to a matrix aligned with ``question_ids``.

    ``source``: ``matrix:<path>`` or ``model:<name>@<40-hex-revision>``.
    Returns (matrix float32 aligned to question_ids, embedding config dict).
    For supplied matrices the ID sets must match EXACTLY (full coverage, no extras).
    """
    if source.startswith("matrix:"):
        ids, mat = load_supplied_embeddings(source[len("matrix:"):])
        if len(ids) != len(question_ids) or set(ids) != set(question_ids):
            missing = sorted(set(question_ids) - set(ids))
            extra = sorted(set(ids) - set(question_ids))
            raise ValueError(
                f"supplied embeddings must cover exactly the {len(question_ids)} source question IDs; "
                f"missing {len(missing)} (e.g. {missing[:3]}), unexpected {len(extra)} (e.g. {extra[:3]})")
        index = {qid: i for i, qid in enumerate(ids)}
        mat = mat[[index[q] for q in question_ids]]
        cfg = {"kind": "supplied_matrix", "source": source, "model": None, "revision": None,
               "dim": int(mat.shape[1]), "sha256": sha256_file(source[len("matrix:"):])}
    elif source.startswith("model:"):
        spec = source[len("model:"):]
        if "@" in spec:
            model, revision = spec.rsplit("@", 1)
        else:
            model, revision = spec, None
        if revision is None or re.fullmatch(r"[0-9a-fA-F]{40}", revision) is None:
            raise ValueError("model embeddings require an immutable 40-hex revision")
        mat = embed_with_model(texts, model, revision, batch_size)
        if mat.shape[0] != len(question_ids):
            raise ValueError("encoder returned wrong number of rows")
        cfg = {"kind": "pinned_model", "source": source, "model": model, "revision": revision,
               "dim": int(mat.shape[1])}
    else:
        raise ValueError(f"unknown embedding source {source!r}; expected 'matrix:<path>' or 'model:<name>@<40-hex-revision>'")
    cfg["preprocessing"] = {
        "l2_normalize": True,
        "compute_dtype": "float64 (matrix stored float32)",
        "text": "separate raw question/context rank_text sidecar" if source.startswith("model:") else "supplied matrix",
    }
    return mat.astype(np.float32), cfg


# ---------------------------------------------------------------------------
# Clustering into strata (minimal pinned strategy: seeded Lloyd k-means, cosine)
# ---------------------------------------------------------------------------
def stratum_count(n_t, max_strata=DEFAULT_MAX_STRATA, min_stratum_size=DEFAULT_MIN_STRATUM_SIZE):
    """H_t = max(1, min(max_strata, N_t // min_stratum_size))."""
    return max(1, min(max_strata, n_t // min_stratum_size))


def l2_normalize(mat):
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("zero-norm embedding row cannot be L2-normalized")
    return mat / norms


def kmeans_cosine(x, k, seed, max_iter=DEFAULT_KMEANS_MAX_ITER):
    """Deterministic Lloyd k-means on L2-normalized rows (cosine via dot product).

    Init: ``numpy.random.default_rng(seed).choice(n, k, replace=False)`` rows as
    centroids. Each iteration: assign to argmax cosine (ties -> lowest stratum
    index via argmax); empty clusters are re-seeded to the point farthest from
    its assigned centroid (ties -> lowest index); centroids are the normalized
    means. Stops on unchanged assignments or after ``max_iter``. Returns int64
    labels in 0..k-1.
    """
    n = x.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"k={k} out of range for n={n}")
    x64 = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    cents = x64[rng.choice(n, size=k, replace=False)].copy()
    labels = None
    for _ in range(max_iter):
        sims = x64 @ cents.T
        new_labels = np.argmax(sims, axis=1)
        for h in range(k):
            if not np.any(new_labels == h):
                margin = 1.0 - sims[np.arange(n), new_labels]
                cents[h] = x64[int(np.argmax(margin))]
        for h in range(k):
            mask = new_labels == h
            if np.any(mask):
                c = x64[mask].mean(axis=0)
                nc = float(np.linalg.norm(c))
                if nc > 0:
                    cents[h] = c / nc
        if labels is not None and np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
    return labels.astype(np.int64)


# ---------------------------------------------------------------------------
# Seeded per-stratum permutation + proportionally interleaved nested ranks
# ---------------------------------------------------------------------------
def interleaved_ranks(sizes):
    """Assign global ranks 1..N_t by sorting exact rational ideal positions
    p(h, j) = (j+1) * N_t / N_{t,h} with ties broken by (stratum, j).

    Returns {(h, j): rank}. Structural nesting: cap n selects ranks <= min(n, N_t).
    """
    n_t = sum(sizes)
    items = []
    for h, size in enumerate(sizes):
        if size <= 0:
            raise ValueError(f"empty stratum {h}; reduce max_strata/min_stratum_size")
        for j in range(size):
            items.append((Fraction((j + 1) * n_t, size), h, j))
    items.sort(key=lambda t: (t[0], t[1], t[2]))
    return {(h, j): r for r, (_, h, j) in enumerate(items, start=1)}


def rank_task(task, qids, mat, seed, max_strata, min_stratum_size, max_iter):
    """Compute (rows, task metadata) for one task.

    rows: [{"task", "question_id", "stratum", "rank"}]; rank is 1-based within the
    task. Sampling within a stratum is a seeded random permutation without
    replacement (NOT nearest-centroid representatives).
    """
    n_t = len(qids)
    k = stratum_count(n_t, max_strata, min_stratum_size)
    x = l2_normalize(mat)
    labels = kmeans_cosine(x, k, derive_seed(seed, "kmeans", task), max_iter)
    perms, sizes, strata_meta = [], [], []
    for h in range(k):
        idxs = [i for i in range(n_t) if int(labels[i]) == h]
        rng = random.Random(derive_seed(seed, "perm", task, h))
        perm = idxs[:]
        rng.shuffle(perm)
        perms.append(perm)
        sizes.append(len(perm))
        strata_meta.append({"stratum": h, "N": len(perm)})
    rank_of = interleaved_ranks(sizes)
    rows = []
    for h, perm in enumerate(perms):
        for j, i in enumerate(perm):
            rows.append({"task": task, "question_id": qids[i],
                         "stratum": h, "rank": rank_of[(h, j)]})
    # self-check: complete permutation 1..N_t
    assert sorted(r["rank"] for r in rows) == list(range(1, n_t + 1))
    return rows, {"task": task, "N_t": n_t, "H_t": k, "strata": strata_meta}


# ---------------------------------------------------------------------------
# Sidecar writing / reading
# ---------------------------------------------------------------------------
def rank_arrow_schema():
    return pa.schema([
        ("task", pa.string()),
        ("question_id", pa.string()),
        ("stratum", pa.int32()),
        ("rank", pa.int32()),
    ])


def write_rank_parquet(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=rank_arrow_schema()), path,
                   compression="snappy")


def default_rank_name(embeddings_source, seed):
    if embeddings_source.startswith("matrix:"):
        tag = Path(embeddings_source[len("matrix:"):]).stem
    else:
        tag = embeddings_source.replace("model:", "model-").replace("@", "-").replace("/", "_")
    return f"stratified-s{seed}-{tag}"


def generate_ranks(dataset_dir, *, embeddings, config=DEFAULT_CONFIG, name=None,
                   seed=DEFAULT_SEED, max_strata=DEFAULT_MAX_STRATA,
                   min_stratum_size=DEFAULT_MIN_STRATUM_SIZE,
                   kmeans_max_iter=DEFAULT_KMEANS_MAX_ITER,
                   embed_batch_size=DEFAULT_EMBED_BATCH_SIZE, out_dir=None):
    """Generate one rank sidecar over the staged full dataset. Returns the metadata dict.

    Reads only the staged Parquet + manifest (no rendering, no tokenization).
    Writes ``<out_dir>/ranks/<name>.parquet`` and ``<out_dir>/ranks/<name>.json``
    (out_dir defaults to dataset_dir).
    """
    manifest, tasks = load_population(dataset_dir, config, columns=("task", "question_id"))
    order = [t["task"] for t in manifest["tasks"]]
    qids, slices = [], {}
    for t in order:
        entries = tasks[t]
        slices[t] = (len(qids), len(qids) + len(entries))
        qids.extend(qid for qid, _ in entries)
    texts = []
    if embeddings.startswith("model:"):
        rank_text = load_rank_text(dataset_dir, manifest, qids)
        texts = [rank_text[qid] for qid in qids]
    mat, emb_cfg = resolve_embeddings(embeddings, qids, texts, embed_batch_size)
    if embeddings.startswith("model:"):
        emb_cfg["rank_text_sha256"] = manifest["rank_text"]["sha256"]

    all_rows, cluster_meta = [], []
    for t in order:
        lo, hi = slices[t]
        rows, tmeta = rank_task(t, qids[lo:hi], mat[lo:hi], seed,
                               max_strata, min_stratum_size, kmeans_max_iter)
        all_rows.extend(rows)
        cluster_meta.append(tmeta)

    out_dir = Path(out_dir) if out_dir is not None else Path(dataset_dir)
    name = name or default_rank_name(embeddings, seed)
    ranks_dir = out_dir / "ranks"
    parquet_path = ranks_dir / f"{name}.parquet"
    json_path = ranks_dir / f"{name}.json"
    write_rank_parquet(all_rows, parquet_path)

    metadata = {
        "schema_version": RANK_SCHEMA_VERSION,
        "artifact": ("core-eval opt-in stratified sampling ranks (R1): metadata only, "
                     "independent of the rendered dataset; cap n selects ranks <= min(n, N_t)"),
        "name": name,
        "config": config,
        "seed": seed,
        "dataset": {
            "manifest": f"manifests/{config}.json",
            "config": config,
            "fingerprint": manifest.get("fingerprint"),
            "content_sha256": manifest.get("content_sha256"),
            "num_rows": manifest.get("num_rows"),
        },
        "embedding": emb_cfg,
        "clustering": {
            "algorithm": "lloyd-kmeans",
            "distance": "cosine (L2-normalized embeddings, float64 accumulation)",
            "init": "seeded rng.choice of k distinct rows, without replacement",
            "empty_cluster": "re-seeded to the point farthest from its centroid (ties: lowest index)",
            "max_iter": kmeans_max_iter,
            "max_strata": max_strata,
            "min_stratum_size": min_stratum_size,
            "stratum_count_rule": "H_t = max(1, min(max_strata, N_t // min_stratum_size))",
            "builder": {"python": platform.python_version(), "numpy": np.__version__,
                        "pyarrow": pa.__version__},
            "tasks": cluster_meta,
        },
        "sampling": {
            "scheme": ("seeded random permutation without replacement per stratum; "
                       "proportionally interleaved nested ranks via exact rational positions "
                       "p=(j+1)*N_t/N_{t,h}, ties by (stratum, j); rank 1..N_t per task; "
                       "cap n selects ranks <= min(n, N_t)"),
            "per_stratum_count_bound": "at cap n, |count_h - n*N_{t,h}/N_t| <= H_t + 1",
            "seed": seed,
        },
        "num_rows": len(all_rows),
        "files": [{"path": f"ranks/{name}.parquet", "sha256": sha256_file(parquet_path),
                   "rows": len(all_rows)}],
        "content_sha256": rank_content_hash(all_rows),
        "redistribution_status": ("staged locally only; do NOT publish "
                                  "(CORE redistribution rights unverified)"),
    }
    json_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return metadata


def load_rank_sidecar(ranks_path):
    """Load rank Parquet and its same-stem JSON metadata when present.
    Returns (rows, metadata-or-None)."""
    p = Path(ranks_path)
    if p.suffix == ".json":
        meta = json.loads(p.read_text(encoding="utf-8"))
        pq_path = p.with_suffix(".parquet")
    else:
        pq_path = p
        meta_path = p.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    if not pq_path.is_file():
        raise FileNotFoundError(f"rank parquet not found: {pq_path}")
    rows = pq.read_table(pq_path).to_pylist()
    return rows, meta


def validate_rank_set(ranks_path, dataset_dir, config=DEFAULT_CONFIG):
    """Validate a (possibly user-supplied) rank sidecar against the source dataset.

    Checks: complete ID coverage (no duplicate/missing question IDs), ranks are a
    complete permutation of 1..N_t per task, N_t matches the source manifest, and
    -- when metadata is present -- dataset fingerprint/content hash match, strata
    counts N_{t,h} match the rows, per-file sha256 and rank content hash recompute.
    Returns a report dict; report["ok"] is True iff every check passes.
    """
    manifest, tasks = load_population(dataset_dir, config, columns=("task", "question_id"))
    rows, meta = load_rank_sidecar(ranks_path)
    report = {"ok": True, "checks": {}, "tasks": {}}

    def fail(key, msg):
        report["checks"][key] = msg
        report["ok"] = False

    def ok(key):
        report["checks"][key] = "ok"

    if meta is not None and meta.get("schema_version") != RANK_SCHEMA_VERSION:
        fail("schema_version", f"unsupported rank schema_version {meta.get('schema_version')}")
    else:
        ok("schema_version")

    # group sidecar rows per task
    by_task = {}
    seen = set()
    dup = None
    for r in rows:
        if r["question_id"] in seen and dup is None:
            dup = r["question_id"]
        seen.add(r["question_id"])
        by_task.setdefault(r["task"], []).append(r)
    if dup is not None:
        fail("id_coverage", f"duplicate question_id in rank file: {dup}")
    else:
        ok("id_coverage_duplicates")

    manifest_n = {t["task"]: t["N_t"] for t in manifest["tasks"]}
    for task, entries in tasks.items():
        src_ids = {qid for qid, _ in entries}
        got = by_task.get(task, [])
        got_ids = {r["question_id"] for r in got}
        rep = {}
        if got_ids != src_ids:
            missing = sorted(src_ids - got_ids)
            extra = sorted(got_ids - src_ids)
            fail("id_coverage", f"task {task}: missing {len(missing)} (e.g. {missing[:3]}), "
                                f"unexpected {len(extra)} (e.g. {extra[:3]})")
            rep["id_coverage"] = "MISMATCH"
        else:
            ok(f"id_coverage:{task}")
            rep["id_coverage"] = "ok"
        n_t = len(src_ids)
        ranks = sorted(r["rank"] for r in got)
        if ranks != list(range(1, n_t + 1)):
            fail("permutation", f"task {task}: ranks are not a complete permutation of 1..{n_t}")
            rep["permutation"] = "MISMATCH"
        else:
            ok(f"permutation:{task}")
            rep["permutation"] = "ok"
        if task in manifest_n and manifest_n[task] != n_t:
            fail("population", f"task {task}: source has N_t={n_t} rows but manifest says {manifest_n[task]}")
        else:
            ok(f"population:{task}")
            rep["N_t"] = n_t
        report["tasks"][task] = rep
    extra_tasks = sorted(set(by_task) - set(tasks))
    if extra_tasks:
        fail("id_coverage", f"rank file has unknown tasks {extra_tasks}")

    if meta is not None:
        if meta.get("config") not in (None, config):
            fail("config", f"rank built for config {meta.get('config')!r}, validating against {config!r}")
        else:
            ok("config")
        ds = meta.get("dataset", {})
        if ds.get("config") not in (None, config):
            fail("dataset_config", f"rank built for config {ds.get('config')!r}, validating against {config!r}")
        else:
            ok("dataset_config")
        if ds.get("fingerprint") is not None and ds.get("fingerprint") != manifest.get("fingerprint"):
            fail("fingerprint", f"rank dataset fingerprint {ds.get('fingerprint')} != manifest {manifest.get('fingerprint')}")
        else:
            ok("fingerprint")
        if ds.get("content_sha256") is not None and ds.get("content_sha256") != manifest.get("content_sha256"):
            fail("dataset_content_sha256", "rank dataset content_sha256 != manifest content_sha256")
        else:
            ok("dataset_content_sha256")
        embedding = meta.get("embedding") or {}
        if embedding.get("kind") == "pinned_model":
            digest = (manifest.get("rank_text") or {}).get("sha256")
            if not digest or embedding.get("rank_text_sha256") != digest:
                fail("rank_text_sha256", "model-derived rank-text digest != full manifest rank_text.sha256")
            else:
                ok("rank_text_sha256")
        if meta.get("num_rows") is not None and meta["num_rows"] != len(rows):
            fail("num_rows", f"metadata num_rows {meta['num_rows']} != {len(rows)} rank rows")
        else:
            ok("num_rows")
        # strata/population counts must match the source rows
        cm = {t["task"]: t for t in meta.get("clustering", {}).get("tasks", [])}
        for task, rep in report["tasks"].items():
            got = by_task.get(task, [])
            row_counts = {}
            for r in got:
                row_counts[r["stratum"]] = row_counts.get(r["stratum"], 0) + 1
            if task not in cm:
                fail("strata_counts", f"metadata missing clustering entry for task {task}")
                continue
            tmeta = cm[task]
            if tmeta.get("N_t") != len(got):
                fail("strata_counts", f"task {task}: metadata N_t {tmeta.get('N_t')} != {len(got)} rank rows")
            meta_counts = {s["stratum"]: s["N"] for s in tmeta.get("strata", [])}
            if meta_counts != row_counts:
                fail("strata_counts", f"task {task}: metadata N_(t,h) {meta_counts} != row counts {row_counts}")
            elif sum(meta_counts.values()) != tmeta.get("N_t"):
                fail("strata_counts", f"task {task}: strata sizes do not sum to N_t")
            else:
                ok(f"strata_counts:{task}")
                rep["H_t"] = tmeta.get("H_t")
                rep["N_th"] = meta_counts
        # content hash + file hash recompute
        if meta.get("content_sha256") is not None:
            actual = rank_content_hash(rows)
            if actual != meta["content_sha256"]:
                fail("content_sha256", f"rank content hash mismatch: {meta['content_sha256']} != {actual}")
            else:
                ok("content_sha256")
        files = meta.get("files") or []
        base = Path(ranks_path).parent
        for fe in files:
            p = base / Path(fe["path"]).name if not Path(fe["path"]).is_absolute() else Path(fe["path"])
            if not p.is_file():
                fail("file_sha256", f"rank metadata lists missing file {fe['path']}")
            elif sha256_file(p) != fe["sha256"]:
                fail("file_sha256", f"{fe['path']} sha256 mismatch (tampered)")
            else:
                ok(f"file_sha256:{Path(fe['path']).name}")
    else:
        report["checks"]["metadata"] = "bare parquet: metadata checks skipped (permutation/coverage/population still enforced)"
    return report


def selection_for_cap(rows, cap):
    """Nested selection: cap n selects, per task, the question IDs with rank <= min(n, N_t).

    Returns {task: [question_id ordered by rank]}.
    """
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    out = {}
    for task, rs in by_task.items():
        lim = min(cap, len(rs))
        sel = sorted((r for r in rs if r["rank"] <= lim), key=lambda r: r["rank"])
        out[task] = [r["question_id"] for r in sel]
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="R1: opt-in stratified-sampling rank sidecars over the stock FULL rendered dataset.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="generate a rank sidecar (offline, CPU, no rendering/tokenization)")
    p_gen.add_argument("--dataset", required=True, help="staged D1 dataset dir (with data/<config>/ + manifests/)")
    p_gen.add_argument("--config", default=DEFAULT_CONFIG)
    p_gen.add_argument("--embeddings", required=True,
                       help="'matrix:<path.npz|json>' (supplied, aligned by question_id) or "
                            "'model:<name>@<40-hex-revision>' (downloads the pinned encoder)")
    p_gen.add_argument("--name", default=None, help="sidecar name; default stratified-s<seed>-<tag>")
    p_gen.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_gen.add_argument("--max-strata", type=int, default=DEFAULT_MAX_STRATA)
    p_gen.add_argument("--min-stratum-size", type=int, default=DEFAULT_MIN_STRATUM_SIZE)
    p_gen.add_argument("--kmeans-max-iter", type=int, default=DEFAULT_KMEANS_MAX_ITER)
    p_gen.add_argument("--embed-batch-size", type=int, default=DEFAULT_EMBED_BATCH_SIZE)
    p_gen.add_argument("--out", default=None, help="output root for ranks/ (default: the dataset dir)")

    p_val = sub.add_parser("validate", help="validate a (user-supplied) rank sidecar against the source dataset")
    p_val.add_argument("--dataset", required=True)
    p_val.add_argument("--config", default=DEFAULT_CONFIG)
    p_val.add_argument("--ranks", required=True, help="ranks <name>.json sidecar or bare .parquet")

    p_sel = sub.add_parser("select", help="print the nested selection for a cap (ranks <= min(cap, N_t))")
    p_sel.add_argument("--ranks", required=True)
    p_sel.add_argument("--cap", type=int, required=True)

    args = parser.parse_args(argv)

    if args.command == "generate":
        meta = generate_ranks(args.dataset, config=args.config, embeddings=args.embeddings,
                              name=args.name, seed=args.seed, max_strata=args.max_strata,
                              min_stratum_size=args.min_stratum_size,
                              kmeans_max_iter=args.kmeans_max_iter,
                              embed_batch_size=args.embed_batch_size, out_dir=args.out)
        print(f"generated ranks/{meta['name']}.parquet + .json: rows={meta['num_rows']} "
              f"seed={meta['seed']} content={meta['content_sha256'][:19]}...")
        for t in meta["clustering"]["tasks"]:
            print(f"  task {t['task']}: N_t={t['N_t']} H_t={t['H_t']} "
                  f"strata={[s['N'] for s in t['strata']]}")
        return 0

    if args.command == "validate":
        report = validate_rank_set(args.ranks, args.dataset, config=args.config)
        print(json.dumps(report, indent=2, sort_keys=True, default=str)[:8000])
        print("VALIDATE:", "OK" if report["ok"] else "FAILED")
        return 0 if report["ok"] else 1

    if args.command == "select":
        rows, _meta = load_rank_sidecar(args.ranks)
        sel = selection_for_cap(rows, args.cap)
        summary = {t: {"selected": len(ids), "cap": args.cap} for t, ids in sel.items()}
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
