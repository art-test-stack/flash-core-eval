"""Standalone one-time stock CORE renderer (task D1).

Renders the stock CORE benchmark exactly as the pinned original evaluator
(nanochat @ NANOCHAT_REVISION, scripts/base_eval.py::evaluate_core +
nanochat/core_eval.py) does, and stages HF Datasets-compatible artifacts
(Parquet + per-config manifest.json) for ``full`` or ``capN`` with a positive
task cap N. CPU only, no model, no tokenizer, no publication.

Stock semantics preserved verbatim (see pinned source):
  * task list/order/types/delimiters/few-shot counts from ``core.yaml``;
  * random baselines from ``eval_meta_data.csv`` (``Random baseline`` percent,
    stored as the fraction b_t = 0.01 * percent used in c_t = (a_t-b_t)/(1-b_t));
  * per task: ``random.Random(1337).shuffle(data)``, then the cap is applied
    (``data[:cap]``) BEFORE any few-shot draw;
  * few-shot draws per evaluated index ``idx``: ``random.Random(1234 + idx)``
    sampling ``num_fewshot`` indices from ``range(len(data))`` excluding ``idx``
    (``len(data)`` is the post-cap length, so demos are cap-dependent);
  * jinja2 prompt templates, exact whitespace/delimiters, LM ``trim``/``strip``
    handling, per-choice rendering for mc/schema and prompt/full for lm.

Row schema (contract C1, one HF Datasets row per example):
  task: str            task label from core.yaml
  question_id: str     "{task}/{source_index}", assigned before shuffle/cap
  source_index: int    index of the example in the original task JSONL file
  type: str            "mc" | "schema" | "lm"
  prompt: str          fully rendered incl. few-shot demos (variable option slot
                       empty; for lm the stripped prompt without continuation)
  choices: list[str]   mc/schema: rendered per-option prompts in original order
                       (stock render output; mc option i == prompt + raw choice i)
  gold: int            mc/schema gold index; -1 for lm
  full: str            lm: rendered prompt WITH continuation; "" otherwise
  demo_ids: list[str]  question_ids of the few-shot demos, in sampled order
  delimiter: str       continuation delimiter of the task

Staging layout under --out (consumable via ``datasets`` and, once published,
``snapshot_download(repo_type="dataset", revision=...)``)::

  <out>/README.md                     minimal dataset card (configs stanza)
  <out>/data/<config>/train-0000i-of-0000n.parquet
  <out>/manifests/<config>.json       per-config manifest (schema_version,
                                      source repo+revision+content hash, cap,
                                      task table with N_t/b_t, per-file sha256,
                                      datasets content fingerprint)

For local CPU staging, set BUNDLE to the zip path and DATASET to the output directory.
Use an environment with datasets, jinja2, pyyaml and pyarrow installed.

  python dataset/build.py download --dest "$BUNDLE"
  python dataset/build.py build --bundle "$BUNDLE" --out "$DATASET" --configs cap16,cap500,full
  python dataset/build.py verify --out "$DATASET" --bundle "$BUNDLE" --configs cap16,cap500,full

Consume locally with ``datasets.load_dataset(out_dir, "cap16")["train"]``.
Publication is OUT OF SCOPE here: task-by-task redistribution rights of the
underlying CORE sources are not verified, so artifacts stay staged locally.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import yaml
from jinja2 import Template

# ---------------------------------------------------------------------------
# Pinned upstream reference (the original CORE evaluator we replicate exactly)
# ---------------------------------------------------------------------------
NANOCHAT_REPO = "https://github.com/karpathy/nanochat"
NANOCHAT_REVISION = "92d63d4e8bb4df75c3b71618f31ddde2378b2bcd"
NANOCHAT_CORE_FILES = ["nanochat/core_eval.py", "scripts/base_eval.py"]
EVAL_BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
PINNED_BUNDLE_SHA256 = "90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200"
PINNED_BUNDLE_LAST_MODIFIED = "2025-10-09T20:41:07Z"

# Stock constants (scripts/base_eval.py / nanochat/core_eval.py @ NANOCHAT_REVISION)
SHUFFLE_SEED = 1337          # random.Random(1337).shuffle(data)
FEWSHOT_SEED_OFFSET = 1234   # random.Random(1234 + idx) for few-shot draws

# Stock configs: name -> per-task cap (None = full population, stock max_per_task=-1)
CONFIGS = {"cap16": 16, "cap500": 500, "full": None}

SCHEMA_VERSION = 1
DEFAULT_SHARD_ROWS = 25_000
WRITE_CHUNK_ROWS = 4_096

TASK_TYPE_MAP = {"multiple_choice": "mc", "schema": "schema", "language_modeling": "lm"}

# Row columns in fixed order (contract C1).
COLUMNS = ["task", "question_id", "source_index", "type", "prompt",
           "choices", "gold", "full", "demo_ids", "delimiter"]

# ---------------------------------------------------------------------------
# Prompt templates: verbatim from nanochat/core_eval.py @ NANOCHAT_REVISION
# ---------------------------------------------------------------------------
MC_TEMPLATE_STR = """
{%- for example in fewshot_examples -%}
{{ example.query }}{{ continuation_delimiter }}{{ example.choices[example.gold] }}

{% endfor -%}
{{ item.query }}{{ continuation_delimiter }}{{ choice }}""".strip()

SCHEMA_TEMPLATE_STR = """
{%- for example in fewshot_examples -%}
{{ example.context_options[example.gold] }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ context }}{{ continuation_delimiter }}{{ item.continuation }}""".strip()

LM_TEMPLATE_STR = """
{%- for example in fewshot_examples -%}
{{ example.context | trim }}{{ continuation_delimiter }}{{ example.continuation }}

{% endfor -%}
{{ item.context | trim }}{{ continuation_delimiter }}{% if include_continuation %}{{ item.continuation }}{% endif %}""".strip()


def _render_prompts(template, item, delimiter, examples, slot, values):
    template = Template(template)
    return [template.render(item=item, continuation_delimiter=delimiter,
                            fewshot_examples=examples or [], **{slot: value})
            for value in values]


def render_prompts_mc(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a multiple choice question (stock verbatim)."""
    return _render_prompts(MC_TEMPLATE_STR, item, continuation_delimiter,
                           fewshot_examples, "choice", item["choices"])


def render_prompts_schema(item, continuation_delimiter, fewshot_examples=None):
    """Render complete prompts for a schema question (stock verbatim)."""
    return _render_prompts(SCHEMA_TEMPLATE_STR, item, continuation_delimiter,
                           fewshot_examples, "context", item["context_options"])


def render_prompts_lm(item, continuation_delimiter, fewshot_examples=None):
    """Render [prompt_without, prompt_with] for a language modeling task (stock verbatim)."""
    prompt, full = _render_prompts(LM_TEMPLATE_STR, item, continuation_delimiter,
                                 fewshot_examples, "include_continuation", [False, True])
    return [prompt.strip(), full]


def render_stem_mc(item, continuation_delimiter, fewshot_examples):
    """The mc prompt with an empty choice slot: rendered option i == stem + item['choices'][i]."""
    return _render_prompts(MC_TEMPLATE_STR, item, continuation_delimiter,
                           fewshot_examples, "choice", [""])[0]


def render_stem_schema(item, continuation_delimiter, fewshot_examples):
    """The schema prompt with an empty context slot (demos + delimiter + continuation)."""
    return _render_prompts(SCHEMA_TEMPLATE_STR, item, continuation_delimiter,
                           fewshot_examples, "context", [""])[0]


# ---------------------------------------------------------------------------
# Bundle loading
# ---------------------------------------------------------------------------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_bundle_root(path):
    p = Path(path)
    if p.is_file():
        return None  # zip, handled by caller
    for cand in (p, p / "eval_bundle"):
        if (cand / "core.yaml").is_file():
            return cand
    raise FileNotFoundError(f"no core.yaml under {p} (or {p}/eval_bundle)")


def resolve_bundle(path):
    """Accept an extracted bundle dir (with or without the eval_bundle/ wrapper) or a zip file.

    Returns (bundle_root, cleanup) where cleanup() removes any temp extraction.
    """
    p = Path(path)
    if p.is_file():
        if p.suffix != ".zip":
            raise ValueError(f"bundle file must be a .zip, got {p}")
        actual = sha256_file(p)
        if actual != PINNED_BUNDLE_SHA256:
            raise ValueError(
                f"bundle zip sha256 {actual} != pinned {PINNED_BUNDLE_SHA256}; "
                "refusing to build from an unpinned source (see --allow-unpinned to override)")
        tmp = tempfile.mkdtemp(prefix="core_eval_bundle_")
        with zipfile.ZipFile(p) as z:
            z.extractall(tmp)
        root = _find_bundle_root(tmp)
        return root, (lambda: shutil.rmtree(tmp, ignore_errors=True))
    root = _find_bundle_root(p)
    return root, (lambda: None)


def download_bundle(dest):
    """Download the pinned eval bundle zip and verify its sha256."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {EVAL_BUNDLE_URL} -> {dest}", flush=True)
    urllib.request.urlretrieve(EVAL_BUNDLE_URL, dest)
    actual = sha256_file(dest)
    if actual != PINNED_BUNDLE_SHA256:
        raise ValueError(f"downloaded bundle sha256 {actual} != pinned {PINNED_BUNDLE_SHA256}")
    print(f"sha256 ok: {actual}")
    return dest


def load_tasks(bundle_root):
    """Stock task list from core.yaml, in file order."""
    with open(Path(bundle_root) / "core.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    tasks = []
    for t in config["icl_tasks"]:
        tasks.append({
            "label": t["label"],
            "dataset_uri": t["dataset_uri"],
            "task_type": t["icl_task_type"],           # multiple_choice | schema | language_modeling
            "num_fewshot": t["num_fewshot"][0],          # stock: num_fewshot[0]
            "continuation_delimiter": t.get("continuation_delimiter", " "),
        })
    return tasks


def load_random_baselines(bundle_root):
    """label -> b_t fraction, exactly as stock uses it: c_t = (a_t - 0.01*pct)/(1 - 0.01*pct)."""
    baselines = {}
    with open(Path(bundle_root) / "eval_meta_data.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            baselines[row["Eval Task"]] = 0.01 * float(row["Random baseline"])
    return baselines


def load_task_items(bundle_root, dataset_uri):
    """[(source_index, item)] in original file order (stock: json.loads(line.strip()) per line)."""
    path = Path(bundle_root) / "eval_data" / dataset_uri
    items = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            items.append((i, json.loads(line.strip())))
    return items


def bundle_content_hash(bundle_root):
    """Deterministic content hash over the CORE-relevant bundle files."""
    root = Path(bundle_root)
    rels = ["core.yaml", "eval_meta_data.csv"]
    data_dir = root / "eval_data"
    for dirpath, _dirnames, filenames in os.walk(data_dir):
        for fn in filenames:
            rels.append(str((Path(dirpath) / fn).relative_to(root)))
    h = hashlib.sha256()
    for rel in sorted(rels):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(sha256_file(root / rel).encode("ascii"))
        h.update(b"\n")
    return "sha256:" + h.hexdigest()


class Bundle:
    """A resolved eval bundle: task config, baselines and content hash."""

    def __init__(self, root, cleanup=lambda: None):
        self.root = Path(root)
        self._cleanup = cleanup
        self.tasks = load_tasks(self.root)
        self.baselines = load_random_baselines(self.root)
        self.content_hash = bundle_content_hash(self.root)

    def close(self):
        self._cleanup()


def load_bundle(path):
    root, cleanup = resolve_bundle(path)
    return Bundle(root, cleanup)


# ---------------------------------------------------------------------------
# Row rendering (stock order: shuffle -> cap -> per-example few-shot draws)
# ---------------------------------------------------------------------------
def question_id(label, source_index):
    return f"{label}/{source_index}"


def iter_task_rows(bundle, task, cap):
    """Yield rendered rows for one task in stock evaluation order.

    Stock order: load JSONL, random.Random(1337).shuffle, then data[:cap]
    (cap applied BEFORE few-shot draws); few-shot draws use
    random.Random(1234 + idx) over the post-cap index range excluding idx.
    """
    label = task["label"]
    tt = task["task_type"]
    cd = task["continuation_delimiter"]
    fs = task["num_fewshot"]
    data = load_task_items(bundle.root, task["dataset_uri"])
    random.Random(SHUFFLE_SEED).shuffle(data)
    if cap is not None and cap > 0:
        data = data[:cap]
    if data and fs >= len(data):
        raise ValueError(f"{label} needs at least {fs + 1} examples for {fs} stock demonstrations")
    for idx, (src, item) in enumerate(data):
        demos = []
        demo_ids = []
        if fs > 0:
            rng = random.Random(FEWSHOT_SEED_OFFSET + idx)
            available = [i for i in range(len(data)) if i != idx]
            picks = rng.sample(available, fs)
            demos = [data[i][1] for i in picks]
            demo_ids = [question_id(label, data[i][0]) for i in picks]
        typ = TASK_TYPE_MAP[tt]
        if tt == "multiple_choice":
            prompt, *choices = _render_prompts(MC_TEMPLATE_STR, item, cd, demos,
                                              "choice", ["", *item["choices"]])
            gold, full = int(item["gold"]), ""
        elif tt == "schema":
            prompt, *choices = _render_prompts(SCHEMA_TEMPLATE_STR, item, cd, demos,
                                              "context", ["", *item["context_options"]])
            gold, full = int(item["gold"]), ""
        elif tt == "language_modeling":
            prompt, full = render_prompts_lm(item, cd, demos)
            choices, gold = [], -1
        else:
            raise ValueError(f"Unsupported task type: {tt}")
        yield {
            "task": label,
            "question_id": question_id(label, src),
            "source_index": src,
            "type": typ,
            "prompt": prompt,
            "choices": choices,
            "gold": gold,
            "full": full,
            "demo_ids": demo_ids,
            "delimiter": cd,
        }


def task_population(bundle, task):
    return len(load_task_items(bundle.root, task["dataset_uri"]))


def iter_config_rows(bundle, cap):
    """Yield all rows of one config: tasks in core.yaml order, stock row order within a task."""
    for task in bundle.tasks:
        yield from iter_task_rows(bundle, task, cap)


def config_task_table(bundle, cap):
    """Manifest task table: full population N_t (never capped) + selected count + b_t."""
    table = []
    for task in bundle.tasks:
        n_t = task_population(bundle, task)
        table.append({
            "task": task["label"],
            "type": TASK_TYPE_MAP[task["task_type"]],
            "dataset_uri": task["dataset_uri"],
            "N_t": n_t,
            "n_selected": n_t if cap is None else min(n_t, cap),
            "random_baseline": bundle.baselines[task["label"]],
        })
    return table


def config_num_rows(task_table):
    return sum(t["n_selected"] for t in task_table)


# ---------------------------------------------------------------------------
# Artifact writing
# ---------------------------------------------------------------------------
def arrow_schema():
    import pyarrow as pa
    return pa.schema([
        ("task", pa.string()),
        ("question_id", pa.string()),
        ("source_index", pa.int64()),
        ("type", pa.string()),
        ("prompt", pa.string()),
        ("choices", pa.list_(pa.string())),
        ("gold", pa.int64()),
        ("full", pa.string()),
        ("demo_ids", pa.list_(pa.string())),
        ("delimiter", pa.string()),
    ])


def canonical_row_bytes(row):
    """Deterministic canonical encoding of one row for content hashing."""
    return (json.dumps({k: row[k] for k in COLUMNS}, ensure_ascii=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def content_hash_header():
    return (json.dumps({"schema_version": SCHEMA_VERSION, "columns": COLUMNS},
                       separators=(",", ":")) + "\n").encode("utf-8")


def _write_shards(out_dir, config, rows_iter, num_rows, shard_rows):
    """Write data/<config>/train-XXXXX-of-YYYYY.parquet shards; return file entries."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    data_dir = Path(out_dir) / "data" / config
    data_dir.mkdir(parents=True, exist_ok=True)
    n_shards = max(1, (num_rows + shard_rows - 1) // shard_rows)
    schema = arrow_schema()
    files = []
    buf = []
    shard_idx = 0
    written_in_shard = 0
    total = 0

    def flush_shard():
        nonlocal shard_idx, buf, written_in_shard
        if not buf:
            return
        name = f"train-{shard_idx:05d}-of-{n_shards:05d}.parquet"
        path = data_dir / name
        table = pa.Table.from_pylist(buf, schema=schema)
        pq.write_table(table, path, compression="snappy", row_group_size=WRITE_CHUNK_ROWS)
        files.append({"path": f"data/{config}/{name}", "sha256": sha256_file(path), "rows": len(buf)})
        shard_idx += 1
        written_in_shard = 0
        buf = []

    for row in rows_iter:
        buf.append(row)
        written_in_shard += 1
        total += 1
        if written_in_shard >= shard_rows:
            flush_shard()
    flush_shard()
    assert total == num_rows, f"rendered {total} rows, expected {num_rows}"
    return files, total


def datasets_fingerprint(shard_paths):
    """Content fingerprint via the datasets library (Hasher over the concatenated
    parquet tables). This is a *content* fingerprint, NOT a HF Hub commit SHA."""
    import datasets
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets.fingerprint import generate_fingerprint
    tables = [pq.read_table(p) for p in shard_paths]
    table = pa.concat_tables(tables) if len(tables) > 1 else tables[0]
    return generate_fingerprint(datasets.Dataset(table))


def _builder_info():
    import datasets
    import jinja2
    import pyarrow
    return {
        "path": "dataset/build.py",
        "schema_version": SCHEMA_VERSION,
        "shuffle_seed": SHUFFLE_SEED,
        "fewshot_seed_offset": FEWSHOT_SEED_OFFSET,
        "python": platform.python_version(),
        "datasets": datasets.__version__,
        "pyarrow": pyarrow.__version__,
        "jinja2": jinja2.__version__,
        "pyyaml": yaml.__version__,
    }


def build_config(bundle, out_dir, config, cap, shard_rows=DEFAULT_SHARD_ROWS, *, include_rank_text=True):
    """Build one config: parquet shards + manifests/<config>.json. Returns the manifest dict."""
    out_dir = Path(out_dir)
    task_table = config_task_table(bundle, cap)
    num_rows = config_num_rows(task_table)
    files, total = _write_shards(out_dir, config, iter_config_rows(bundle, cap), num_rows, shard_rows)

    # content hash + fingerprint over the written rows
    h = hashlib.sha256()
    h.update(content_hash_header())
    import pyarrow.parquet as pq
    for entry in files:
        t = pq.read_table(out_dir / entry["path"])
        for batch in t.to_batches():
            for row in batch.to_pylist():
                h.update(canonical_row_bytes(row))
    content_sha256 = "sha256:" + h.hexdigest()
    fingerprint = datasets_fingerprint([out_dir / e["path"] for e in files])

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "artifact": "core-eval stock CORE rendered dataset (contract C1)",
        "config": config,
        "cap": cap,  # null = full population (stock max_per_task=-1)
        "source": {
            "repo": NANOCHAT_REPO,
            "revision": NANOCHAT_REVISION,
            "evaluator_files": NANOCHAT_CORE_FILES,
            "bundle_url": EVAL_BUNDLE_URL,
            "bundle_sha256_pinned": PINNED_BUNDLE_SHA256,
            "bundle_last_modified": PINNED_BUNDLE_LAST_MODIFIED,
            "content_hash": bundle.content_hash,
        },
        "builder": _builder_info(),
        "columns": COLUMNS,
        "num_rows": total,
        "tasks": task_table,
        "files": files,
        "fingerprint": fingerprint,
        "fingerprint_kind": ("datasets.generate_fingerprint over the concatenated parquet "
                             "tables; content fingerprint, distinct from any HF Hub commit SHA"),
        "content_sha256": content_sha256,
        "redistribution_status": ("staged locally only; task-level redistribution rights of the "
                                  "CORE sources not verified; do NOT publish"),
    }
    if config == "full" and include_rank_text:
        rank_text = {}
        for task in bundle.tasks:
            for source_index, item in load_task_items(bundle.root, task["dataset_uri"]):
                if task["task_type"] == "multiple_choice":
                    text = item["query"]
                elif task["task_type"] == "language_modeling":
                    text = item["context"]
                else:
                    text = "\n".join(sorted(item["context_options"]))
                rank_text[question_id(task["label"], source_index)] = text
        rank_path = out_dir / "rank_text" / "full.json"
        rank_path.parent.mkdir(parents=True, exist_ok=True)
        rank_path.write_text(json.dumps(rank_text, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        manifest["rank_text"] = {"path": "rank_text/full.json", "sha256": sha256_file(rank_path)}
    manifests_dir = out_dir / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    mpath = manifests_dir / f"{config}.json"
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    produced = {entry["path"] for entry in files}
    for path in (out_dir / "data" / config).glob("train-*.parquet"):
        generated = re.fullmatch(r"train-[0-9]{5,}-of-[0-9]{5,}\.parquet", path.name)
        if generated and str(path.relative_to(out_dir)) not in produced:
            path.unlink()
    return manifest


def write_dataset_card(out_dir, configs):
    """Minimal dataset card so `datasets.load_dataset(out, config)` resolves configs."""
    lines = ["---"]
    lines.append("configs:")
    for cfg in configs:
        lines.append(f"- config_name: {cfg}")
        lines.append("  data_files:")
        lines.append(f"  - split: train")
        lines.append(f"    path: data/{cfg}/train-*.parquet")
    lines.append("---")
    lines.append("")
    lines.append("# Staged stock CORE rendered dataset (core-eval, task D1).")
    lines.append("")
    lines.append("Not published. Redistribution rights of the underlying CORE task sources")
    lines.append("are not yet verified; see manifests/<config>.json for provenance, per-file")
    lines.append("sha256 and the datasets content fingerprint.")
    lines.append("")
    (Path(out_dir) / "README.md").write_text("\n".join(lines), encoding="utf-8")


def build_all(bundle, out_dir, configs, shard_rows=DEFAULT_SHARD_ROWS):
    manifests = {}
    configs = list(configs)
    for cfg in configs:
        if cfg != "full" and not re.fullmatch(r"cap[1-9][0-9]*", cfg):
            raise ValueError(f"unknown config {cfg!r}; use full or capN for positive N")
    for cfg in configs:
        cap = None if cfg == "full" else int(cfg[3:])
        print(f"building config {cfg} (cap={cap}) ...", flush=True)
        manifests[cfg] = build_config(bundle, out_dir, cfg, cap, shard_rows)
        print(f"  {cfg}: {manifests[cfg]['num_rows']} rows, fingerprint {manifests[cfg]['fingerprint']}",
              flush=True)
    # the card lists every config staged in this out dir (previous invocations included)
    existing = {p.stem for p in (Path(out_dir) / "manifests").glob("*.json")}
    write_dataset_card(out_dir, sorted(existing | set(manifests)))
    return manifests


# ---------------------------------------------------------------------------
# Verification (deterministic rebuild + tamper detection)
# ---------------------------------------------------------------------------
def read_manifest(out_dir, config):
    mpath = Path(out_dir) / "manifests" / f"{config}.json"
    return json.loads(mpath.read_text(encoding="utf-8"))


def verify_output(out_dir, bundle=None, configs=None):
    """Verify staged artifacts. Returns a report dict; report["ok"] is True iff all checks pass.

    Checks per config: manifest present, every listed file exists with matching sha256,
    content_sha256 and datasets fingerprint recompute from the files. If a bundle is
    given, rows are additionally regenerated and compared field-by-field (stock parity).
    """
    import pyarrow.parquet as pq
    out_dir = Path(out_dir)
    if configs is None:
        configs = sorted(p.stem for p in (out_dir / "manifests").glob("*.json"))
    report = {"ok": True, "configs": {}}
    for cfg in configs:
        rep = {"ok": True, "checks": {}, "rows": None, "mismatches": []}
        try:
            manifest = read_manifest(out_dir, cfg)
        except FileNotFoundError as e:
            rep["ok"] = False
            rep["checks"]["manifest"] = f"missing: {e}"
            report["configs"][cfg] = rep
            report["ok"] = False
            continue
        listed = [entry["path"] for entry in manifest["files"]]
        actual = {str(path.relative_to(out_dir))
                  for path in (out_dir / "data" / cfg).glob("train-*.parquet")}
        paths_ok = len(listed) == len(set(listed)) and set(listed) == actual
        rep["checks"]["shard_paths"] = "ok" if paths_ok else "MISMATCH"
        tasks_ok = True
        if bundle is not None:
            tasks_ok = manifest.get("tasks") == config_task_table(bundle, manifest["cap"])
            rep["checks"]["tasks"] = "ok" if tasks_ok else "MISMATCH"
        # per-file sha256 (tamper detection)
        file_ok = True
        for entry in manifest["files"]:
            p = out_dir / entry["path"]
            if not p.is_file():
                rep["checks"][entry["path"]] = "missing"
                file_ok = False
                continue
            actual = sha256_file(p)
            if actual != entry["sha256"]:
                rep["checks"][entry["path"]] = f"sha256 mismatch: manifest {entry['sha256']} != actual {actual}"
                file_ok = False
            else:
                rep["checks"][entry["path"]] = "sha256 ok"
        rep["checks"]["files"] = "ok" if file_ok else "MISMATCH"
        # content hash + fingerprint recomputed from files (tampered/unreadable -> MISMATCH, never crash)
        h = hashlib.sha256()
        h.update(content_hash_header())
        shard_paths = []
        n_rows = 0
        unreadable = []
        for entry in manifest["files"]:
            p = out_dir / entry["path"]
            if not p.is_file():
                continue
            shard_paths.append(p)
            try:
                t = pq.read_table(p)
            except Exception as e:  # corrupted parquet
                unreadable.append(f"{entry['path']}: {type(e).__name__}: {e}")
                continue
            n_rows += t.num_rows
            try:
                for batch in t.to_batches():
                    for row in batch.to_pylist():
                        h.update(canonical_row_bytes(row))
            except UnicodeDecodeError as e:  # PyArrow can defer UTF-8 decoding until conversion.
                unreadable.append(f"{entry['path']}: {type(e).__name__}: {e}")
        if unreadable:
            rep["checks"]["content_sha256"] = "unreadable (tampered): " + unreadable[0]
            rep["checks"]["fingerprint"] = "unreadable (tampered): " + unreadable[0]
            content_ok = fp_ok = False
        else:
            content_ok = ("sha256:" + h.hexdigest()) == manifest["content_sha256"]
            rep["checks"]["content_sha256"] = "ok" if content_ok else "MISMATCH"
            fp = datasets_fingerprint(shard_paths) if shard_paths else None
            fp_ok = fp == manifest["fingerprint"]
            rep["checks"]["fingerprint"] = "ok" if fp_ok else f"MISMATCH: {manifest['fingerprint']} != {fp}"
        rep["rows"] = n_rows
        rep["checks"]["num_rows"] = "ok" if n_rows == manifest["num_rows"] else "MISMATCH"
        # optional full row parity against a freshly regenerated stock render
        if bundle is not None and not unreadable:
            expected = iter_config_rows(bundle, manifest["cap"])
            mismatches = []
            count = 0
            actual_rows = []
            for p in shard_paths:
                actual_rows.extend(pq.read_table(p).to_pylist())
            for exp in expected:
                count += 1
                if count > len(actual_rows):
                    mismatches.append({"question_id": exp["question_id"], "error": "missing row in artifact"})
                    continue
                act = actual_rows[count - 1]
                for col in COLUMNS:
                    if act[col] != exp[col]:
                        mismatches.append({"question_id": exp["question_id"], "field": col,
                                           "expected": exp[col], "actual": act[col]})
                        if len(mismatches) >= 10:
                            break
                if len(mismatches) >= 10:
                    break
            if count != len(actual_rows):
                mismatches.append({"error": f"row count mismatch: regenerated {count}, artifact {len(actual_rows)}"})
            rep["parity_rows_compared"] = count
            rep["mismatches"] = mismatches
            rep["checks"]["parity_vs_pinned_stock"] = "ok" if not mismatches else f"{len(mismatches)} mismatches"
        rep["ok"] = paths_ok and tasks_ok and file_ok and content_ok and fp_ok and rep["checks"]["num_rows"] == "ok" and not rep["mismatches"]
        report["configs"][cfg] = rep
        report["ok"] = report["ok"] and rep["ok"]
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="Stock CORE dataset renderer (D1): build/verify staged artifacts.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="download the pinned eval bundle zip and verify sha256")
    p_dl.add_argument("--dest", required=True)

    p_build = sub.add_parser("build", help="render configs to parquet + manifests")
    p_build.add_argument("--bundle", required=True, help="eval bundle dir (containing core.yaml, optionally under eval_bundle/) or .zip")
    p_build.add_argument("--out", required=True, help="output directory for the rendered dataset")
    p_build.add_argument("--configs", default=",".join(CONFIGS), help="comma-separated full or capN names for positive N")
    p_build.add_argument("--shard-rows", type=int, default=DEFAULT_SHARD_ROWS)

    p_ver = sub.add_parser("verify", help="verify staged artifacts (hashes, fingerprint, optional stock parity)")
    p_ver.add_argument("--out", required=True)
    p_ver.add_argument("--bundle", default=None, help="if given, regenerate rows and compare field-by-field")
    p_ver.add_argument("--configs", default=None, help="comma-separated; default: all manifests found")

    args = parser.parse_args(argv)

    if args.command == "download":
        download_bundle(args.dest)
        return 0

    if args.command == "build":
        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        bundle = load_bundle(args.bundle)
        try:
            manifests = build_all(bundle, args.out, configs, args.shard_rows)
        finally:
            bundle.close()
        for cfg, m in manifests.items():
            print(f"{cfg}: rows={m['num_rows']} fingerprint={m['fingerprint']} "
                  f"content={m['content_sha256'][:19]}... files={len(m['files'])}")
        return 0

    if args.command == "verify":
        configs = [c.strip() for c in args.configs.split(",")] if args.configs else None
        bundle = load_bundle(args.bundle) if args.bundle else None
        try:
            report = verify_output(args.out, bundle=bundle, configs=configs)
        finally:
            if bundle:
                bundle.close()
        print(json.dumps(report, indent=2, sort_keys=True, default=str)[:8000])
        print("VERIFY:", "OK" if report["ok"] else "FAILED")
        return 0 if report["ok"] else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
