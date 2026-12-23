"""Small deterministic behavioral tests for dataset/rank.py (task R1).

Fixtures are synthetic: a tiny staged "full" dataset (C1 parquet + manifest,
no eval bundle, so rank generation is exercised WITHOUT any rendering or
tokenization) plus synthetic supplied embedding matrices (npz/json) with
planted, well-separated clusters. CPU only, no network, no encoder download.

Covered acceptance: seeded reproducibility; changed embedding matrix -> valid
alternative ranks; nested ranks at caps 16/128/500/full; no duplicate/missing
IDs; coverage/population counts match the source; full prompts untouched;
user-supplied rank validation (permutation + strata/population counts);
embedding-source validation (exact ID coverage).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import rank as R  # noqa: E402

# C1 row columns (frozen contract); rank generation must only need the first
# three text/ID columns and must never read choices/gold/full.
C1_COLUMNS = ["task", "question_id", "source_index", "type", "prompt",
              "choices", "gold", "full", "demo_ids", "delimiter"]

DIM = 8
N_CLUSTERS = 8
# taskA/taskB are large enough for nesting at caps 16/128/500/full; taskC is a
# small task exercising the single-stratum rule.
TASKS = {"taskA": 600, "taskB": 520, "taskC": 20}


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def write_dataset(root, task_sizes, minimal=False):
    """Write a synthetic staged 'full' config: data/full/*.parquet + manifests/full.json."""
    root = Path(root)
    rows = []
    tasks_table = []
    for label, n in task_sizes.items():
        for i in range(n):
            row = {
                "task": label,
                "question_id": f"{label}/{i}",
                "source_index": i,
                "type": "mc",
                "prompt": f"{label} synthetic question number {i} about topic {i % N_CLUSTERS}",
                "choices": ["alpha", "beta"],
                "gold": 0,
                "full": "",
                "demo_ids": [],
                "delimiter": " ",
            }
            if minimal:  # only ID/text columns: proves gold/choices/full are never read
                row = {k: row[k] for k in ("task", "question_id", "prompt")}
            rows.append(row)
        tasks_table.append({"task": label, "type": "mc", "N_t": n, "n_selected": n,
                            "random_baseline": 0.5})
    cols = C1_COLUMNS if not minimal else ["task", "question_id", "prompt"]
    schema = pa.schema([
        ("task", pa.string()), ("question_id", pa.string()), ("source_index", pa.int64()),
        ("type", pa.string()), ("prompt", pa.string()), ("choices", pa.list_(pa.string())),
        ("gold", pa.int64()), ("full", pa.string()), ("demo_ids", pa.list_(pa.string())),
        ("delimiter", pa.string()),
    ]) if not minimal else pa.schema([("task", pa.string()), ("question_id", pa.string()),
                                      ("prompt", pa.string())])
    data_dir = root / "data" / "full"
    data_dir.mkdir(parents=True, exist_ok=True)
    p = data_dir / "train-00000-of-00001.parquet"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), p, compression="snappy")
    manifest = {
        "schema_version": 1,
        "config": "full",
        "cap": None,
        "num_rows": len(rows),
        "columns": cols,
        "tasks": tasks_table,
        "files": [{"path": f"data/full/{p.name}", "sha256": _sha256(p), "rows": len(rows)}],
        "fingerprint": "test-fingerprint-full",
        "content_sha256": "sha256:" + "0" * 64,
    }
    mdir = root / "manifests"
    mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "full.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def make_embeddings(task_sizes, seed=0, alt=False):
    """Synthetic embeddings with planted one-hot clusters (+ tiny seeded noise).

    alt=True permutes the cluster assignment so a changed embedding matrix
    yields different strata/ranks.
    """
    rng = np.random.default_rng(seed)
    ids, vecs = [], []
    for label, n in task_sizes.items():
        for i in range(n):
            c = (i * 5 + 3) % N_CLUSTERS if alt else i % N_CLUSTERS
            v = np.zeros(DIM)
            v[c] = 1.0
            v = v + rng.normal(scale=1e-3, size=DIM)
            ids.append(f"{label}/{i}")
            vecs.append(v)
    return ids, np.array(vecs, dtype=np.float64)


def write_npz(path, ids, mat):
    np.savez(path, question_ids=np.array(ids), embeddings=mat)
    return path


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds_full")
    write_dataset(root, TASKS)
    return root


@pytest.fixture(scope="module")
def emb_npz(tmp_path_factory):
    ids, mat = make_embeddings(TASKS, seed=0)
    return write_npz(tmp_path_factory.mktemp("emb") / "emb.npz", ids, mat)


@pytest.fixture(scope="module")
def emb_alt_npz(tmp_path_factory):
    ids, mat = make_embeddings(TASKS, seed=0, alt=True)
    return write_npz(tmp_path_factory.mktemp("emb_alt") / "emb_alt.npz", ids, mat)


def _generate(dataset_dir, emb, name, seed=0, **kw):
    return R.generate_ranks(dataset_dir, embeddings=f"matrix:{emb}", name=name, seed=seed, **kw)


def _rows(dataset_dir, name):
    return pq.read_table(Path(dataset_dir) / "ranks" / f"{name}.parquet").to_pylist()


# ---------------------------------------------------------------------------
# Clustering / strata rules
# ---------------------------------------------------------------------------
def test_stratum_count_rule():
    assert R.stratum_count(600) == 8          # min(8, 600//32=18)
    assert R.stratum_count(520) == 8          # min(8, 520//32=16)
    assert R.stratum_count(256) == 8          # min(8, 8)
    assert R.stratum_count(100) == 3          # min(8, 3)
    assert R.stratum_count(20) == 1           # small task -> single stratum
    assert R.stratum_count(1) == 1
    assert R.stratum_count(600, max_strata=4) == 4
    assert R.stratum_count(600, min_stratum_size=100) == 6


def test_kmeans_deterministic_and_recovers_planted_clusters():
    ids, mat = make_embeddings({"t": 160}, seed=1)
    x = R.l2_normalize(mat.astype(np.float32))
    lab1 = R.kmeans_cosine(x, 8, seed=123)
    lab2 = R.kmeans_cosine(x, 8, seed=123)
    assert np.array_equal(lab1, lab2), "same seed must give identical labels"
    # planted cluster = i % 8 must map 1:1 onto strata (purity)
    planted = np.array([int(qid.split("/")[1]) % 8 for qid in ids])
    for h in range(8):
        members = planted[lab1 == h]
        assert len(set(members.tolist())) == 1, f"stratum {h} mixes planted clusters"
        assert len(members) == 20
    lab3 = R.kmeans_cosine(x, 8, seed=999)
    assert np.array_equal(np.sort(lab3), np.sort(lab1))  # same partition, maybe relabeled


# ---------------------------------------------------------------------------
# Generation: reproducibility, validity, nesting
# ---------------------------------------------------------------------------
def test_generate_seed_reproducible_byte_identical(dataset_dir, emb_npz, tmp_path):
    m1 = _generate(dataset_dir, emb_npz, "rep1", seed=0)
    m2 = _generate(dataset_dir, emb_npz, "rep2", seed=0)
    assert m1["content_sha256"] == m2["content_sha256"]
    b1 = (Path(dataset_dir) / "ranks" / "rep1.parquet").read_bytes()
    b2 = (Path(dataset_dir) / "ranks" / "rep2.parquet").read_bytes()
    assert b1 == b2, "same seed + same embeddings must reproduce identical sidecar bytes"
    assert m1["num_rows"] == sum(TASKS.values())


def test_different_seed_valid_but_different_ranks(dataset_dir, emb_npz):
    _generate(dataset_dir, emb_npz, "s0", seed=0)
    _generate(dataset_dir, emb_npz, "s1", seed=1)
    r0 = {r["question_id"]: r["rank"] for r in _rows(dataset_dir, "s0")}
    r1 = {r["question_id"]: r["rank"] for r in _rows(dataset_dir, "s1")}
    assert set(r0) == set(r1)
    assert r0 != r1, "different seeds must change rank identity"
    for name in ("s0", "s1"):  # both remain valid permutations
        report = R.validate_rank_set(Path(dataset_dir) / "ranks" / f"{name}.json", dataset_dir)
        assert report["ok"], report["checks"]


def test_changed_embedding_matrix_generates_valid_alternative_ranks(dataset_dir, emb_npz, emb_alt_npz):
    _generate(dataset_dir, emb_npz, "base", seed=0)
    m_alt = _generate(dataset_dir, emb_alt_npz, "alt", seed=0)
    r_base = {r["question_id"]: (r["stratum"], r["rank"]) for r in _rows(dataset_dir, "base")}
    r_alt = {r["question_id"]: (r["stratum"], r["rank"]) for r in _rows(dataset_dir, "alt")}
    assert r_base != r_alt, "changed embeddings must change rank identity"
    report = R.validate_rank_set(Path(dataset_dir) / "ranks" / "alt.json", dataset_dir)
    assert report["ok"], report["checks"]
    assert m_alt["embedding"]["kind"] == "supplied_matrix"


def test_nesting_at_caps_16_128_500_full(dataset_dir, emb_npz):
    _generate(dataset_dir, emb_npz, "nest", seed=0)
    rows = _rows(dataset_dir, "nest")
    caps = [16, 128, 500, 10 ** 9]  # 10**9 == full population
    sel = {c: R.selection_for_cap(rows, c) for c in caps}
    for task, n_t in TASKS.items():
        all_ids = {f"{task}/{i}" for i in range(n_t)}
        prev = set()
        for c in caps:
            s = set(sel[c][task])
            assert len(s) == min(c, n_t), f"task {task} cap {c}: selected {len(s)} != {min(c, n_t)}"
            assert s >= prev, f"task {task}: cap {c} selection not nested"
            # selection is exactly ranks <= min(cap, N_t)
            lim = min(c, n_t)
            expect = {r["question_id"] for r in rows
                      if r["task"] == task and r["rank"] <= lim}
            assert s == expect
            prev = s
        assert prev == all_ids, f"task {task}: full cap must select the whole population"


def test_no_duplicate_missing_ids_and_permutation(dataset_dir, emb_npz):
    _generate(dataset_dir, emb_npz, "ids", seed=0)
    rows = _rows(dataset_dir, "ids")
    qids = [r["question_id"] for r in rows]
    assert len(qids) == len(set(qids)) == sum(TASKS.values())
    expected = {f"{t}/{i}" for t, n in TASKS.items() for i in range(n)}
    assert set(qids) == expected
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    for task, rs in by_task.items():
        assert sorted(r["rank"] for r in rs) == list(range(1, len(rs) + 1))
        assert len(rs) == TASKS[task]


def test_population_and_strata_counts_match_source(dataset_dir, emb_npz):
    meta = _generate(dataset_dir, emb_npz, "counts", seed=0)
    rows = _rows(dataset_dir, "counts")
    manifest = R.read_manifest(dataset_dir, "full")
    man_n = {t["task"]: t["N_t"] for t in manifest["tasks"]}
    for tmeta in meta["clustering"]["tasks"]:
        task = tmeta["task"]
        n_t = tmeta["N_t"]
        assert n_t == man_n[task], "sidecar N_t must match source manifest"
        assert tmeta["H_t"] == R.stratum_count(n_t)
        assert tmeta["H_t"] <= 8, "avoid too many strata for cap16"
        assert sum(s["N"] for s in tmeta["strata"]) == n_t
        row_counts = {}
        for r in rows:
            if r["task"] == task:
                row_counts[r["stratum"]] = row_counts.get(r["stratum"], 0) + 1
        assert {s["stratum"]: s["N"] for s in tmeta["strata"]} == row_counts
        # planted clusters: 8 strata for the big tasks, 1 for taskC
        if n_t >= 32 * 8:
            assert tmeta["H_t"] == 8
        else:
            assert tmeta["H_t"] == 1
    assert meta["dataset"]["fingerprint"] == manifest["fingerprint"]
    assert meta["dataset"]["content_sha256"] == manifest["content_sha256"]


def test_proportional_interleave_bound(dataset_dir, emb_npz):
    _generate(dataset_dir, emb_npz, "prop", seed=0)
    rows = _rows(dataset_dir, "prop")
    meta = json.loads((Path(dataset_dir) / "ranks" / "prop.json").read_text())
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], []).append(r)
    for tmeta in meta["clustering"]["tasks"]:
        task, n_t, h_t = tmeta["task"], tmeta["N_t"], tmeta["H_t"]
        sizes = {s["stratum"]: s["N"] for s in tmeta["strata"]}
        rs = by_task[task]
        for cap in (16, 128, 500, n_t):
            lim = min(cap, n_t)
            sel = [r for r in rs if r["rank"] <= lim]
            counts = {}
            for r in sel:
                counts[r["stratum"]] = counts.get(r["stratum"], 0) + 1
            for h, n_h in sizes.items():
                ideal = lim * n_h / n_t
                got = counts.get(h, 0)
                assert abs(got - ideal) <= h_t + 1, \
                    f"task {task} cap {cap} stratum {h}: {got} vs ideal {ideal:.2f}"


def test_cap16_covers_all_strata_of_large_tasks(dataset_dir, emb_npz):
    # with balanced strata (N_h ~ N_t/8) the first draw of every stratum lands
    # at rank ~ N_t/N_h = 8 < 16, so cap16 already touches every stratum.
    _generate(dataset_dir, emb_npz, "cap16", seed=0)
    rows = _rows(dataset_dir, "cap16")
    sel = R.selection_for_cap(rows, 16)
    for task in ("taskA", "taskB"):
        sel_strata = {r["stratum"] for r in rows if r["task"] == task and r["question_id"] in set(sel[task])}
        assert sel_strata == set(range(8)), f"task {task}: cap16 strata {sel_strata}"


# ---------------------------------------------------------------------------
# Independence from the rendered dataset / no answer leakage
# ---------------------------------------------------------------------------
def test_full_prompts_and_source_files_untouched(dataset_dir, emb_npz):
    data_dir = Path(dataset_dir) / "data" / "full"
    before = {p.name: _sha256(p) for p in sorted(data_dir.glob("*.parquet"))}
    prompts_before = pq.read_table(data_dir / "train-00000-of-00001.parquet",
                                   columns=["question_id", "prompt"]).to_pylist()
    _generate(dataset_dir, emb_npz, "untouched", seed=0)
    after = {p.name: _sha256(p) for p in sorted(data_dir.glob("*.parquet"))}
    assert before == after, "rank generation must not modify the rendered dataset"
    prompts_after = pq.read_table(data_dir / "train-00000-of-00001.parquet",
                                  columns=["question_id", "prompt"]).to_pylist()
    assert prompts_before == prompts_after, "full prompts must be identical"


def test_rebuildable_without_rendering_or_answer_columns(tmp_path, emb_npz):
    # minimal artifact: ONLY task/question_id/prompt columns exist (no
    # choices/gold/full), and there is no eval bundle at all -> generation and
    # validation work purely from the staged parquet + manifest.
    root = tmp_path / "ds_min"
    write_dataset(root, {"taskA": 100, "taskB": 40}, minimal=True)
    ids, mat = make_embeddings({"taskA": 100, "taskB": 40}, seed=3)
    npz = write_npz(tmp_path / "emb_min.npz", ids, mat)
    meta = R.generate_ranks(root, embeddings=f"matrix:{npz}", name="min", seed=0)
    assert meta["num_rows"] == 140
    report = R.validate_rank_set(root / "ranks" / "min.json", root)
    assert report["ok"], report["checks"]


# ---------------------------------------------------------------------------
# Embedding source validation
# ---------------------------------------------------------------------------
def test_supplied_embeddings_require_exact_id_coverage(tmp_path, dataset_dir):
    ids, mat = make_embeddings({"taskA": 10}, seed=0)
    # missing one id
    npz = write_npz(tmp_path / "miss.npz", ids[:-1], mat[:-1])
    with pytest.raises(ValueError, match="missing"):
        R.resolve_embeddings(f"matrix:{npz}", [f"taskA/{i}" for i in range(10)], ["x"] * 10)
    # extra id
    npz2 = write_npz(tmp_path / "extra.npz", ids + ["taskA/99"], np.vstack([mat, mat[:1]]))
    with pytest.raises(ValueError, match="unexpected"):
        R.resolve_embeddings(f"matrix:{npz2}", [f"taskA/{i}" for i in range(10)], ["x"] * 10)
    # ragged / non-finite
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"question_ids": ids, "embeddings": [[1.0], [1.0, 2.0]] + [[0.0] * 8] * 8}))
    with pytest.raises(ValueError):
        R.load_supplied_embeddings(bad)
    nan_mat = mat.copy()
    nan_mat.flat[0] = np.nan
    nan = write_npz(tmp_path / "nan.npz", ids, nan_mat)
    with pytest.raises(ValueError, match="non-finite"):
        R.load_supplied_embeddings(nan)
    # json format works when aligned
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"question_ids": ids, "embeddings": mat.tolist()}))
    rids, rmat = R.load_supplied_embeddings(good)
    assert rids == ids and rmat.shape == mat.shape


def test_embeddings_aligned_by_id_not_position(tmp_path):
    # shuffled row order in the supplied matrix must still align by question_id
    ids, mat = make_embeddings({"t": 12}, seed=5)
    perm = np.random.default_rng(0).permutation(len(ids))
    npz = write_npz(tmp_path / "perm.npz", [ids[i] for i in perm], mat[perm])
    qids = [f"t/{i}" for i in range(12)]
    out, _cfg = R.resolve_embeddings(f"matrix:{npz}", qids, ["x"] * 12)
    index = {q: i for i, q in enumerate(ids)}
    for row, q in enumerate(qids):
        assert np.allclose(out[row], mat[index[q]].astype(np.float32))


# ---------------------------------------------------------------------------
# Validation of user-supplied / tampered rank files
# ---------------------------------------------------------------------------
def _tampered(tmp_path, dataset_dir, name, mutate_rows=None, mutate_meta=None):
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    src_json = Path(dataset_dir) / "ranks" / f"{name}.json"
    src_pq = Path(dataset_dir) / "ranks" / f"{name}.parquet"
    dst_pq = tmp_path / f"{name}.parquet"
    dst_json = tmp_path / f"{name}.json"
    rows = pq.read_table(src_pq).to_pylist()
    if mutate_rows:
        mutate_rows(rows)
        pq.write_table(pa.Table.from_pylist(rows, schema=R.rank_arrow_schema()), dst_pq)
    else:
        dst_pq.write_bytes(src_pq.read_bytes())
    meta = json.loads(src_json.read_text())
    if mutate_meta:
        mutate_meta(meta)
    dst_json.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return R.validate_rank_set(dst_json, dataset_dir)


def test_validate_accepts_generated_sidecar(dataset_dir, emb_npz):
    _generate(dataset_dir, emb_npz, "good", seed=0)
    report = R.validate_rank_set(Path(dataset_dir) / "ranks" / "good.json", dataset_dir)
    assert report["ok"], report["checks"]
    # bare parquet (user-supplied, no metadata) still gets coverage+permutation checks
    report2 = R.validate_rank_set(Path(dataset_dir) / "ranks" / "good.parquet", dataset_dir)
    assert report2["ok"], report2["checks"]


def test_validate_rejects_non_permutation(dataset_dir, emb_npz, tmp_path):
    _generate(dataset_dir, emb_npz, "v1", seed=0)

    def dup_rank(rows):
        rows[1]["rank"] = rows[0]["rank"]  # same task (taskA) duplicate rank

    report = _tampered(tmp_path, dataset_dir, "v1", mutate_rows=dup_rank)
    assert not report["ok"]
    assert any("permutation" in k for k, v in report["checks"].items() if v != "ok")


def test_validate_rejects_missing_and_extra_ids(dataset_dir, emb_npz, tmp_path):
    _generate(dataset_dir, emb_npz, "v2", seed=0)
    report = _tampered(tmp_path / "a", dataset_dir, "v2", mutate_rows=lambda rows: rows.pop(0))
    assert not report["ok"] and "id_coverage" in report["checks"]

    def add_extra(rows):
        rows.append({"task": "taskA", "question_id": "taskA/9999", "stratum": 0, "rank": 1})

    report2 = _tampered(tmp_path / "b", dataset_dir, "v2", mutate_rows=add_extra)
    assert not report2["ok"]


def test_validate_rejects_fingerprint_and_strata_mismatch(dataset_dir, emb_npz, tmp_path):
    _generate(dataset_dir, emb_npz, "v3", seed=0)
    report = _tampered(tmp_path / "a", dataset_dir, "v3",
                       mutate_meta=lambda m: m["dataset"].update({"fingerprint": "bogus"}))
    assert not report["ok"] and report["checks"].get("fingerprint") != "ok"

    def bad_strata(m):
        m["clustering"]["tasks"][0]["strata"][0]["N"] += 1

    report2 = _tampered(tmp_path / "b", dataset_dir, "v3", mutate_meta=bad_strata)
    assert not report2["ok"]
    assert any(k.startswith("strata_counts") and v != "ok" for k, v in report2["checks"].items())

    def bad_hash(m):
        m["content_sha256"] = "sha256:" + "0" * 64

    report3 = _tampered(tmp_path / "c", dataset_dir, "v3", mutate_meta=bad_hash)
    assert not report3["ok"] and report3["checks"].get("content_sha256") != "ok"


def test_validate_rejects_tampered_dataset(tmp_path, emb_npz):
    root = tmp_path / "ds_t"
    write_dataset(root, {"taskA": 50})
    ids, mat = make_embeddings({"taskA": 50}, seed=2)
    npz = write_npz(tmp_path / "e.npz", ids, mat)
    R.generate_ranks(root, embeddings=f"matrix:{npz}", name="t", seed=0)
    # tamper with the SOURCE parquet after rank generation
    p = root / "data" / "full" / "train-00000-of-00001.parquet"
    tbl = pq.read_table(p)
    pq.write_table(tbl, p, compression="snappy")  # rewrite -> sha256 changes
    with pytest.raises(ValueError, match="tamper"):
        R.validate_rank_set(root / "ranks" / "t.json", root)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def test_cli_generate_validate_select(dataset_dir, emb_npz, tmp_path, capsys):
    rc = R.main(["generate", "--dataset", str(dataset_dir), "--embeddings", f"matrix:{emb_npz}",
                 "--name", "cli", "--seed", "0"])
    assert rc == 0
    assert "generated ranks/cli" in capsys.readouterr().out
    rc = R.main(["validate", "--dataset", str(dataset_dir), "--ranks",
                 str(Path(dataset_dir) / "ranks" / "cli.json")])
    out = capsys.readouterr().out
    assert rc == 0 and "VALIDATE: OK" in out
    rc = R.main(["select", "--ranks", str(Path(dataset_dir) / "ranks" / "cli.json"), "--cap", "16"])
    out = capsys.readouterr().out
    assert rc == 0
    summary = json.loads(out)
    assert summary["taskA"]["selected"] == 16
    assert summary["taskB"]["selected"] == 16
    assert summary["taskC"]["selected"] == 16
    # invalid sidecar -> exit code 1
    bad = tmp_path / "bad.parquet"
    rows = _rows(dataset_dir, "cli")[:5]
    for i, r in enumerate(rows):
        r["rank"] = i  # ranks 0..4, not a permutation of 1..N
    pq.write_table(pa.Table.from_pylist(rows, schema=R.rank_arrow_schema()), bad)
    rc = R.main(["validate", "--dataset", str(dataset_dir), "--ranks", str(bad)])
    assert rc == 1 and "VALIDATE: FAILED" in capsys.readouterr().out


def test_rank_text_from_raw_r3_inputs_preserves_scored_artifact(tmp_path, monkeypatch):
    from dataset import build as B
    from benchmarks.fixtures import write_r3_bundle
    bundle = B.load_bundle(write_r3_bundle(tmp_path / "bundle", 32))
    root = tmp_path / "artifact"
    try:
        manifest = B.build_config(bundle, root, "full", None)
        _, scored = R.load_population(root, columns=("task", "question_id", "prompt"))
        assert any("\n\n" in text for entries in scored.values() for _, text in entries)
        scans = []
        verify = R.verify_dataset_files
        def record_scan(*args):
            scans.append(1)
            return verify(*args)
        monkeypatch.setattr(R, "verify_dataset_files", record_scan)
        _, population = R.load_population(root)
        assert len(scans) == 1
        text = {qid: value for entries in population.values() for qid, value in entries}
        for task in bundle.tasks:
            for index, item in B.load_task_items(bundle.root, task["dataset_uri"]):
                qid = B.question_id(task["label"], index)
                expected = (item["query"] if task["task_type"] == "multiple_choice" else
                            item["context"] if task["task_type"] == "language_modeling" else
                            "\n".join(sorted(item["context_options"])))
                assert text[qid] == expected
        assert text == R.load_rank_text(root, manifest)
        captured = []
        def encode(texts, model, revision, batch_size):
            captured.extend(texts)
            return np.ones((len(texts), 2))
        monkeypatch.setattr(R, "embed_with_model", encode)
        scans.clear()
        meta = R.generate_ranks(root, embeddings="model:local@" + "a" * 40, name="clean-text")
        assert len(scans) == 1
        assert meta["embedding"]["rank_text_sha256"] == manifest["rank_text"]["sha256"]
        assert len(captured) == len(text)
        assert sorted(captured) == sorted(text.values())
        metadata_path = root / "ranks" / "clean-text.json"
        parquet_path = metadata_path.with_suffix(".parquet")
        assert R.validate_rank_set(metadata_path, root)["ok"]
        assert R.validate_rank_set(parquet_path, root)["ok"]
        meta["embedding"]["rank_text_sha256"] = "0" * 64
        metadata_path.write_text(json.dumps(meta))
        for path in (metadata_path, parquet_path):
            invalid = R.validate_rank_set(path, root)
            assert not invalid["ok"] and "rank_text_sha256" in invalid["checks"]
        meta["embedding"].update(kind="supplied_matrix", source="matrix:test", model=None, revision=None)
        metadata_path.write_text(json.dumps(meta))
        assert R.validate_rank_set(metadata_path, root)["ok"]
        before = {entry["path"]: _sha256(root / entry["path"]) for entry in manifest["files"]}
        assert before == {entry["path"]: entry["sha256"] for entry in manifest["files"]}
        sidecar = root / manifest["rank_text"]["path"]
        sidecar.write_text("{}")
        with pytest.raises(ValueError, match="digest"):
            R.load_rank_text(root, manifest)
        manifest["rank_text"]["sha256"] = _sha256(sidecar)
        with pytest.raises(ValueError, match="IDs"):
            R.load_rank_text(root, manifest)
    finally:
        bundle.close()


def test_embedding_provenance_requires_pin_and_hashes_matrix(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as missing:
        R.main(["generate", "--dataset", str(tmp_path)])
    assert missing.value.code == 2
    path = write_npz(tmp_path / "embedding.npz", ["t/0"], np.array([[1., 0.]]))
    _, config = R.resolve_embeddings(f"matrix:{path}", ["t/0"], [])
    assert config["sha256"] == _sha256(path)
    calls = []
    monkeypatch.setattr(R, "embed_with_model", lambda *args: calls.append(args) or np.array([[1., 0.]]))
    for suffix in ("", "@main"):
        with pytest.raises(ValueError, match="40-hex"):
            R.resolve_embeddings("model:encoder" + suffix, ["t/0"], ["question"])
    assert not calls
    revision = "a" * 40
    _, config = R.resolve_embeddings("model:encoder@" + revision, ["t/0"], ["question"])
    assert config["revision"] == revision


@pytest.fixture()
def rank_validation_case(tmp_path):
    manifest = write_dataset(tmp_path, {"taskA": 4})
    ids, matrix = make_embeddings({"taskA": 4})
    embeddings = write_npz(tmp_path / "emb.npz", ids, matrix)
    metadata = _generate(tmp_path, embeddings, "control")
    return manifest, metadata, tmp_path / "ranks" / "control.json"


def test_rank_validation_metadata_controls(tmp_path, rank_validation_case):
    from flash_core_eval import data as D

    manifest, metadata, path = rank_validation_case
    for optional in ("present", "null", "absent"):
        if optional == "null":
            metadata["config"] = metadata["dataset"]["config"] = None
        elif optional == "absent":
            del metadata["config"], metadata["dataset"]["config"]
        path.write_text(json.dumps(metadata))
        for reference in (path, path.with_suffix(".parquet")):
            assert R.validate_rank_set(reference, tmp_path)["ok"]
            assert D.load_rank_sidecar(reference, manifest=manifest).task_sizes == {"taskA": 4}
    bare = tmp_path / "bare.parquet"
    bare.write_bytes(path.with_suffix(".parquet").read_bytes())
    assert R.validate_rank_set(bare, tmp_path)["ok"]
    assert D.load_rank_sidecar(bare, manifest=manifest).meta is None


@pytest.mark.parametrize("change, key, reason", [
    ("top_config", "config", "config"),
    ("nested_config", "dataset_config", "config"),
    ("missing_file", "file_sha256", "missing file"),
])
def test_rank_validation_rejects_conflicting_metadata(tmp_path, rank_validation_case, change, key, reason):
    from flash_core_eval import data as D

    manifest, metadata, path = rank_validation_case
    if change == "top_config":
        metadata["config"] = "cap16"
    elif change == "nested_config":
        metadata["dataset"]["config"] = "cap16"
    else:
        metadata["files"].append({"path": "ranks/missing.parquet", "sha256": "0" * 64})
    path.write_text(json.dumps(metadata))
    for reference in (path, path.with_suffix(".parquet")):
        report = R.validate_rank_set(reference, tmp_path)
        assert not report["ok"] and reason in report["checks"][key]
        with pytest.raises(D.DataError, match=reason):
            D.load_rank_sidecar(reference, manifest=manifest)
