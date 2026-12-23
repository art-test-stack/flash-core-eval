"""Small deterministic behavioral tests for dataset/build.py (task D1).

The tiny synthetic bundle below is rendered by the builder and compared
field-by-field against EXPECTED, which was produced by the *pinned original
CORE evaluator itself* (nanochat @ 92d63d4e8bb4df75c3b71618f31ddde2378b2bcd,
nanochat/core_eval.py render_prompts_* + scripts/base_eval.py shuffle/cap/
few-shot driver), not by this repo's code. CPU only, no network.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import build as B  # noqa: E402

# ---------------------------------------------------------------------------
# Tiny synthetic eval bundle (4 tasks: mc/schema/lm/lm2, uneven sizes, custom
# delimiters, fractional baseline, trailing-whitespace LM context).
# ---------------------------------------------------------------------------
CORE_YAML = """icl_tasks:
-
  label: mc_task
  dataset_uri: cat/mc.jsonl
  num_fewshot: [2]
  icl_task_type: multiple_choice
  continuation_delimiter: "\\nAnswer: "
-
  label: schema_task
  dataset_uri: cat/schema.jsonl
  num_fewshot: [0]
  icl_task_type: schema
-
  label: lm_task
  dataset_uri: cat/lm.jsonl
  num_fewshot: [1]
  icl_task_type: language_modeling
-
  label: lm2_task
  dataset_uri: cat/lm2.jsonl
  num_fewshot: [0]
  icl_task_type: language_modeling
  continuation_delimiter: "\\nAnswer: "
"""

META_CSV = """Eval Task,Task Category,Task Type,#shots,#datapoints,Random baseline,Centered Metric?,Description
mc_task,cat,multiple choice,2,5,25,,"mc fixture"
schema_task,cat,schema,0,3,50,,"schema fixture"
lm_task,cat,language modeling,1,4,0,,"lm fixture"
lm2_task,cat,language modeling,0,2,9.1,,"lm2 fixture"
"""

ITEMS = {
    "mc": [
        {"query": "Q one?", "choices": ["alpha", "beta"], "gold": 0},
        {"query": "Q two?", "choices": ["gamma", "delta", "epsilon"], "gold": 2},
        {"query": "Q three?", "choices": ["zeta"], "gold": 0},
        {"query": "Q four?", "choices": ["eta", "theta"], "gold": 1},
        {"query": "Q five?", "choices": ["iota", "kappa"], "gold": 0},
    ],
    "schema": [
        {"context_options": ["The cat sat on the", "The cat sat under the"], "continuation": "mat.", "gold": 0},
        {"context_options": ["Birds fly", "Worms crawl"], "continuation": "south.", "gold": 1},
        {"context_options": ["A B", "C D"], "continuation": "E", "gold": 0},
    ],
    "lm": [
        {"context": "The capital of France is", "continuation": "Paris"},
        {"context": "Once upon a time  ", "continuation": "there was a dragon."},
        {"context": "2+2=", "continuation": "4"},
        {"context": "Line one\nLine two", "continuation": "Line three"},
    ],
    "lm2": [
        {"context": "Who wrote Hamlet?", "continuation": "Shakespeare"},
        {"context": "Largest planet?", "continuation": "Jupiter"},
    ],
}

# Expected rows produced by the pinned nanochat evaluator for configs "full"
# (cap=None) and "cap3" (cap=3), all fields, stock shuffle/cap/few-shot order.
EXPECTED = json.loads(r"""
{
 "full": {
  "rows": [
   {
    "task": "mc_task",
    "question_id": "mc_task/1",
    "source_index": 1,
    "type": "mc",
    "prompt": "Q five?\nAnswer: iota\n\nQ one?\nAnswer: alpha\n\nQ two?\nAnswer: ",
    "choices": [
     "Q five?\nAnswer: iota\n\nQ one?\nAnswer: alpha\n\nQ two?\nAnswer: gamma",
     "Q five?\nAnswer: iota\n\nQ one?\nAnswer: alpha\n\nQ two?\nAnswer: delta",
     "Q five?\nAnswer: iota\n\nQ one?\nAnswer: alpha\n\nQ two?\nAnswer: epsilon"
    ],
    "gold": 2,
    "full": "",
    "demo_ids": [
     "mc_task/4",
     "mc_task/0"
    ],
    "delimiter": "\nAnswer: "
   },
   {
    "task": "mc_task",
    "question_id": "mc_task/0",
    "source_index": 0,
    "type": "mc",
    "prompt": "Q five?\nAnswer: iota\n\nQ three?\nAnswer: zeta\n\nQ one?\nAnswer: ",
    "choices": [
     "Q five?\nAnswer: iota\n\nQ three?\nAnswer: zeta\n\nQ one?\nAnswer: alpha",
     "Q five?\nAnswer: iota\n\nQ three?\nAnswer: zeta\n\nQ one?\nAnswer: beta"
    ],
    "gold": 0,
    "full": "",
    "demo_ids": [
     "mc_task/4",
     "mc_task/2"
    ],
    "delimiter": "\nAnswer: "
   },
   {
    "task": "mc_task",
    "question_id": "mc_task/3",
    "source_index": 3,
    "type": "mc",
    "prompt": "Q five?\nAnswer: iota\n\nQ three?\nAnswer: zeta\n\nQ four?\nAnswer: ",
    "choices": [
     "Q five?\nAnswer: iota\n\nQ three?\nAnswer: zeta\n\nQ four?\nAnswer: eta",
     "Q five?\nAnswer: iota\n\nQ three?\nAnswer: zeta\n\nQ four?\nAnswer: theta"
    ],
    "gold": 1,
    "full": "",
    "demo_ids": [
     "mc_task/4",
     "mc_task/2"
    ],
    "delimiter": "\nAnswer: "
   },
   {
    "task": "mc_task",
    "question_id": "mc_task/2",
    "source_index": 2,
    "type": "mc",
    "prompt": "Q one?\nAnswer: alpha\n\nQ five?\nAnswer: iota\n\nQ three?\nAnswer: ",
    "choices": [
     "Q one?\nAnswer: alpha\n\nQ five?\nAnswer: iota\n\nQ three?\nAnswer: zeta"
    ],
    "gold": 0,
    "full": "",
    "demo_ids": [
     "mc_task/0",
     "mc_task/4"
    ],
    "delimiter": "\nAnswer: "
   },
   {
    "task": "mc_task",
    "question_id": "mc_task/4",
    "source_index": 4,
    "type": "mc",
    "prompt": "Q two?\nAnswer: epsilon\n\nQ one?\nAnswer: alpha\n\nQ five?\nAnswer: ",
    "choices": [
     "Q two?\nAnswer: epsilon\n\nQ one?\nAnswer: alpha\n\nQ five?\nAnswer: iota",
     "Q two?\nAnswer: epsilon\n\nQ one?\nAnswer: alpha\n\nQ five?\nAnswer: kappa"
    ],
    "gold": 0,
    "full": "",
    "demo_ids": [
     "mc_task/1",
     "mc_task/0"
    ],
    "delimiter": "\nAnswer: "
   },
   {
    "task": "schema_task",
    "question_id": "schema_task/0",
    "source_index": 0,
    "type": "schema",
    "prompt": " mat.",
    "choices": [
     "The cat sat on the mat.",
     "The cat sat under the mat."
    ],
    "gold": 0,
    "full": "",
    "demo_ids": [],
    "delimiter": " "
   },
   {
    "task": "schema_task",
    "question_id": "schema_task/1",
    "source_index": 1,
    "type": "schema",
    "prompt": " south.",
    "choices": [
     "Birds fly south.",
     "Worms crawl south."
    ],
    "gold": 1,
    "full": "",
    "demo_ids": [],
    "delimiter": " "
   },
   {
    "task": "schema_task",
    "question_id": "schema_task/2",
    "source_index": 2,
    "type": "schema",
    "prompt": " E",
    "choices": [
     "A B E",
     "C D E"
    ],
    "gold": 0,
    "full": "",
    "demo_ids": [],
    "delimiter": " "
   },
   {
    "task": "lm_task",
    "question_id": "lm_task/1",
    "source_index": 1,
    "type": "lm",
    "prompt": "Line one\nLine two Line three\n\nOnce upon a time",
    "choices": [],
    "gold": -1,
    "full": "Line one\nLine two Line three\n\nOnce upon a time there was a dragon.",
    "demo_ids": [
     "lm_task/3"
    ],
    "delimiter": " "
   },
   {
    "task": "lm_task",
    "question_id": "lm_task/0",
    "source_index": 0,
    "type": "lm",
    "prompt": "2+2= 4\n\nThe capital of France is",
    "choices": [],
    "gold": -1,
    "full": "2+2= 4\n\nThe capital of France is Paris",
    "demo_ids": [
     "lm_task/2"
    ],
    "delimiter": " "
   },
   {
    "task": "lm_task",
    "question_id": "lm_task/3",
    "source_index": 3,
    "type": "lm",
    "prompt": "2+2= 4\n\nLine one\nLine two",
    "choices": [],
    "gold": -1,
    "full": "2+2= 4\n\nLine one\nLine two Line three",
    "demo_ids": [
     "lm_task/2"
    ],
    "delimiter": " "
   },
   {
    "task": "lm_task",
    "question_id": "lm_task/2",
    "source_index": 2,
    "type": "lm",
    "prompt": "Once upon a time there was a dragon.\n\n2+2=",
    "choices": [],
    "gold": -1,
    "full": "Once upon a time there was a dragon.\n\n2+2= 4",
    "demo_ids": [
     "lm_task/1"
    ],
    "delimiter": " "
   },
   {
    "task": "lm2_task",
    "question_id": "lm2_task/0",
    "source_index": 0,
    "type": "lm",
    "prompt": "Who wrote Hamlet?\nAnswer:",
    "choices": [],
    "gold": -1,
    "full": "Who wrote Hamlet?\nAnswer: Shakespeare",
    "demo_ids": [],
    "delimiter": "\nAnswer: "
   },
   {
    "task": "lm2_task",
    "question_id": "lm2_task/1",
    "source_index": 1,
    "type": "lm",
    "prompt": "Largest planet?\nAnswer:",
    "choices": [],
    "gold": -1,
    "full": "Largest planet?\nAnswer: Jupiter",
    "demo_ids": [],
    "delimiter": "\nAnswer: "
   }
  ],
  "tasks": [
   {
    "task": "mc_task",
    "type": "mc",
    "N_t": 5,
    "n_selected": 5,
    "random_baseline": 0.25,
    "dataset_uri": "cat/mc.jsonl"
   },
   {
    "task": "schema_task",
    "type": "schema",
    "N_t": 3,
    "n_selected": 3,
    "random_baseline": 0.5,
    "dataset_uri": "cat/schema.jsonl"
   },
   {
    "task": "lm_task",
    "type": "lm",
    "N_t": 4,
    "n_selected": 4,
    "random_baseline": 0.0,
    "dataset_uri": "cat/lm.jsonl"
   },
   {
    "task": "lm2_task",
    "type": "lm",
    "N_t": 2,
    "n_selected": 2,
    "random_baseline": 0.091,
    "dataset_uri": "cat/lm2.jsonl"
   }
  ]
 },
 "cap3": {
  "rows": [
   {
    "task": "mc_task",
    "question_id": "mc_task/1",
    "source_index": 1,
    "type": "mc",
    "prompt": "Q four?\nAnswer: theta\n\nQ one?\nAnswer: alpha\n\nQ two?\nAnswer: ",
    "choices": [
     "Q four?\nAnswer: theta\n\nQ one?\nAnswer: alpha\n\nQ two?\nAnswer: gamma",
     "Q four?\nAnswer: theta\n\nQ one?\nAnswer: alpha\n\nQ two?\nAnswer: delta",
     "Q four?\nAnswer: theta\n\nQ one?\nAnswer: alpha\n\nQ two?\nAnswer: epsilon"
    ],
    "gold": 2,
    "full": "",
    "demo_ids": [
     "mc_task/3",
     "mc_task/0"
    ],
    "delimiter": "\nAnswer: "
   },
   {
    "task": "mc_task",
    "question_id": "mc_task/0",
    "source_index": 0,
    "type": "mc",
    "prompt": "Q four?\nAnswer: theta\n\nQ two?\nAnswer: epsilon\n\nQ one?\nAnswer: ",
    "choices": [
     "Q four?\nAnswer: theta\n\nQ two?\nAnswer: epsilon\n\nQ one?\nAnswer: alpha",
     "Q four?\nAnswer: theta\n\nQ two?\nAnswer: epsilon\n\nQ one?\nAnswer: beta"
    ],
    "gold": 0,
    "full": "",
    "demo_ids": [
     "mc_task/3",
     "mc_task/1"
    ],
    "delimiter": "\nAnswer: "
   },
   {
    "task": "mc_task",
    "question_id": "mc_task/3",
    "source_index": 3,
    "type": "mc",
    "prompt": "Q one?\nAnswer: alpha\n\nQ two?\nAnswer: epsilon\n\nQ four?\nAnswer: ",
    "choices": [
     "Q one?\nAnswer: alpha\n\nQ two?\nAnswer: epsilon\n\nQ four?\nAnswer: eta",
     "Q one?\nAnswer: alpha\n\nQ two?\nAnswer: epsilon\n\nQ four?\nAnswer: theta"
    ],
    "gold": 1,
    "full": "",
    "demo_ids": [
     "mc_task/0",
     "mc_task/1"
    ],
    "delimiter": "\nAnswer: "
   },
   "schema_task/0",
   "schema_task/1",
   "schema_task/2",
   "lm_task/1",
   {
    "task": "lm_task",
    "question_id": "lm_task/0",
    "source_index": 0,
    "type": "lm",
    "prompt": "Line one\nLine two Line three\n\nThe capital of France is",
    "choices": [],
    "gold": -1,
    "full": "Line one\nLine two Line three\n\nThe capital of France is Paris",
    "demo_ids": [
     "lm_task/3"
    ],
    "delimiter": " "
   },
   {
    "task": "lm_task",
    "question_id": "lm_task/3",
    "source_index": 3,
    "type": "lm",
    "prompt": "The capital of France is Paris\n\nLine one\nLine two",
    "choices": [],
    "gold": -1,
    "full": "The capital of France is Paris\n\nLine one\nLine two Line three",
    "demo_ids": [
     "lm_task/0"
    ],
    "delimiter": " "
   },
   "lm2_task/0",
   "lm2_task/1"
  ],
  "tasks": [
   {
    "task": "mc_task",
    "type": "mc",
    "N_t": 5,
    "n_selected": 3,
    "random_baseline": 0.25,
    "dataset_uri": "cat/mc.jsonl"
   },
   {
    "task": "schema_task",
    "type": "schema",
    "N_t": 3,
    "n_selected": 3,
    "random_baseline": 0.5,
    "dataset_uri": "cat/schema.jsonl"
   },
   {
    "task": "lm_task",
    "type": "lm",
    "N_t": 4,
    "n_selected": 3,
    "random_baseline": 0.0,
    "dataset_uri": "cat/lm.jsonl"
   },
   {
    "task": "lm2_task",
    "type": "lm",
    "N_t": 2,
    "n_selected": 2,
    "random_baseline": 0.091,
    "dataset_uri": "cat/lm2.jsonl"
   }
  ]
 }
}
""")
# Question-ID references reuse field-for-field identical frozen full rows; the
# remaining cap3 literals retain cap-dependent prompts and demonstrations.
_FULL_EXPECTED_ROWS = {row["question_id"]: row for row in EXPECTED["full"]["rows"]}
EXPECTED["cap3"]["rows"] = [
    _FULL_EXPECTED_ROWS[row] if isinstance(row, str) else row
    for row in EXPECTED["cap3"]["rows"]
]


def write_tiny_bundle(root):
    root = Path(root)
    (root / "eval_data" / "cat").mkdir(parents=True, exist_ok=True)
    (root / "core.yaml").write_text(CORE_YAML, encoding="utf-8")
    (root / "eval_meta_data.csv").write_text(META_CSV, encoding="utf-8")
    for name, rows in ITEMS.items():
        with open(root / "eval_data" / "cat" / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return root


@pytest.fixture()
def tiny_bundle(tmp_path):
    return write_tiny_bundle(tmp_path / "eval_bundle")


@pytest.fixture()
def built(tmp_path, tiny_bundle):
    """Build configs full and cap3 from the tiny bundle into tmp_path/out."""
    out = tmp_path / "out"
    bundle = B.load_bundle(tiny_bundle)
    try:
        manifests = B.build_all(bundle, out, ["full", "cap3"])
    finally:
        bundle.close()
    return out, manifests["full"], manifests["cap3"]


def read_rows(out, config):
    import pyarrow.parquet as pq
    data_dir = Path(out) / "data" / config
    paths = sorted(data_dir.glob("train-*.parquet"))
    rows = []
    for p in paths:
        rows.extend(pq.read_table(p).to_pylist())
    return rows


# ---------------------------------------------------------------------------
# Render functions vs pinned stock strings
# ---------------------------------------------------------------------------
def test_render_prompts_mc_exact():
    item = {"query": "Q?", "choices": ["a", "b"], "gold": 0}
    demo = {"query": "D?", "choices": ["x", "y"], "gold": 1}
    got = B.render_prompts_mc(item, "\nAnswer: ", [demo])
    assert got == ["D?\nAnswer: y\n\nQ?\nAnswer: a", "D?\nAnswer: y\n\nQ?\nAnswer: b"]
    stem = B.render_stem_mc(item, "\nAnswer: ", [demo])
    assert stem == "D?\nAnswer: y\n\nQ?\nAnswer: "
    assert [stem + c for c in item["choices"]] == got


def test_render_prompts_schema_exact():
    item = {"context_options": ["C1", "C2"], "continuation": "end", "gold": 1}
    demo = {"context_options": ["D1", "D2"], "continuation": "dend", "gold": 0}
    got = B.render_prompts_schema(item, " ", [demo])
    assert got == ["D1 dend\n\nC1 end", "D1 dend\n\nC2 end"]
    assert B.render_stem_schema(item, " ", [demo]) == "D1 dend\n\n end"


def test_render_prompts_lm_exact_trim_and_strip():
    item = {"context": "ctx  ", "continuation": "cont"}
    demo = {"context": "demo ctx ", "continuation": "demo cont"}
    p_without, p_with = B.render_prompts_lm(item, " ", [demo])
    # both demo and item contexts go through the template's `| trim`;
    # prompt_without is additionally stripped overall
    assert p_without == "demo ctx demo cont\n\nctx"
    assert p_with == "demo ctx demo cont\n\nctx cont"
    # with a delimiter whose trailing space survives only in `full`
    p_without2, p_with2 = B.render_prompts_lm({"context": "Q?", "continuation": "A"}, "\nAnswer: ")
    assert p_without2 == "Q?\nAnswer:"
    assert p_with2 == "Q?\nAnswer: A"


# ---------------------------------------------------------------------------
# Exact rows vs pinned stock preparation (incl. tiny cap)
# ---------------------------------------------------------------------------
def test_build_full_and_cap3_rows_match_pinned_stock(built):
    out, m_full, m_cap3 = built
    assert m_full["num_rows"] == 14 and m_cap3["num_rows"] == 11
    for cfg in ("full", "cap3"):
        rows = read_rows(out, cfg)
        expected = EXPECTED[cfg]["rows"]
        assert len(rows) == len(expected)
        for act, exp in zip(rows, expected):
            for col in B.COLUMNS:
                assert act[col] == exp[col], f"{cfg} {exp['question_id']} field {col}: {act[col]!r} != {exp[col]!r}"


def test_cap_applied_before_fewshot_and_demo_exclusion(built):
    out, _, _ = built
    rows = [r for r in read_rows(out, "cap3") if r["task"] == "mc_task"]
    assert len(rows) == 3  # cap=3 of N_t=5
    for r in rows:
        # current question never among its own demos
        assert r["question_id"] not in r["demo_ids"]
    expected = [r for r in EXPECTED["cap3"]["rows"] if r["task"] == "mc_task"]
    assert [r["question_id"] for r in rows] == [r["question_id"] for r in expected]
    assert [r["demo_ids"] for r in rows] == [r["demo_ids"] for r in expected]


def test_question_ids_stable_and_pre_shuffle(built):
    out, _, _ = built
    for cfg in ("full", "cap3"):
        for r in read_rows(out, cfg):
            assert r["question_id"] == f"{r['task']}/{r['source_index']}"
    # full config keeps the complete population, ids are a permutation of 0..N_t-1
    by_task = {}
    for r in read_rows(out, "full"):
        by_task.setdefault(r["task"], set()).add(r["source_index"])
    assert by_task["mc_task"] == set(range(5))
    assert by_task["schema_task"] == set(range(3))
    assert by_task["lm_task"] == set(range(4))
    assert by_task["lm2_task"] == set(range(2))


def test_lm_and_choice_string_semantics(built):
    out, _, _ = built
    for r in read_rows(out, "full"):
        if r["type"] == "lm":
            assert r["choices"] == [] and r["gold"] == -1
            assert r["full"].startswith(r["prompt"])  # prompt_without is a prefix of prompt_with
            assert r["prompt"] == r["prompt"].strip()  # stock strips prompt_without only
        elif r["type"] == "mc":
            assert r["full"] == "" and len(r["choices"]) >= 1
            for c in r["choices"]:
                assert c.startswith(r["prompt"])  # option == stem + raw choice
        else:
            assert r["type"] == "schema" and r["full"] == ""
            assert len(r["choices"]) == 2


# ---------------------------------------------------------------------------
# Manifest, hashes, fingerprint
# ---------------------------------------------------------------------------
def test_manifest_schema_hashes_and_fingerprint(built):
    out, m_full, m_cap3 = built
    for cfg, m in (("full", m_full), ("cap3", m_cap3)):
        assert m["schema_version"] == B.SCHEMA_VERSION
        assert m["config"] == cfg
        assert m["source"]["repo"] == B.NANOCHAT_REPO
        assert m["source"]["revision"] == B.NANOCHAT_REVISION
        assert m["source"]["bundle_sha256_pinned"] == B.PINNED_BUNDLE_SHA256
        assert m["source"]["content_hash"].startswith("sha256:")
        tasks = {t["task"]: t for t in m["tasks"]}
        assert tasks["mc_task"]["N_t"] == 5 and tasks["mc_task"]["random_baseline"] == 0.25
        assert tasks["schema_task"]["N_t"] == 3 and tasks["schema_task"]["random_baseline"] == 0.5
        assert tasks["lm_task"]["N_t"] == 4 and tasks["lm_task"]["random_baseline"] == 0.0
        assert tasks["lm2_task"]["N_t"] == 2 and abs(tasks["lm2_task"]["random_baseline"] - 0.091) < 1e-12
        assert tasks["mc_task"]["n_selected"] == (5 if cfg == "full" else 3)
        for entry in m["files"]:
            assert B.sha256_file(Path(out) / entry["path"]) == entry["sha256"]
        fp = B.datasets_fingerprint([Path(out) / e["path"] for e in m["files"]])
        assert fp == m["fingerprint"]
        assert m["fingerprint"] != m["source"]["revision"]  # content fingerprint, not a Hub commit SHA


# ---------------------------------------------------------------------------
# Deterministic rebuild + tamper detection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("config,cap", [("cap3", 3), ("full", None)])
def test_deterministic_rebuild_byte_identical(tmp_path, tiny_bundle, config, cap):
    outs = []
    for i in range(2):
        out = tmp_path / f"out{i}"
        bundle = B.load_bundle(tiny_bundle)
        try:
            m = B.build_config(bundle, out, config, cap)
        finally:
            bundle.close()
        outs.append((out, m))
    (out0, m0), (out1, m1) = outs
    for e0 in m0["files"]:
        assert (out0 / e0["path"]).read_bytes() == (out1 / e0["path"]).read_bytes()
    assert (out0 / "manifests" / f"{config}.json").read_bytes() == (out1 / "manifests" / f"{config}.json").read_bytes()
    assert m0["fingerprint"] == m1["fingerprint"]
    if config == "full":
        assert (out0 / "rank_text/full.json").read_bytes() == (out1 / "rank_text/full.json").read_bytes()


def test_tamper_detection_on_parquet_and_manifest(tmp_path, tiny_bundle):
    out = tmp_path / "out"
    bundle = B.load_bundle(tiny_bundle)
    try:
        B.build_config(bundle, out, "cap3", 3)
    finally:
        bundle.close()
    # 1) clean verify passes
    rep = B.verify_output(out, configs=["cap3"])
    assert rep["ok"] and rep["configs"]["cap3"]["checks"]["content_sha256"] == "ok"
    # 2) flip one byte inside a parquet file -> sha256 + content hash + fingerprint all fail
    pq_path = sorted((Path(out) / "data" / "cap3").glob("train-*.parquet"))[0]
    raw = bytearray(pq_path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    pq_path.write_bytes(bytes(raw))
    rep = B.verify_output(out, configs=["cap3"])
    assert not rep["ok"]
    checks = rep["configs"]["cap3"]["checks"]
    assert checks["files"] == "MISMATCH"
    # corrupted parquet is either unreadable or hash-mismatched; both are detected
    assert checks["content_sha256"] == "MISMATCH" or checks["content_sha256"].startswith("unreadable")
    assert checks["fingerprint"].startswith(("MISMATCH", "unreadable"))
    # 3) restore pristine bytes (rebuilt deterministically elsewhere) -> verify passes again
    fresh = tmp_path / "out_fresh"
    b2 = B.load_bundle(tiny_bundle)
    try:
        B.build_config(b2, fresh, "cap3", 3)
    finally:
        b2.close()
    pristine = sorted((fresh / "data" / "cap3").glob("train-*.parquet"))[0]
    pq_path.write_bytes(pristine.read_bytes())
    rep = B.verify_output(out, configs=["cap3"])
    assert rep["ok"]
    # 4) tamper the manifest sha256 entry -> file check fails
    mpath = Path(out) / "manifests" / "cap3.json"
    m = json.loads(mpath.read_text())
    m["files"][0]["sha256"] = "0" * 64
    mpath.write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
    rep = B.verify_output(out, configs=["cap3"])
    assert not rep["ok"] and rep["configs"]["cap3"]["checks"]["files"] == "MISMATCH"


def test_verify_with_bundle_reports_stock_parity(built, tiny_bundle):
    out, _, _ = built
    bundle = B.load_bundle(tiny_bundle)
    try:
        rep = B.verify_output(out, bundle=bundle, configs=["full", "cap3"])
    finally:
        bundle.close()
    assert rep["ok"]
    assert rep["configs"]["full"]["parity_rows_compared"] == 14
    assert rep["configs"]["cap3"]["parity_rows_compared"] == 11
    assert rep["configs"]["full"]["mismatches"] == []
    assert rep["configs"]["cap3"]["mismatches"] == []


# ---------------------------------------------------------------------------
# HF datasets consumability
# ---------------------------------------------------------------------------
def test_load_dataset_roundtrip(built, tmp_path):
    datasets = pytest.importorskip("datasets")
    out, m_full, m_cap3 = built
    cache = tmp_path / "hf_cache"  # hermetic cache, independent of ~/.cache/huggingface
    for cfg, m in (("full", m_full), ("cap3", m_cap3)):
        ds = datasets.load_dataset(str(out), cfg, cache_dir=str(cache))["train"]
        assert ds.column_names == B.COLUMNS
        assert ds.num_rows == m["num_rows"]
        rows = ds.to_list() if hasattr(ds, "to_list") else ds.to_pylist()
        for act, exp in zip(rows, EXPECTED[cfg]["rows"]):
            for col in B.COLUMNS:
                assert act[col] == exp[col]


# ---------------------------------------------------------------------------
# D3 integration (TODO section 6 D3): the REAL D1 builder staging the stock
# configs cap16/cap500/full from a tiny synthetic bundle (no download), and the
# staged local artifact exposing exactly the manifest semantics that
# src/flash_core_eval/data.py consumes (resolve_artifact / load_manifest /
# iter_rendered_rows) — the local counterpart of a revision-pinned Hub
# snapshot_download(repo_type="dataset", revision=<40-hex>).
# ---------------------------------------------------------------------------

D3_CORE_YAML = """icl_tasks:
-
  label: mc_task
  dataset_uri: cat/mc.jsonl
  num_fewshot: [2]
  icl_task_type: multiple_choice
  continuation_delimiter: "\\nAnswer: "
-
  label: schema_task
  dataset_uri: cat/schema.jsonl
  num_fewshot: [0]
  icl_task_type: schema
-
  label: lm_task
  dataset_uri: cat/lm.jsonl
  num_fewshot: [1]
  icl_task_type: language_modeling
"""

D3_META_CSV = (
    "Eval Task,Task Category,Task Type,#shots,#datapoints,Random baseline,Centered Metric?,Description\n"
    'mc_task,cat,multiple choice,2,20,25,,"mc d3 fixture"\n'
    'schema_task,cat,schema,0,3,50,,"schema d3 fixture"\n'
    'lm_task,cat,language modeling,1,4,0,,"lm d3 fixture"\n'
)


def write_d3_bundle(root):
    """Tiny synthetic eval bundle for D3: 20 mc (cap16 actually caps) + 3 schema + 4 lm."""
    root = Path(root)
    (root / "eval_data" / "cat").mkdir(parents=True, exist_ok=True)
    (root / "core.yaml").write_text(D3_CORE_YAML, encoding="utf-8")
    (root / "eval_meta_data.csv").write_text(D3_META_CSV, encoding="utf-8")
    mc = []
    for i in range(20):
        choices = [f"alpha{i}", f"beta{i}"] + ([f"gamma{i}"] if i % 3 == 0 else [])
        mc.append({"query": f"Question {i}?", "choices": choices, "gold": i % len(choices)})
    schema = [
        {"context_options": ["The cat sat on the", "The cat sat under the"],
         "continuation": "mat.", "gold": 0},
        {"context_options": ["Birds fly", "Worms crawl"], "continuation": "south.", "gold": 1},
        {"context_options": ["A B", "C D"], "continuation": "E", "gold": 0},
    ]
    lm = [
        {"context": "The capital of France is", "continuation": "Paris"},
        {"context": "Once upon a time  ", "continuation": "there was a dragon."},
        {"context": "2+2=", "continuation": "4"},
        {"context": "Line one\nLine two", "continuation": "Line three"},
    ]
    for name, rows in (("mc", mc), ("schema", schema), ("lm", lm)):
        with open(root / "eval_data" / "cat" / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return root


def _flash_core_eval_data():
    try:
        from flash_core_eval import data as D
        return D
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from flash_core_eval import data as D
        return D


def test_d3_stock_configs_cap_mapping_population_and_manifest_semantics(tmp_path):
    D = _flash_core_eval_data()
    bundle_dir = write_d3_bundle(tmp_path / "d3_bundle")
    out = tmp_path / "d3_artifact"
    bundle = B.load_bundle(bundle_dir)
    try:
        manifests = B.build_all(bundle, out, ["cap16", "cap500", "full"])
    finally:
        bundle.close()

    # user-facing cap mapping: cap16 -> 16, cap500 -> 500, full -> null (stock -1)
    assert manifests["cap16"]["cap"] == 16
    assert manifests["cap500"]["cap"] == 500
    assert manifests["full"]["cap"] is None

    # full population preserved per task in every manifest (N_t is never capped)
    for cfg in ("cap16", "cap500", "full"):
        tasks = {t["task"]: t for t in manifests[cfg]["tasks"]}
        assert tasks["mc_task"]["N_t"] == 20 and tasks["mc_task"]["random_baseline"] == 0.25
        assert tasks["schema_task"]["N_t"] == 3 and tasks["schema_task"]["random_baseline"] == 0.5
        assert tasks["lm_task"]["N_t"] == 4 and tasks["lm_task"]["random_baseline"] == 0.0
    t16 = {t["task"]: t for t in manifests["cap16"]["tasks"]}
    assert t16["mc_task"]["n_selected"] == 16  # cap16 actually caps the 20-item task
    assert t16["schema_task"]["n_selected"] == 3 and t16["lm_task"]["n_selected"] == 4
    assert manifests["cap16"]["num_rows"] == 23          # 16 mc + 3 schema + 4 lm
    assert manifests["cap500"]["num_rows"] == manifests["full"]["num_rows"] == 27  # 20+3+4

    # full config keeps the complete population; question ids are the full permutation
    rows_full = read_rows(out, "full")
    assert {r["question_id"] for r in rows_full if r["task"] == "mc_task"} == {f"mc_task/{i}" for i in range(20)}
    sel16 = {r["question_id"] for r in read_rows(out, "cap16") if r["task"] == "mc_task"}
    assert len(sel16) == 16 and sel16 <= {f"mc_task/{i}" for i in range(20)}

    # the staged LOCAL artifact provides the same manifest semantics that
    # flash_core_eval.data consumes (source repo/revision/content hash, per-config
    # cap, task table, per-file sha256, content hash + fingerprint)
    for cfg in ("cap16", "cap500", "full"):
        man = D.load_manifest(out, cfg)
        assert man["config"] == cfg and man["content_sha256"].startswith("sha256:")
        assert isinstance(man["fingerprint"], str) and man["fingerprint"]
        src = man["source"]
        assert src["repo"] == B.NANOCHAT_REPO and src["revision"] == B.NANOCHAT_REVISION
        assert src["content_hash"].startswith("sha256:")
        assert src["bundle_sha256_pinned"] == B.PINNED_BUNDLE_SHA256
        for e in man["files"]:
            assert e["path"].endswith(".parquet") and B.sha256_file(out / e["path"]) == e["sha256"]
        assert {t["task"]: t["type"] for t in man["tasks"]}  # task_types for load_prepared
        ref = D.resolve_artifact(out, cfg)
        assert ref.repo_type == "local" and ref.config == cfg
        assert ref.revision == B.NANOCHAT_REVISION  # manifest source revision
        assert len(ref.parquet_paths) == len(man["files"]) and all(p.is_file() for p in ref.parquet_paths)
        rows = list(D.iter_rendered_rows(ref))  # streams through the D2 reader, shard sha256 verified
        assert len(rows) == man["num_rows"]
        assert rows[0].question_id == f"{rows[0].task}/{rows[0].source_index}"

    # deterministic rebuild: byte-identical parquet + manifests for all 3 stock configs
    out2 = tmp_path / "d3_artifact2"
    bundle = B.load_bundle(bundle_dir)
    try:
        B.build_all(bundle, out2, ["cap16", "cap500", "full"])
    finally:
        bundle.close()
    for cfg in ("cap16", "cap500", "full"):
        for e in manifests[cfg]["files"]:
            assert (out / e["path"]).read_bytes() == (out2 / e["path"]).read_bytes()
        assert (out / "manifests" / f"{cfg}.json").read_bytes() == (out2 / "manifests" / f"{cfg}.json").read_bytes()

    # staged artifact verifies clean: hashes + fingerprint + stock parity vs the bundle
    bundle = B.load_bundle(bundle_dir)
    try:
        rep = B.verify_output(out, bundle=bundle, configs=["cap16", "cap500", "full"])
    finally:
        bundle.close()
    assert rep["ok"]
    for cfg in ("cap16", "cap500", "full"):
        assert rep["configs"][cfg]["mismatches"] == []


def test_verify_rejects_scoring_metadata_tamper(built, tiny_bundle):
    out, _, _ = built
    path = out / "manifests" / "cap3.json"
    manifest = json.loads(path.read_text())
    manifest["tasks"][0]["random_baseline"] = 0.66
    path.write_text(json.dumps(manifest))
    bundle = B.load_bundle(tiny_bundle)
    try:
        report = B.verify_output(out, bundle=bundle, configs=["cap3"])
    finally:
        bundle.close()
    assert not report["ok"]
    assert report["configs"]["cap3"]["checks"]["tasks"] == "MISMATCH"


@pytest.mark.parametrize("change", ["extra", "duplicate", "missing"])
def test_verify_requires_exact_shard_paths(built, change):
    out, _, _ = built
    path = out / "manifests" / "cap3.json"
    manifest = json.loads(path.read_text())
    if change == "extra":
        shard = out / manifest["files"][0]["path"]
        shard.with_name("train-extra.parquet").write_bytes(shard.read_bytes())
    elif change == "duplicate":
        manifest["files"].append(manifest["files"][0])
    else:
        manifest["files"] = manifest["files"][1:]
    path.write_text(json.dumps(manifest))
    report = B.verify_output(out, configs=["cap3"])
    assert not report["ok"]
    assert report["configs"]["cap3"]["checks"]["shard_paths"] == "MISMATCH"


def test_rebuild_removes_obsolete_generated_shards(built, tiny_bundle):
    out, _, _ = built
    unrelated = out / "data" / "cap3" / "notes.txt"
    unrelated.write_text("keep")
    other = {p: p.read_bytes() for p in (out / "data" / "full").glob("*")}
    bundle = B.load_bundle(tiny_bundle)
    try:
        B.build_config(bundle, out, "cap3", 3, shard_rows=2)
        manifest = B.build_config(bundle, out, "cap3", 3, shard_rows=100)
    finally:
        bundle.close()
    assert {str(p.relative_to(out)) for p in (out / "data" / "cap3").glob("train-*.parquet")} == {e["path"] for e in manifest["files"]}
    assert unrelated.read_text() == "keep"
    assert all(p.read_bytes() == contents for p, contents in other.items())
