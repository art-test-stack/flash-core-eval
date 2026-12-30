"""Tiny deterministic model for local parity tests."""
import json
from pathlib import Path

import torch


def make_tiny_model(seed: int, vocab: int, d_model: int, layers: int,
                    heads: int, kv_heads: int, head_dim: int, max_pos: int):
    """Tiny HF-style causal LM built in-code (bench extra), laptop limits."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=vocab, hidden_size=d_model, intermediate_size=2 * d_model,
        num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=kv_heads,
        head_dim=head_dim, max_position_embeddings=max_pos,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attention_bias=False, tie_word_embeddings=False,
    )
    return LlamaForCausalLM(cfg).eval()


R3_TOPICS = ("capital", "animal", "color", "math", "fruit", "music")


def write_r3_bundle(root: Path, rows_per_task: int) -> Path:
    """Write a tiny synthetic stock-format bundle for R3 (no download).

    Bigger than the B1 bundle and topical, so the embedding strata are
    meaningful: question texts cycle through a small topic vocabulary.  All
    characters map inside the tiny char tokenizer's vocab (ord < 124).
    """
    root = Path(root)
    (root / "eval_data" / "r3cat").mkdir(parents=True, exist_ok=True)
    n = int(rows_per_task)
    core_yaml = (
        "icl_tasks:\n"
        "-\n"
        "  label: r3_mc\n"
        "  dataset_uri: r3cat/mc.jsonl\n"
        "  num_fewshot: [2]\n"
        "  icl_task_type: multiple_choice\n"
        "  continuation_delimiter: \"\\\\nAnswer: \"\n"
        "-\n"
        "  label: r3_schema\n"
        "  dataset_uri: r3cat/schema.jsonl\n"
        "  num_fewshot: [0]\n"
        "  icl_task_type: schema\n"
        "-\n"
        "  label: r3_lm\n"
        "  dataset_uri: r3cat/lm.jsonl\n"
        "  num_fewshot: [1]\n"
        "  icl_task_type: language_modeling\n"
    )
    (root / "core.yaml").write_text(core_yaml, encoding="utf-8")
    meta_csv = (
        "Eval Task,Task Category,Task Type,#shots,#datapoints,Random baseline,Centered Metric?,Description\n"
        f'r3_mc,r3cat,multiple choice,2,{n},25,,"r3 tiny mc fixture"\n'
        f'r3_schema,r3cat,schema,0,{n},50,,"r3 tiny schema fixture"\n'
        f'r3_lm,r3cat,language modeling,1,{n},0,,"r3 tiny lm fixture"\n'
    )
    (root / "eval_meta_data.csv").write_text(meta_csv, encoding="utf-8")
    mc, schema, lm = [], [], []
    for i in range(n):
        topic = R3_TOPICS[i % len(R3_TOPICS)]
        choices = [f"{topic} opt{j} q{i}" for j in range(4)]
        mc.append({"query": f"{topic} question q{i}?", "choices": choices, "gold": i % 4})
        schema.append({"context_options": [f"{topic} ctxA q{i}", f"{topic} ctxB q{i}"],
                       "continuation": f"{topic} end q{i}", "gold": i % 2})
        lm.append({"context": f"{topic} line q{i}", "continuation": f"next q{i}"})
    for name, rows in (("mc", mc), ("schema", schema), ("lm", lm)):
        with open(root / "eval_data" / "r3cat" / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return root
