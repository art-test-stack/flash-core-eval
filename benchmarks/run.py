"""Compare four CORE evaluators on a single live checkpoint."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
import gc
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import sys
import tomllib

import torch

from flash_core_eval import FlashCoreEval, ModelAdapter, load_prepared
from flash_core_eval.data import CORE_TASKS, stock_artifact
from flash_core_eval.layout import MAX_LOGICAL_CONTEXT
from . import external, measure, metrics, workload

with (Path(__file__).parent / "configs/release.toml").open("rb") as stream:
    RELEASE = tomllib.load(stream)
DEFAULT_MODEL = RELEASE["model"]
DEFAULTS = {"nanochat": None, **RELEASE["batch_size"]}


def _prepare(adapter, data, engine, batch_size, context, softmax_dtype, flash_options):
    if engine != "flash":
        return external.prepare(adapter, data, engine, batch_size, context, softmax_dtype)
    evaluator = FlashCoreEval(adapter, batch_size=batch_size, max_seq_len=context)
    evaluator.prepare_eval(data, residency="device", **flash_options)
    cfg = evaluator._plan.config

    def evaluate():
        result = evaluator.evaluate(return_details=True)
        if result.skipped:
            raise ValueError("Flash skipped prepared questions")
        return dict(attention=cfg.attention_backend, routing=cfg.routing, scoring=cfg.scoring, residency=cfg.residency,
                    aggregate=result.aggregate, decisions=result.decisions, predictions=result.predictions,
                    per_task={k: vars(t) for k, t in result.per_task.items()}, warnings=result.warnings)

    return evaluate


def _configurations(evaluators, options_per_question):
    for engine in sorted(evaluators, key=lambda e: e != "nanochat"):
        if engine not in DEFAULTS:
            raise ValueError(f"unknown evaluator {engine}")
        limits = evaluators[engine]
        if engine == "nanochat":
            if limits is not None:
                raise ValueError("nanochat groups all options of one question")
            yield engine, options_per_question
            continue
        for limit in limits if isinstance(limits, (list, tuple)) else [limits]:
            if type(limit) is int and limit > 0:
                yield engine, limit
            elif engine == "harness" and re.fullmatch(r"auto(:[1-9][0-9]*)?", str(limit)):
                yield engine, limit
            elif engine == "lighteval" and limit == "auto":
                yield engine, limit
            else:
                raise ValueError(f"invalid {engine} batch size {limit}")


def _previous(path, identity):
    rows = {}
    if not path or not path.exists():
        return rows
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if any(k not in row or row[k] != v for k, v in identity.items()):
                raise ValueError("evidence belongs to another checkpoint, workload or measurement setup")
            if row["status"] == "complete":
                rows[row["engine"], row["batch_size"]] = row
    return rows


def benchmark(adapter, dataset, evaluators=None, *, checkpoint=None, repeats=3, warmups=1,
              evidence=None, fresh=False, softmax_dtype="float32", context=None, flash_options=None):
    """Run one or more batch limits per engine. JSONL evidence enables per-configuration resume."""
    if warmups < 0 or repeats < 1 or softmax_dtype not in ("float32", "native"):
        raise ValueError("invalid warmups, repeats or normalization")
    if evidence is not None and (not isinstance(checkpoint, str) or not checkpoint.strip()):
        raise ValueError("provide a checkpoint identity for resume")
    path = Path(evidence) if evidence is not None else None
    capacity = adapter.capabilities.max_context
    context = capacity if context is None else min(context, capacity)
    if adapter.device.type != "cuda":
        context = min(context, MAX_LOGICAL_CONTEXT)
    data, excluded = workload.scorable(dataset, context)
    digest = dataset.content_digest()
    flash_options = flash_options or {}
    identity = dict(checkpoint=checkpoint, config=dataset.config, context=context,
                    attention_mode=getattr(adapter.backend, "attention_mode", None),
                    native_attention=adapter.capabilities.attn_impl,
                    projection_callback=callable(getattr(adapter.backend, "project", None)),
                    workload=data.content_digest() if excluded else digest, source_workload=digest,
                    dtype=str(adapter.compute_dtype), device=str(adapter.device), softmax_dtype=softmax_dtype,
                    accelerator=torch.cuda.get_device_name(adapter.device) if adapter.device.type == "cuda" else None,
                    repeats=repeats, warmups=warmups, include_fresh=fresh, flash_options=flash_options)
    done = _previous(path, identity)
    sample = workload.warmup(data) if warmups and not fresh else data
    counts = Counter(data.question_ids)
    crops = [[data.question_ids[i], int(data.options[i])] for i in data.cropped.nonzero().flatten().tolist()]
    records = []
    options_per_question = max(counts.values())
    baseline = done.get(("nanochat", options_per_question))
    if baseline:
        metrics.check(baseline, data)
    configs = DEFAULTS if evaluators is None else evaluators
    for engine, size in _configurations(configs, options_per_question):
        key = engine, size
        if key in done:
            row = done[key]
            metrics.check(row, data)
        else:
            def prepare(panel):
                return _prepare(adapter, panel, engine, size, context, softmax_dtype, flash_options)

            gc.collect()  # Release provider reference cycles outside the timers.
            row = dict(identity, engine=engine, batch_size=size, questions=len(counts),
                       excluded_question_ids=excluded, cropped_rows=crops)
            try:
                with adapter.eval_mode(), torch.no_grad():
                    row.update(measure.run(prepare, adapter.device, data, sample=sample, warmups=warmups,
                                           repeats=repeats, fresh=fresh))
                metrics.check(row, data)
                row["status"] = "complete"
            except torch.cuda.OutOfMemoryError as exc:
                row.update(status="oom", failure=str(exc))
        if row["status"] == "complete":
            if engine == "nanochat":
                baseline = row
            elif baseline:
                row["reference_engine"] = "nanochat"
                row["drift"] = metrics.compare(baseline, row)
                for mode in ("fresh", "reused"):
                    if mode in row:
                        row[mode]["speedup_vs_nanochat"] = baseline[mode]["seconds"] / row[mode]["seconds"]
        if path and key not in done:
            with path.open("a") as out:
                print(json.dumps(row, allow_nan=False), file=out)
        records.append(row)
    return records


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model", help=f"Hugging Face model ID (default: {DEFAULT_MODEL})")
    model.add_argument("--checkpoint", type=Path, help="local model and tokenizer directory")
    parser.add_argument("--project", choices=["head"], help="declare direct output logits for another HF checkpoint")
    parser.add_argument("--attention", choices=["standard", "native"], help="declare HF attention compatibility")
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--questions", type=int, help="total stock CORE questions, balanced across tasks")
    size.add_argument("--full", dest="questions", action="store_const", const="all")
    parser.add_argument("--engine", action="append", choices=DEFAULTS)
    parser.add_argument("--cell", type=int, choices=range(len(DEFAULTS)))
    parser.add_argument("--reader", choices=("python", "rust"), default="python")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--evidence", type=Path, help="save or resume per-configuration JSONL")
    args = parser.parse_args(argv)
    if (args.questions != "all" and args.questions < 1) or args.repeats < 1 or args.warmups < 0:
        parser.error("questions and repeats must be positive, warmups nonnegative")
    if not args.checkpoint and not args.model:
        args.model = DEFAULT_MODEL
    if args.model == DEFAULT_MODEL:
        args.project = RELEASE["project"]
        args.attention = args.attention or RELEASE["attention"]
    elif args.project is None:
        parser.error("declare --project head for direct logits or use the Python API for transformed outputs")
    elif args.attention is None:
        parser.error("declare --attention standard for compatible substitution or --attention native")
    args.evaluators = {e: n for i, (e, n) in enumerate(DEFAULTS.items())
                       if (not args.engine or e in args.engine) and args.cell in (None, i)}
    if not args.evaluators:
        parser.error("no evaluator selected")
    return args


def _load(args):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    path = args.checkpoint
    if args.model:
        from huggingface_hub import snapshot_download
        revision = RELEASE["revision"] if args.model == DEFAULT_MODEL else None
        path = Path(snapshot_download(args.model, revision=revision,
                                      allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt"]))
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    device = torch.device(args.device)
    if device.type != "cuda" and (cfg.num_hidden_layers > 2 or cfg.num_attention_heads > 2
                                  or cfg.hidden_size > 32 * cfg.num_hidden_layers):
        raise ValueError("checkpoint exceeds laptop bounds")
    digest = sha256()
    for f in sorted(path.iterdir()):
        if f.suffix in (".safetensors", ".bin", ".json", ".model"):
            with f.open("rb") as stream:
                digest.update(f.name.encode() + file_digest(stream, "sha256").digest())
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16)
    return ModelAdapter(model.to(device), tokenizer, project=args.project, attention=args.attention), digest.hexdigest()


def main(argv=None):
    args = _parse_args(argv)
    with redirect_stdout(sys.stderr):  # Providers may print progress to stdout.
        adapter, checkpoint = _load(args)
        limit = RELEASE["max_seq_len"] if adapter.device.type == "cuda" else MAX_LOGICAL_CONTEXT
        context = min(adapter.capabilities.max_context, limit)
        root, config = stock_artifact(CORE_TASKS, None)
        data = load_prepared(root, config, tokenizer=adapter.tokenizer, backend=args.reader,
                             strict=True, max_context=context)
        panel = workload.select(data, args.questions, seed=RELEASE["seed"])
        records = benchmark(adapter, panel, args.evaluators, checkpoint=checkpoint, context=context,
                            repeats=args.repeats, warmups=args.warmups, fresh=True, evidence=args.evidence,
                            flash_options=RELEASE["flash"])
    source = dict(source="stock", population=len(set(data.question_ids)), reader=args.reader, model=args.model)
    for record in records:
        print(json.dumps(record | source, allow_nan=False))
    if any(row["status"] != "complete" for row in records):
        raise SystemExit(1)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, ImportError, OSError, KeyError) as error:
        print(json.dumps(dict(failure=type(error).__name__, reason=str(error))))
        raise SystemExit(1) from error
