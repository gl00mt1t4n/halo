"""The decompile eval: prompt a model on decompile records, grade every reply, and summarize pass rates."""

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, get_args

from hexorcist.grader import Grader, Verdict, grade_many
from hexorcist.tasks import SYSTEM_PROMPT, Opt, Record, prompt, read_jsonl

MAX_NEW_TOKENS = 1536
BATCH_SIZE = 16


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    tokens: int
    truncated: bool  # the token budget ran out before the model stopped


class EvalRow(TypedDict):
    id: str
    opt: Opt
    outcome: str
    checks_passed: int
    checks: int
    tokens: int
    truncated: bool
    empty: bool
    exact: bool | None
    feedback: str
    reply: str


class Rate(TypedDict):
    passed: int
    total: int
    pass_rate: float


class EvalSummary(TypedDict):
    passed: int
    total: int
    pass_rate: float
    by_opt: dict[str, Rate]
    outcomes: dict[str, int]
    empty: int
    truncated: int
    exact: int
    mean_tokens: float


class EvalDiff(TypedDict):
    total: int
    base_passed: int
    cand_passed: int
    delta_passed: int
    delta_pass_rate: float
    wins: int
    losses: int
    both_pass: int
    both_fail: int
    by_opt_delta: dict[str, float]
    delta_truncated: int
    delta_mean_tokens: float


@dataclass(frozen=True, slots=True)
class GenConfig:
    model: str
    max_new_tokens: int = MAX_NEW_TOKENS
    batch_size: int = BATCH_SIZE
    seed: int = 0
    revision: str | None = None
    adapter: str | None = None


def decompile_records(records: list[Record], limit: int | None = None) -> list[Record]:
    return [r for r in records if r.task.kind == "decompile"][:limit]


def _resolve_adapter_dir(adapter: str) -> str:
    """Resolve a local adapter root to its latest `checkpoint-*` subdir if `adapter_config.json` is not at the root."""
    path = Path(adapter)
    if not path.is_dir() or (path / "adapter_config.json").exists():
        return adapter
    ckpts = sorted(
        (p for p in path.glob("checkpoint-*") if p.is_dir() and (p / "adapter_config.json").exists()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    if not ckpts:
        raise ValueError(f"no adapter_config.json found in {adapter} or its checkpoint-* subdirectories")
    return str(ckpts[-1])


def _load_model_and_tokenizer(cfg: GenConfig) -> tuple[Any, Any]:
    import torch  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    model_cfg = AutoConfig.from_pretrained(cfg.model, revision=cfg.revision)
    is_vlm = hasattr(model_cfg, "vision_config") or getattr(model_cfg, "model_type", "") in {
        "mistral3",
        "gemma4",
        "muse_glimmer",
    }
    model_cls = AutoModelForImageTextToText if is_vlm else AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision, padding_side="left")
    load_kwargs: dict[str, Any] = {"revision": cfg.revision, "dtype": torch.bfloat16, "device_map": "auto"}
    try:
        lm = model_cls.from_pretrained(cfg.model, attn_implementation="flash_attention_2", **load_kwargs)
    except (ImportError, ValueError):
        lm = model_cls.from_pretrained(cfg.model, attn_implementation="sdpa", **load_kwargs)
    if cfg.adapter is not None:
        from peft import PeftModel  # noqa: PLC0415

        lm = PeftModel.from_pretrained(lm, _resolve_adapter_dir(cfg.adapter))
    lm.eval()
    return lm, tokenizer


def generate_batches(cfg: GenConfig, prompts: list[str]) -> Iterator[list[tuple[int, Reply]]]:
    """Yield `(prompt_index, Reply)` batches sorted by prompt length so CPU grading overlaps GPU decoding."""
    import torch  # noqa: PLC0415

    torch.manual_seed(cfg.seed)
    lm, tokenizer = _load_model_and_tokenizer(cfg)
    eos = lm.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(stops)
    chats = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    order = sorted(range(len(chats)), key=lambda i: len(chats[i]))
    started = time.perf_counter()
    done = 0
    for start in range(0, len(order), cfg.batch_size):
        batch = order[start : start + cfg.batch_size]
        encoded = tokenizer([chats[i] for i in batch], return_tensors="pt", padding=True).to(lm.device)
        with torch.inference_mode():
            out = lm.generate(**encoded, max_new_tokens=cfg.max_new_tokens, do_sample=False, pad_token_id=pad)
        prompt_len = encoded["input_ids"].shape[1]
        chunk: list[tuple[int, Reply]] = []
        for i, row in zip(batch, out[:, prompt_len:].tolist(), strict=True):
            end = next((n for n, token in enumerate(row) if token in stops), None)
            kept = row if end is None else row[:end]
            chunk.append((i, Reply(tokenizer.decode(kept, skip_special_tokens=True), len(kept), end is None)))
        done += len(batch)
        elapsed = time.perf_counter() - started
        sys.stderr.write(f"[eval] {done}/{len(order)} generated ({elapsed:.1f}s)\n")
        sys.stderr.flush()
        yield chunk


def generate(cfg: GenConfig, prompts: list[str]) -> list[Reply]:
    """Return greedy replies through the model's own chat template, in prompt order."""
    replies: dict[int, Reply] = {}
    for chunk in generate_batches(cfg, prompts):
        replies.update(chunk)
    return [replies[i] for i in range(len(prompts))]


def _to_row(record: Record, reply: Reply, verdict: Verdict) -> EvalRow:
    return {
        "id": record.task.id,
        "opt": record.task.opt,
        "outcome": verdict.outcome.value,
        "checks_passed": verdict.passed,
        "checks": verdict.total,
        "tokens": reply.tokens,
        "truncated": reply.truncated,
        "empty": not reply.text.strip(),
        "exact": verdict.exact,
        "feedback": verdict.feedback,
        "reply": reply.text,
    }


def evaluate(grader: Grader, records: list[Record], replies: list[Reply], workers: int) -> list[EvalRow]:
    """One result row per record; a record without its own reply is an error, never a borrowed score."""
    if len(records) != len(replies):
        raise ValueError(f"{len(records)} records but {len(replies)} replies")
    verdicts = grade_many(grader, ((r, reply.text) for r, reply in zip(records, replies, strict=True)), workers)
    return [_to_row(record, reply, verdict) for record, reply, verdict in zip(records, replies, verdicts, strict=True)]


def _rate(rows: list[EvalRow]) -> Rate:
    passed = sum(row["outcome"] == "passed" for row in rows)
    return {"passed": passed, "total": len(rows), "pass_rate": round(passed / len(rows), 4) if rows else 0.0}


def summarize(rows: list[EvalRow]) -> EvalSummary:
    by_opt = {opt: _rate([row for row in rows if row["opt"] == opt]) for opt in get_args(Opt)}
    base = _rate(rows)
    return {
        "passed": base["passed"],
        "total": base["total"],
        "pass_rate": base["pass_rate"],
        "by_opt": {opt: rate for opt, rate in by_opt.items() if rate["total"]},
        "outcomes": dict(sorted(Counter(row["outcome"] for row in rows).items())),
        "empty": sum(row["empty"] for row in rows),
        "truncated": sum(row["truncated"] for row in rows),
        "exact": sum(row["exact"] is True for row in rows),
        "mean_tokens": round(sum(row["tokens"] for row in rows) / len(rows), 1) if rows else 0.0,
    }


def diff_runs(base_rows: list[EvalRow], cand_rows: list[EvalRow]) -> EvalDiff:
    """Paired win/loss/tie comparison between a baseline and candidate eval on identical task IDs."""
    base_by_id = {row["id"]: row for row in base_rows}
    cand_by_id = {row["id"]: row for row in cand_rows}
    if set(base_by_id) != set(cand_by_id):
        raise ValueError(f"eval runs disagree on task ids: {len(base_by_id)} vs {len(cand_by_id)}")
    wins = losses = both_pass = both_fail = 0
    for task_id, base in base_by_id.items():
        cand = cand_by_id[task_id]
        b_ok, c_ok = base["outcome"] == "passed", cand["outcome"] == "passed"
        if b_ok and c_ok:
            both_pass += 1
        elif c_ok and not b_ok:
            wins += 1
        elif b_ok and not c_ok:
            losses += 1
        else:
            both_fail += 1
    b_sum, c_sum = summarize(base_rows), summarize(cand_rows)
    by_opt_delta = {
        opt: round(c_sum["by_opt"][opt]["pass_rate"] - b_sum["by_opt"][opt]["pass_rate"], 4)
        for opt in b_sum["by_opt"]
        if opt in c_sum["by_opt"]
    }
    return {
        "total": len(base_rows),
        "base_passed": b_sum["passed"],
        "cand_passed": c_sum["passed"],
        "delta_passed": c_sum["passed"] - b_sum["passed"],
        "delta_pass_rate": round(c_sum["pass_rate"] - b_sum["pass_rate"], 4),
        "wins": wins,
        "losses": losses,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "by_opt_delta": by_opt_delta,
        "delta_truncated": c_sum["truncated"] - b_sum["truncated"],
        "delta_mean_tokens": round(c_sum["mean_tokens"] - b_sum["mean_tokens"], 1),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    records = decompile_records(read_jsonl(args.data), args.limit)
    prompts = [prompt(r.task) for r in records]
    rows_by_idx: dict[int, EvalRow] = {}
    cfg = GenConfig(
        model=args.model,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        seed=args.seed,
        revision=args.revision,
        adapter=args.adapter,
    )
    # Overlap CPU gcc grading of finished batches with GPU generation of the next batch.
    with Grader() as grader, ThreadPoolExecutor(args.workers) as pool:
        pending: list[tuple[int, Reply, Future[Verdict]]] = []
        for chunk in generate_batches(cfg, prompts):
            for idx, reply in chunk:
                pending.append((idx, reply, pool.submit(grader.grade, records[idx], reply.text)))
        for idx, reply, future in pending:
            rows_by_idx[idx] = _to_row(records[idx], reply, future.result())
    if len(rows_by_idx) != len(records):
        raise ValueError(f"{len(records)} records but {len(rows_by_idx)} graded rows")
    rows = [rows_by_idx[i] for i in range(len(records))]
    summary: dict[str, Any] = {
        "model": args.model,
        "revision": args.revision,
        "adapter": args.adapter,
        "data": str(args.data),
        "seed": args.seed,
        "max_new_tokens": args.max_new_tokens,
        **summarize(rows),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hexorcist.eval")
    parser.add_argument("--model", required=True, help="Hub id or local path of the model or checkpoint")
    parser.add_argument("--revision", help="Optional Hub revision SHA")
    parser.add_argument("--adapter", help="Optional PEFT LoRA adapter path to evaluate without merging")
    parser.add_argument("--data", type=Path, required=True, help="a dev or release JSONL; patch records are skipped")
    parser.add_argument("--out", type=Path, required=True, help="directory for results.jsonl and summary.json")
    parser.add_argument("--limit", type=int, help="first N decompile records, by id")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--workers", type=int, default=8, help="parallel grades")
    summary = run(parser.parse_args(argv))
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
