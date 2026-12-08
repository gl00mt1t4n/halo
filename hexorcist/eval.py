"""The decompile eval: prompt a model on decompile records, grade every reply, and summarize the pass rates."""

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, get_args

from hexorcist.grader import Grader, grade_many
from hexorcist.tasks import Opt, Record, prompt, read_jsonl

MAX_NEW_TOKENS = 2048
BATCH_SIZE = 16


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    tokens: int
    truncated: bool  # the token budget ran out before the model stopped


def decompile_records(records: list[Record], limit: int | None = None) -> list[Record]:
    return [r for r in records if r.task.kind == "decompile"][:limit]


def generate(model: str, prompts: list[str], *, max_new_tokens: int, batch_size: int, seed: int) -> list[Reply]:
    """Greedy replies through the model's own chat template, in prompt order."""
    # Only generation needs the model stack; grading, the tests and the image check run without it.
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
    lm = AutoModelForCausalLM.from_pretrained(model, dtype="auto", device_map="auto")
    eos = lm.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(stops)
    chats = [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    # Similar lengths share a batch, so little of each batch is padding.
    order = sorted(range(len(chats)), key=lambda i: len(chats[i]))
    replies: dict[int, Reply] = {}
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        encoded = tokenizer([chats[i] for i in batch], return_tensors="pt", padding=True).to(lm.device)
        with torch.inference_mode():
            out = lm.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad)
        for i, row in zip(batch, out[:, encoded["input_ids"].shape[1] :].tolist(), strict=True):
            end = next((n for n, token in enumerate(row) if token in stops), None)
            kept = row if end is None else row[:end]
            replies[i] = Reply(tokenizer.decode(kept, skip_special_tokens=True), len(kept), end is None)
    return [replies[i] for i in range(len(prompts))]


def evaluate(grader: Grader, records: list[Record], replies: list[Reply], workers: int) -> list[dict[str, Any]]:
    """One result row per record; a record without its own reply is an error, never a borrowed score."""
    if len(records) != len(replies):
        raise ValueError(f"{len(records)} records but {len(replies)} replies")
    verdicts = grade_many(grader, ((r, reply.text) for r, reply in zip(records, replies, strict=True)), workers)
    return [
        {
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
        for record, reply, verdict in zip(records, replies, verdicts, strict=True)
    ]


def _rate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed = sum(row["outcome"] == "passed" for row in rows)
    return {"passed": passed, "total": len(rows), "pass_rate": round(passed / len(rows), 4) if rows else 0.0}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_opt = {opt: _rate([row for row in rows if row["opt"] == opt]) for opt in get_args(Opt)}
    return {
        **_rate(rows),
        "by_opt": {opt: rate for opt, rate in by_opt.items() if rate["total"]},
        "outcomes": dict(sorted(Counter(row["outcome"] for row in rows).items())),
        "empty": sum(row["empty"] for row in rows),
        "truncated": sum(row["truncated"] for row in rows),
        "exact": sum(row["exact"] is True for row in rows),
        "mean_tokens": round(sum(row["tokens"] for row in rows) / len(rows), 1) if rows else 0.0,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    records = decompile_records(read_jsonl(args.data), args.limit)
    prompts = [prompt(r.task) for r in records]
    replies = generate(
        args.model, prompts, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, seed=args.seed
    )
    with Grader() as grader:
        rows = evaluate(grader, records, replies, args.workers)
    summary = {
        "model": args.model,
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
