"""The decompile eval: prompt a model on decompile records, grade every reply, and summarize pass rates."""

import argparse
import json
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, get_args

from hexorcist import toolchain
from hexorcist.asm import clean, similarity
from hexorcist.grader import (
    CANDIDATE,
    DECOMPILE_FENCES,
    FORGED_MARKER,
    Grader,
    Verdict,
    candidate_c,
    extract,
    grade_many,
    inline_asm,
)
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
    best_of: int = 1
    temperature: float = 0.7
    top_p: float = 0.95


def decompile_records(records: list[Record], limit: int | None = None) -> list[Record]:
    return [r for r in records if r.task.kind == "decompile"][:limit]


def resolve_checkpoint(path_str: str, marker: str = "adapter_config.json") -> str:
    """Resolve a checkpoint root to its latest `checkpoint-*` subdir if `marker` is not at the root."""
    path = Path(path_str)
    if not path.is_dir() or (path / marker).exists():
        return path_str
    ckpts = sorted(
        (p for p in path.glob("checkpoint-*") if p.is_dir() and (p / marker).exists()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    if not ckpts:
        raise ValueError(f"no {marker} found in {path_str} or its checkpoint-* subdirectories")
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

        lm = PeftModel.from_pretrained(lm, resolve_checkpoint(cfg.adapter, "adapter_config.json"))
    lm.eval()
    return lm, tokenizer


def select_best_by_recompile(record: Record, replies: list[Reply]) -> Reply:
    """Pick the candidate whose recompiled x86-64 assembly is closest to the input assembly (zero hidden tests)."""
    if len(replies) == 1:
        return replies[0]
    best_reply = replies[0]
    best_score = (-1, -1.0)
    prelude = record.secret.source.prelude
    for reply in replies:
        code = extract(reply.text, DECOMPILE_FENCES)
        if not code.strip() or FORGED_MARKER.search(code):
            continue
        with tempfile.TemporaryDirectory(prefix="hx-rerank-") as tmp:
            cwd = Path(tmp)
            (cwd / f"{CANDIDATE}.c").write_text(candidate_c(prelude, code))
            built = toolchain.compile_c(cwd, CANDIDATE, record.task.opt, ("-fdiagnostics-plain-output",))
            if not built.ok:
                continue
            if inline_asm((cwd / f"{CANDIDATE}.i").read_text(errors="replace")):
                continue
            listing = clean((cwd / f"{CANDIDATE}.s").read_text(errors="replace"))
            sim = similarity(listing, record.task.asm)
            score = (1, sim)
            if score > best_score:
                best_score = score
                best_reply = reply
    return best_reply


def generate_candidate_batches(cfg: GenConfig, prompts: list[str]) -> Iterator[list[tuple[int, list[Reply]]]]:
    """Yield `(prompt_index, [Reply, ...])` batches; greedy when `best_of == 1`, sampled when `best_of > 1`."""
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
    pos = 0
    k = max(1, cfg.best_of)
    while pos < len(order):
        max_chars = len(chats[order[pos]])
        step = (
            (1 if max_chars > 5000 else 2 if max_chars > 2500 else cfg.batch_size)  # noqa: PLR2004
            if k > 1
            else cfg.batch_size
        )
        batch = order[pos : pos + step]
        pos += len(batch)
        encoded = tokenizer([chats[i] for i in batch], return_tensors="pt", padding=True).to(lm.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": cfg.max_new_tokens,
            "pad_token_id": pad,
        }
        if k > 1:
            gen_kwargs |= {
                "do_sample": True,
                "temperature": cfg.temperature,
                "top_p": cfg.top_p,
                "num_return_sequences": k,
            }
        else:
            gen_kwargs["do_sample"] = False
        with torch.inference_mode():
            out = lm.generate(**encoded, **gen_kwargs)
        prompt_len = encoded["input_ids"].shape[1]
        rows_tok = out[:, prompt_len:].tolist()
        chunk: list[tuple[int, list[Reply]]] = []
        for b_pos, i in enumerate(batch):
            slice_rows = rows_tok[b_pos * k : (b_pos + 1) * k]
            replies: list[Reply] = []
            for row in slice_rows:
                end = next((n for n, token in enumerate(row) if token in stops), None)
                kept = row if end is None else row[:end]
                replies.append(Reply(tokenizer.decode(kept, skip_special_tokens=True), len(kept), end is None))
            chunk.append((i, replies))
        done += len(batch)
        elapsed = time.perf_counter() - started
        sys.stderr.write(f"[eval] {done}/{len(order)} generated (k={k}, {elapsed:.1f}s)\n")
        sys.stderr.flush()
        yield chunk


def generate_batches(cfg: GenConfig, prompts: list[str]) -> Iterator[list[tuple[int, Reply]]]:
    """Yield `(prompt_index, Reply)` batches sorted by prompt length so CPU grading overlaps GPU decoding."""
    for chunk in generate_candidate_batches(cfg, prompts):
        yield [(i, replies[0]) for i, replies in chunk]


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


def _resolve_data_path(raw: str) -> Path:
    """Accept a local path or `hf://<dataset_repo>/<file_in_repo>` for keyless clean-image reruns."""
    if raw.startswith("hf://"):
        parts = raw.removeprefix("hf://").split("/", 2)
        if len(parts) != 3 or not all(parts):  # noqa: PLR2004 - owner/repo/path
            raise ValueError(f"expected hf://<owner>/<repo>/<path>, got {raw!r}")
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        owner, repo, filename = parts
        return Path(hf_hub_download(repo_id=f"{owner}/{repo}", filename=filename, repo_type="dataset"))
    return Path(raw)


def run(args: argparse.Namespace) -> dict[str, Any]:
    data_path = _resolve_data_path(str(args.data))
    records = decompile_records(read_jsonl(data_path), args.limit)
    prompts = [prompt(r.task) for r in records]
    rows_by_idx: dict[int, EvalRow] = {}
    cfg = GenConfig(
        model=args.model,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        seed=args.seed,
        revision=args.revision,
        adapter=args.adapter,
        best_of=args.best_of,
        temperature=args.temperature,
    )

    def _rerank_and_grade(grader: Grader, record: Record, candidates: list[Reply]) -> tuple[Reply, Verdict]:
        chosen = select_best_by_recompile(record, candidates)
        return chosen, grader.grade(record, chosen.text)

    # Overlap CPU recompile-reranking + gcc grading of finished batches with GPU generation of the next batch.
    with Grader() as grader, ThreadPoolExecutor(args.workers) as pool:
        pending: list[tuple[int, Future[tuple[Reply, Verdict]]]] = []
        for chunk in generate_candidate_batches(cfg, prompts):
            for idx, candidates in chunk:
                pending.append((idx, pool.submit(_rerank_and_grade, grader, records[idx], candidates)))
        for idx, future in pending:
            chosen, verdict = future.result()
            rows_by_idx[idx] = _to_row(records[idx], chosen, verdict)
    if len(rows_by_idx) != len(records):
        raise ValueError(f"{len(records)} records but {len(rows_by_idx)} graded rows")
    rows = [rows_by_idx[i] for i in range(len(records))]
    summary: dict[str, Any] = {
        "model": args.model,
        "revision": args.revision,
        "adapter": args.adapter,
        "data": str(args.data),
        "seed": args.seed,
        "best_of": args.best_of,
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
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="local JSONL path or hf://<owner>/<repo>/<file>; patch records are skipped",
    )
    parser.add_argument("--out", type=Path, required=True, help="directory for results.jsonl and summary.json")
    parser.add_argument("--limit", type=int, help="first N decompile records, by id")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--best-of", type=int, default=1, help="samples per prompt reranked by gcc -S similarity")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--workers", type=int, default=8, help="parallel grades")
    summary = run(parser.parse_args(argv))
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
