"""Offline GRPO rollout sampler and shaped verifiable gcc reward for decompilation."""

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

from hexorcist.eval import GenConfig, Reply, _load_model_and_tokenizer, decompile_records
from hexorcist.grader import Grader, Outcome, Verdict
from hexorcist.tasks import SYSTEM_PROMPT, Record, prompt, read_jsonl

DEFAULT_K = 8
DEFAULT_TEMP = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_BATCH_SIZE = 8


RewardMode = Literal["shaped", "sharp"]


@dataclass(frozen=True, slots=True)
class SampleConfig:
    model: str
    k: int = DEFAULT_K
    temperature: float = DEFAULT_TEMP
    top_p: float = DEFAULT_TOP_P
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    batch_size: int = DEFAULT_BATCH_SIZE
    seed: int = 0
    revision: str | None = None
    adapter: str | None = None
    reward_mode: RewardMode = "shaped"


class OfflineGrpoRow(TypedDict):
    prompt: list[dict[str, str]]
    completions: list[list[dict[str, str]]]
    rewards: list[float]


def shaped_reward(verdict: Verdict, *, mode: RewardMode = "shaped") -> float:
    """Map a grader verdict to a bounded verifiable reward in [0.0, 1.0].

    `shaped`: PASSED=1.0, compiling partial-pass FAILED=0.1..0.5, broken=0.0.
    `sharp`:  PASSED=1.0, compiling FAILED=0.05, broken=0.0 (maximizes pass-vs-fail advantage).
    """
    if verdict.outcome is Outcome.PASSED:
        return 1.0
    if verdict.outcome is Outcome.FAILED:
        if mode == "sharp":
            return 0.05
        frac = verdict.passed / max(verdict.total, 1)
        return round(0.1 + 0.4 * frac, 4)
    return 0.0


def is_informative(rewards: list[float]) -> bool:
    """Return True when a group has non-zero reward variance for GRPO advantage estimation."""
    return len(rewards) >= 2 and max(rewards) > min(rewards)  # noqa: PLR2004


def build_group_row(
    record: Record, replies: list[Reply], verdicts: list[Verdict], *, reward_mode: RewardMode = "shaped"
) -> OfflineGrpoRow:
    """Build one Halo Offline GRPO JSONL row from a prompt's sampled completions and verdicts."""
    if len(replies) != len(verdicts):
        raise ValueError(f"{record.task.id}: {len(replies)} replies vs {len(verdicts)} verdicts")
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt(record.task)},
        ],
        "completions": [[{"role": "assistant", "content": reply.text}] for reply in replies],
        "rewards": [shaped_reward(v, mode=reward_mode) for v in verdicts],
    }


def _collect_results(
    records: list[Record],
    grouped_replies: dict[int, list[Reply]],
    grouped_futures: dict[int, list[Future[Verdict]]],
    cfg: SampleConfig,
) -> tuple[list[OfflineGrpoRow], dict[str, Any]]:
    grpo_rows: list[OfflineGrpoRow] = []
    outcomes: Counter[str] = Counter()
    pass_at_k = 0
    all_rewards: list[float] = []
    for idx, record in enumerate(records):
        replies = grouped_replies[idx]
        verdicts = [f.result() for f in grouped_futures[idx]]
        for v in verdicts:
            outcomes[v.outcome.value] += 1
        if any(v.outcome is Outcome.PASSED for v in verdicts):
            pass_at_k += 1
        row = build_group_row(record, replies, verdicts, reward_mode=cfg.reward_mode)
        all_rewards.extend(row["rewards"])
        if is_informative(row["rewards"]):
            grpo_rows.append(row)
    total_samples = len(all_rewards)
    stats: dict[str, Any] = {
        "prompts": len(records),
        "k": cfg.k,
        "total_samples": total_samples,
        "informative_groups": len(grpo_rows),
        "informative_rate": round(len(grpo_rows) / len(records), 4) if records else 0.0,
        "pass_at_k": round(pass_at_k / len(records), 4) if records else 0.0,
        "pass_at_1": round(outcomes["passed"] / total_samples, 4) if total_samples else 0.0,
        "mean_reward": round(sum(all_rewards) / total_samples, 4) if total_samples else 0.0,
        "outcomes": dict(sorted(outcomes.items())),
    }
    return grpo_rows, stats


def sample_and_grade(
    cfg: SampleConfig, records: list[Record], workers: int
) -> tuple[list[OfflineGrpoRow], dict[str, Any]]:
    """Sample `cfg.k` completions per record, grade in parallel, and return informative GRPO rows + stats."""
    import torch  # noqa: PLC0415

    torch.manual_seed(cfg.seed)
    lm, tokenizer = _load_model_and_tokenizer(
        GenConfig(
            model=cfg.model,
            max_new_tokens=cfg.max_new_tokens,
            batch_size=cfg.batch_size,
            seed=cfg.seed,
            revision=cfg.revision,
            adapter=cfg.adapter,
        )
    )
    eos = lm.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else min(stops)

    prompts = [prompt(r.task) for r in records]
    chats = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in prompts
    ]
    order = sorted(range(len(chats)), key=lambda i: len(chats[i]))

    grouped_replies: dict[int, list[Reply]] = {}
    grouped_futures: dict[int, list[Future[Verdict]]] = {}
    started = time.perf_counter()
    done = 0
    pos = 0
    with Grader() as grader, ThreadPoolExecutor(workers) as pool:
        while pos < len(order):
            # Shrink batch size on long prompts so batch * k * seq_len never spikes VRAM on the tail.
            max_chars = len(chats[order[pos]])
            step = 1 if max_chars > 5000 else 2 if max_chars > 2500 else cfg.batch_size  # noqa: PLR2004
            batch = order[pos : pos + step]
            pos += len(batch)
            encoded = tokenizer([chats[i] for i in batch], return_tensors="pt", padding=True).to(lm.device)
            with torch.inference_mode():
                out = lm.generate(
                    **encoded,
                    max_new_tokens=cfg.max_new_tokens,
                    do_sample=True,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    num_return_sequences=cfg.k,
                    pad_token_id=pad,
                )
            prompt_len = encoded["input_ids"].shape[1]
            rows_tok = out[:, prompt_len:].tolist()
            for b_pos, idx in enumerate(batch):
                slice_rows = rows_tok[b_pos * cfg.k : (b_pos + 1) * cfg.k]
                replies: list[Reply] = []
                futs: list[Future[Verdict]] = []
                for row in slice_rows:
                    end = next((n for n, tok in enumerate(row) if tok in stops), None)
                    kept = row if end is None else row[:end]
                    reply = Reply(tokenizer.decode(kept, skip_special_tokens=True), len(kept), end is None)
                    replies.append(reply)
                    futs.append(pool.submit(grader.grade, records[idx], reply.text))
                grouped_replies[idx] = replies
                grouped_futures[idx] = futs
            done += len(batch)
            sys.stderr.write(f"[rl] {done}/{len(order)} prompts sampled ({time.perf_counter() - started:.1f}s)\n")
            sys.stderr.flush()
        return _collect_results(records, grouped_replies, grouped_futures, cfg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hexorcist.rl")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--adapter")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMP)
    parser.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reward-mode", choices=("shaped", "sharp"), default="shaped")
    args = parser.parse_args(argv)

    records = decompile_records(read_jsonl(args.data), args.limit)
    cfg = SampleConfig(
        model=args.model,
        k=args.k,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        seed=args.seed,
        revision=args.revision,
        adapter=args.adapter,
        reward_mode=args.reward_mode,
    )
    rows, stats = sample_and_grade(cfg, records, args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    (args.out.with_suffix(".stats.json")).write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
