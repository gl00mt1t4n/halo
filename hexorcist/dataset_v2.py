"""Assemble the v2 SFT dataset: MBPP + Systems-C + verified GRPO passes + decompile-bench (CC0-1.0)."""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from hexorcist.factory import asm_signature
from hexorcist.tasks import SYSTEM_PROMPT, read_jsonl, strip_c_comments

MIN_ASM_CHARS = 120
MAX_ASM_CHARS = 5000
MIN_CODE_CHARS = 60
MAX_CODE_CHARS = 2500


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _held_out_signatures(paths: list[Path]) -> set[tuple[str, ...]]:
    sigs: set[tuple[str, ...]] = set()
    for p in paths:
        for r in read_jsonl(p):
            if r.task.kind == "decompile":
                sigs.add(asm_signature(r.task.asm))
    return sigs


def harvest_grpo_passes(grpo_path: Path) -> list[dict[str, Any]]:
    """Extract one verified passing (reward == 1.0) completion per prompt from Offline GRPO rollouts."""
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(_load_jsonl(grpo_path)):
        for comp, rew in zip(item["completions"], item["rewards"], strict=True):
            if rew >= 1.0:
                rows.append(
                    {
                        "id": f"grpo_pass/{idx:04d}",
                        "source": "grpo-v1-rft",
                        "messages": [*item["prompt"], *comp],
                    }
                )
                break
    return rows


def extract_decompile_bench_c(
    parquet_path: Path,
    *,
    limit: int,
    seed: int,
    held_sigs: set[tuple[str, ...]],
) -> list[dict[str, Any]]:
    """Filter pure C functions from LLM4Binary/decompile-bench (CC0-1.0) and decontaminate by assembly."""
    table = pq.read_table(parquet_path, columns=["name", "code", "asm", "file"])
    seen: set[tuple[str, ...]] = set(held_sigs)
    candidates: list[dict[str, Any]] = []
    for name, code, asm, file_path in zip(
        table["name"].to_pylist(),
        table["code"].to_pylist(),
        table["asm"].to_pylist(),
        table["file"].to_pylist(),
        strict=True,
    ):
        if not (file_path and str(file_path).endswith(".c")):
            continue
        if not (name and code and asm) or "::" in str(name) or "::" in str(code):
            continue
        asm_s = str(asm).strip()
        code_s = strip_c_comments(str(code)).strip()
        if not (MIN_ASM_CHARS <= len(asm_s) <= MAX_ASM_CHARS and MIN_CODE_CHARS <= len(code_s) <= MAX_CODE_CHARS):
            continue
        sig = asm_signature(asm_s)
        if not sig or sig in seen:
            continue
        seen.add(sig)
        user_msg = (
            f"Compiled x86-64 assembly for C function `{name}`:\n\n```asm\n{asm_s}\n```\n\n"
            "Decompile it into compilable C in one ```c block. Output only the code block."
        )
        candidates.append(
            {
                "id": f"decompile_bench/{len(candidates):05d}",
                "source": "decompile-bench",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": f"```c\n{code_s}\n```\n"},
                ],
            }
        )
    rng = random.Random(seed)
    rng.shuffle(candidates)
    return candidates[:limit]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hexorcist.dataset_v2")
    parser.add_argument("--mbpp-sft", type=Path, required=True)
    parser.add_argument("--sysc-sft", type=Path, required=True)
    parser.add_argument("--grpo-jsonl", type=Path, required=True)
    parser.add_argument("--decompile-bench", type=Path, required=True)
    parser.add_argument("--exclude-asm", nargs="+", type=Path, required=True)
    parser.add_argument("--bench-limit", type=int, default=4000)
    parser.add_argument("--sysc-repeat", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    held_sigs = _held_out_signatures(args.exclude_asm)
    mbpp = _load_jsonl(args.mbpp_sft)
    sysc = _load_jsonl(args.sysc_sft) * args.sysc_repeat
    grpo_passes = harvest_grpo_passes(args.grpo_jsonl)
    bench = extract_decompile_bench_c(
        args.decompile_bench, limit=args.bench_limit, seed=args.seed, held_sigs=held_sigs
    )

    combined = [*mbpp, *sysc, *grpo_passes, *bench]
    rng = random.Random(args.seed)
    rng.shuffle(combined)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps({"messages": r["messages"]}, sort_keys=True) + "\n" for r in combined))
    summary = {
        "mbpp": len(mbpp),
        "sysc": len(sysc),
        "grpo_passes": len(grpo_passes),
        "decompile_bench": len(bench),
        "total": len(combined),
        "out": str(args.out),
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
