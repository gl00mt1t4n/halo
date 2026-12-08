"""Compile real-world C functions from jordiae/exebench with pinned gcc -O0..-O3 -S for format-matched SFT v3."""

import argparse
import json
import random
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, get_args

from hexorcist import toolchain
from hexorcist.asm import clean
from hexorcist.factory import asm_signature
from hexorcist.tasks import SYSTEM_PROMPT, Opt, Task, prompt, read_jsonl, strip_c_comments

OPTS: tuple[Opt, ...] = get_args(Opt)
MIN_CODE_CHARS = 100
MAX_CODE_CHARS = 2200
MAX_ASM_CHARS = 5000
STD_HEADERS = (
    "#include <stdbool.h>\n"
    "#include <stddef.h>\n"
    "#include <stdint.h>\n"
    "#include <stdio.h>\n"
    "#include <stdlib.h>\n"
    "#include <string.h>\n"
    "#include <math.h>\n"
)
_LINE_DIRECTIVE = re.compile(r"^#\s*\d+.*$", re.MULTILINE)


def _clean_deps(raw_deps: str) -> str:
    """Keep typedefs, structs, macros, and #includes from ExeBench deps while dropping cpp line markers."""
    no_markers = _LINE_DIRECTIVE.sub("", raw_deps)
    lines = [line.rstrip() for line in no_markers.splitlines() if line.strip()]
    # Skip gigantic system header dumps; keep compact local typedefs/macros only.
    if len(lines) > 40:  # noqa: PLR2004
        return ""
    return "".join(line + "\n" for line in lines)


def _compile_one(item: tuple[str, str, str]) -> list[tuple[Opt, str, str]]:
    """Compile one ExeBench C function renamed to `func0` across O0..O3 using pinned gcc flags."""
    fname, deps, raw_code = item
    code = strip_c_comments(raw_code).strip()
    if not (MIN_CODE_CHARS <= len(code) <= MAX_CODE_CHARS) or "func0" in code:
        return []
    renamed = re.sub(rf"\b{re.escape(fname)}\b", "func0", code)
    if "func0" not in renamed:
        return []
    header = _clean_deps(deps)
    source_text = f"{STD_HEADERS}{header}\n{renamed}\n"
    target_text = f"{header}{renamed}\n" if header else f"{renamed}\n"
    out: list[tuple[Opt, str, str]] = []
    with tempfile.TemporaryDirectory(prefix="hx-exe-") as tmp:
        cwd = Path(tmp)
        (cwd / "answer.c").write_text(source_text)
        for opt in OPTS:
            built = toolchain.tool(
                ["gcc", "-S", f"-{opt}", *toolchain.FLAGS, "answer.c", "-o", f"answer_{opt}.s"],
                cwd,
                timeout=5.0,
            )
            if not built.ok:
                return []
            listing = clean((cwd / f"answer_{opt}.s").read_text(errors="replace"))
            if not listing or "func0:" not in listing or len(listing) > MAX_ASM_CHARS:
                return []
            out.append((opt, listing, target_text))
    return out


def _iter_exebench_candidates(zst_dir: Path, max_scan: int, seed: int) -> list[tuple[str, str, str]]:
    files = sorted(zst_dir.glob("*.jsonl.zst"))
    pool: list[tuple[str, str, str]] = []
    for path in files:
        with subprocess.Popen(["zstdcat", str(path)], stdout=subprocess.PIPE, text=True, errors="replace") as proc:
            assert proc.stdout is not None  # noqa: S101
            for line in proc.stdout:
                row = json.loads(line)
                text: dict[str, Any] = row.get("text", row)
                fname = text.get("fname") or ""
                code = text.get("func_def") or ""
                deps = text.get("angha_deps") or text.get("real_deps") or ""
                if not fname or not code or not re.fullmatch(r"[A-Za-z_]\w*", fname):
                    continue
                if MIN_CODE_CHARS <= len(code) <= MAX_CODE_CHARS:
                    pool.append((fname, deps, code))
                    if len(pool) >= max_scan:
                        proc.terminate()
                        break
        if len(pool) >= max_scan:
            break
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool


def _held_sigs(paths: list[Path]) -> set[tuple[str, ...]]:
    sigs: set[tuple[str, ...]] = set()
    for p in paths:
        for r in read_jsonl(p):
            if r.task.kind == "decompile":
                sigs.add(asm_signature(r.task.asm))
    return sigs


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _compile_pool(
    candidates: list[tuple[str, str, str]],
    *,
    held: set[tuple[str, ...]],
    target_functions: int,
    workers: int,
) -> tuple[list[dict[str, Any]], int]:
    seen: set[tuple[str, ...]] = set(held)
    exe_rows: list[dict[str, Any]] = []
    compiled_funcs = 0
    with ThreadPoolExecutor(workers) as pool:
        for compiled in pool.map(_compile_one, candidates):
            if not compiled:
                continue
            added_any = False
            for opt, listing, target_text in compiled:
                sig = asm_signature(listing)
                if not sig or sig in seen:
                    continue
                seen.add(sig)
                task = Task(f"exebench/{compiled_funcs:05d}/{opt}/decompile", "decompile", "train", opt, listing, None)
                exe_rows.append(
                    {
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt(task)},
                            {"role": "assistant", "content": f"```c\n{target_text}```\n"},
                        ]
                    }
                )
                added_any = True
            if added_any:
                compiled_funcs += 1
                if compiled_funcs >= target_functions:
                    break
    return exe_rows, compiled_funcs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hexorcist.exebench")
    parser.add_argument("--exebench-dir", type=Path, required=True)
    parser.add_argument("--mbpp-sft", type=Path, required=True)
    parser.add_argument("--sysc-sft", type=Path, required=True)
    parser.add_argument("--grpo-jsonl", type=Path)
    parser.add_argument("--exclude-asm", nargs="+", type=Path, required=True)
    parser.add_argument("--max-scan", type=int, default=8000)
    parser.add_argument("--target-functions", type=int, default=3500)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    held = _held_sigs(args.exclude_asm)
    candidates = _iter_exebench_candidates(args.exebench_dir, args.max_scan, args.seed)
    exe_rows, compiled_funcs = _compile_pool(
        candidates, held=held, target_functions=args.target_functions, workers=args.workers
    )

    mbpp = [{"messages": r["messages"]} for r in _load_jsonl(args.mbpp_sft)]
    sysc = [{"messages": r["messages"]} for r in _load_jsonl(args.sysc_sft)] * 3
    grpo_passes: list[dict[str, Any]] = []
    if args.grpo_jsonl and args.grpo_jsonl.exists():
        for item in _load_jsonl(args.grpo_jsonl):
            for comp, rew in zip(item["completions"], item["rewards"], strict=True):
                if rew >= 1.0:
                    grpo_passes.append({"messages": [*item["prompt"], *comp]})
                    break

    combined = [*mbpp, *sysc, *grpo_passes, *exe_rows]
    rng = random.Random(args.seed)
    rng.shuffle(combined)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in combined))

    summary = {
        "candidates_scanned": len(candidates),
        "exebench_functions_compiled": compiled_funcs,
        "exebench_rows": len(exe_rows),
        "mbpp_rows": len(mbpp),
        "sysc_rows": len(sysc),
        "grpo_pass_rows": len(grpo_passes),
        "total_rows": len(combined),
        "out": str(args.out),
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
