"""Unified reproducible CLI for Hexorcist: specs, data audit, cost/step estimation, and eval diffing."""

import argparse
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, TypedDict

import yaml

from hexorcist import eval as hx_eval
from hexorcist import factory, toolchain
from hexorcist.tasks import read_jsonl

# Modal published on-demand USD/hr rates (approximate; used for preflight budget guards).
MODAL_GPU_USD_PER_HR: dict[str, float] = {
    "H100": 3.95,
    "H200": 4.54,
    "A100": 2.10,
    "L40S": 1.95,
    "A10G": 1.10,
}
# Conservative throughput estimate (tokens/s) for 3B-4B LoRA SFT with packing on each GPU.
SFT_TOK_PER_SEC: dict[str, float] = {
    "H100": 18000.0,
    "H200": 20000.0,
    "A100": 10000.0,
    "L40S": 9000.0,
    "A10G": 4500.0,
}
# Assembly + C tokenizes denser than English prose (~3.0-3.3 chars/token on Mistral/Qwen tokenizers).
CHARS_PER_TOKEN = 3.2
_COMMENT_RE = re.compile(r"//|/\*")
_ASSERT_INC_RE = re.compile(r"#\s*include\s*<assert\.h>")
_WARN_WARMUP_FRAC = 0.25


class AuditReport(TypedDict):
    splits: dict[str, dict[str, int]]
    cross_split_source_overlaps: dict[str, int]
    cross_split_asm_overlaps: dict[str, int]
    sft: dict[str, int | float] | None
    ok: bool


class EstimateReport(TypedDict):
    recipe: str
    data: str
    gpu: str
    rows: int
    estimated_tokens: int
    dropped_over_max_length: int
    packed_sequences: int
    effective_batch: int
    steps_per_epoch: int
    total_steps: int
    warmup_steps: int
    warmup_fraction: float
    estimated_train_minutes: float
    estimated_modal_usd: float
    warnings: list[str]
    ok: bool


def _emit(payload: object) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def collect_specs() -> dict[str, Any]:
    """Collect host/container toolchain, seccomp, disk, and GPU metadata."""
    disk = shutil.disk_usage(Path.cwd())
    seccomp_ok = True
    seccomp_err: str | None = None
    try:
        toolchain.launcher()
    except RuntimeError as error:
        seccomp_ok = False
        seccomp_err = str(error)
    gpu_info: str | None = None
    if shutil.which("nvidia-smi"):
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            gpu_info = res.stdout.strip()
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpus": os.cpu_count(),
        "disk_free_gb": round(disk.free / (1 << 30), 2),
        "toolchain": toolchain.identity(),
        "seccomp_ok": seccomp_ok,
        "seccomp_error": seccomp_err,
        "gpu": gpu_info,
    }


def audit_data(
    *,
    train: Path | None,
    dev: Path | None,
    release: Path | None,
    sft: Path | None,
    max_length: int = 4096,
) -> AuditReport:
    """Audit splits for source/assembly leakage, opt-level redundancy, and SFT target hygiene."""
    loaded = {}
    for name, path in (("train", train), ("dev", dev), ("release", release)):
        if path is not None:
            loaded[name] = [r for r in read_jsonl(path) if r.task.kind == "decompile"]

    splits_summary: dict[str, dict[str, int]] = {}
    sources_by_split: dict[str, set[str]] = {}
    sigs_by_split: dict[str, set[tuple[str, ...]]] = {}
    for name, recs in loaded.items():
        sigs = [factory.asm_signature(r.task.asm) for r in recs]
        sources_by_split[name] = {r.secret.source.id for r in recs}
        sigs_by_split[name] = set(sigs)
        splits_summary[name] = {
            "decompile_rows": len(recs),
            "unique_sources": len(sources_by_split[name]),
            "unique_asms": len(sigs_by_split[name]),
            "duplicate_asms": len(sigs) - len(sigs_by_split[name]),
        }

    pairs = (("train", "dev"), ("train", "release"), ("dev", "release"))
    src_overlaps = {
        f"{a}_{b}": len(sources_by_split[a] & sources_by_split[b])
        for a, b in pairs
        if a in sources_by_split and b in sources_by_split
    }
    asm_overlaps = {
        f"{a}_{b}": len(sigs_by_split[a] & sigs_by_split[b])
        for a, b in pairs
        if a in sigs_by_split and b in sigs_by_split
    }

    sft_summary: dict[str, int | float] | None = None
    if sft is not None:
        raw_rows = [json.loads(line) for line in sft.read_text().splitlines() if line.strip()]
        tok_lens: list[int] = []
        comments = 0
        assert_incs = 0
        for row in raw_rows:
            msgs = row["messages"]
            total_chars = sum(len(m["content"]) for m in msgs)
            tok_lens.append(math.ceil(total_chars / CHARS_PER_TOKEN))
            asst = msgs[-1]["content"]
            if _COMMENT_RE.search(asst):
                comments += 1
            if _ASSERT_INC_RE.search(asst):
                assert_incs += 1
        tok_lens.sort()
        n = len(tok_lens)
        sft_summary = {
            "rows": n,
            "est_tokens_total": sum(tok_lens),
            "est_tokens_p50": tok_lens[n // 2] if n else 0,
            "est_tokens_p95": tok_lens[int(n * 0.95)] if n else 0,
            "est_tokens_max": tok_lens[-1] if n else 0,
            "est_dropped_over_max_length": sum(t > max_length for t in tok_lens),
            "targets_with_comments": comments,
            "targets_with_assert_include": assert_incs,
        }

    ok = all(v == 0 for v in src_overlaps.values()) and all(
        v == 0 for k, v in asm_overlaps.items() if k.startswith("train_")
    )
    return {
        "splits": splits_summary,
        "cross_split_source_overlaps": src_overlaps,
        "cross_split_asm_overlaps": asm_overlaps,
        "sft": sft_summary,
        "ok": ok,
    }


def estimate_sft(recipe_path: Path, data_path: Path, gpu: str = "H100") -> EstimateReport:
    """Estimate SFT packed steps, warmup %, runtime, and Modal cost, flagging recipe misconfigurations."""
    if gpu not in MODAL_GPU_USD_PER_HR:
        raise ValueError(f"unsupported gpu {gpu!r}; choose from {sorted(MODAL_GPU_USD_PER_HR)}")
    cfg: dict[str, Any] = yaml.safe_load(recipe_path.read_text())
    max_length = int(cfg.get("max_length", 4096))
    packing = bool(cfg.get("packing", False))
    batch = int(cfg.get("per_device_train_batch_size", 1))
    accum = int(cfg.get("gradient_accumulation_steps", 1))
    epochs = float(cfg.get("num_train_epochs", 1.0))
    warmup_raw = float(cfg.get("warmup_steps", 0))
    eval_strategy = str(cfg.get("eval_strategy", "no"))
    eval_steps = int(cfg.get("eval_steps", 0)) if cfg.get("eval_steps") is not None else 0

    raw_rows = [json.loads(line) for line in data_path.read_text().splitlines() if line.strip()]
    kept_tokens = 0
    dropped = 0
    for row in raw_rows:
        est_tok = math.ceil(sum(len(m["content"]) for m in row["messages"]) / CHARS_PER_TOKEN)
        if est_tok > max_length:
            dropped += 1
        else:
            kept_tokens += est_tok

    kept_rows = len(raw_rows) - dropped
    packed_seqs = max(1, math.ceil(kept_tokens / max_length)) if packing else kept_rows
    effective_batch = batch * accum
    steps_per_epoch = max(1, math.ceil(packed_seqs / effective_batch))
    total_steps = max(1, round(steps_per_epoch * epochs))
    warmup_steps = round(total_steps * warmup_raw) if 0 < warmup_raw < 1 else int(warmup_raw)
    warmup_frac = round(warmup_steps / total_steps, 4)

    train_tokens = kept_tokens * epochs
    train_seconds = (train_tokens / SFT_TOK_PER_SEC[gpu]) + 90.0  # include model load + save overhead
    train_minutes = round(train_seconds / 60.0, 2)
    modal_usd = round((train_seconds / 3600.0) * MODAL_GPU_USD_PER_HR[gpu], 3)

    warnings: list[str] = []
    if not cfg.get("model_revision"):
        warnings.append("model_revision is not pinned in recipe")
    if warmup_frac > _WARN_WARMUP_FRAC:
        warnings.append(f"warmup_steps ({warmup_steps}/{total_steps} = {warmup_frac:.0%}) exceeds 25% of training")
    if eval_strategy == "steps" and eval_steps > total_steps:
        warnings.append(f"eval_steps ({eval_steps}) > total_steps ({total_steps}): eval will never run")
    if cfg.get("test_size"):
        warnings.append("test_size splits rows randomly and can leak opt levels of the same source")

    return {
        "recipe": str(recipe_path),
        "data": str(data_path),
        "gpu": gpu,
        "rows": len(raw_rows),
        "estimated_tokens": kept_tokens,
        "dropped_over_max_length": dropped,
        "packed_sequences": packed_seqs,
        "effective_batch": effective_batch,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "warmup_fraction": warmup_frac,
        "estimated_train_minutes": train_minutes,
        "estimated_modal_usd": modal_usd,
        "warnings": warnings,
        "ok": not warnings,
    }


def _load_eval_rows(path: Path) -> list[hx_eval.EvalRow]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hexorcist")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("specs", help="print host/container toolchain, seccomp, disk, and GPU specs")

    data_p = sub.add_parser("data", help="dataset audit and factory wrappers")
    data_sub = data_p.add_subparsers(dest="data_cmd", required=True)
    audit_p = data_sub.add_parser("audit", help="check splits and SFT JSONL for leaks and target noise")
    audit_p.add_argument("--train", type=Path)
    audit_p.add_argument("--dev", type=Path)
    audit_p.add_argument("--release", type=Path)
    audit_p.add_argument("--sft", type=Path)
    audit_p.add_argument("--max-length", type=int, default=4096)

    est_p = sub.add_parser("estimate", help="estimate SFT steps, runtime, and Modal spend before launching")
    est_p.add_argument("recipe", type=Path)
    est_p.add_argument("data", type=Path)
    est_p.add_argument("--gpu", choices=sorted(MODAL_GPU_USD_PER_HR), default="H100")

    eval_p = sub.add_parser("eval-diff", help="paired win/loss/tie diff between two eval results.jsonl files")
    eval_p.add_argument("base", type=Path)
    eval_p.add_argument("candidate", type=Path)

    args = parser.parse_args(argv)
    if args.cmd == "specs":
        _emit(collect_specs())
        return 0
    if args.cmd == "data" and args.data_cmd == "audit":
        report = audit_data(
            train=args.train, dev=args.dev, release=args.release, sft=args.sft, max_length=args.max_length
        )
        _emit(report)
        return 0 if report["ok"] else 1
    if args.cmd == "estimate":
        est = estimate_sft(args.recipe, args.data, gpu=args.gpu)
        _emit(est)
        return 0 if est["ok"] else 1
    if args.cmd == "eval-diff":
        diff = hx_eval.diff_runs(_load_eval_rows(args.base), _load_eval_rows(args.candidate))
        _emit(diff)
        return 0
    return 1
