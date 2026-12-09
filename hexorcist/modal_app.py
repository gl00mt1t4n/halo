"""Modal jobs in the public Halo image: grader check, LoRA SFT, 4x H100 Full-FT, unified eval, merge, and GRPO.

Run from the repository root, for example:
  modal run hexorcist/modal_app.py --job check
  modal run --detach hexorcist/modal_app.py --job full-sft --run-name full-sft-v5-abi --data-file sft-v5-abi.jsonl
  modal run --detach hexorcist/modal_app.py --job eval --model-dir base --split release --best-of 1
"""

import json
import os
import subprocess
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, get_args

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
REVISION = "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
ROOT = Path(__file__).resolve().parent.parent
Job = Literal["check", "sft", "full-sft", "eval", "merge", "grpo"]

app = modal.App("hexorcist")
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/opt/hx",
            "HF_HOME": "/mnt/hx/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(ROOT / "hexorcist", "/opt/hx/hexorcist", ignore=[".venv", "**/__pycache__", "tests"])
)
volume = modal.Volume.from_name("hexorcist", create_if_missing=True, version=2)


def _run(argv: list[str], cwd: str = "/opt/hx", env: dict[str, str] | None = None) -> str:
    """Run a command, streaming stdout/stderr live to Modal logs and failing loud on non-zero exit."""
    header = f"$ {' '.join(argv)}\n"
    sys.stdout.write(header)
    sys.stdout.flush()
    tail: deque[str] = deque(maxlen=200)
    with subprocess.Popen(
        argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    ) as proc:
        assert proc.stdout is not None  # noqa: S101
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line)
        code = proc.wait()
    summary = f"{header}exit {code}\n{''.join(tail)}"
    if code != 0:
        raise RuntimeError(summary)
    return summary


def _eval_splits(
    model: str, run_name: str, *, adapter: str | None = None, batch_size: int = 32, best_of: int = 1
) -> list[str]:
    logs: list[str] = []
    for split, suffix in (("dev", "dev"), ("sysc-eval", "sysc")):
        data_path = Path(f"/mnt/hx/data/{split}.jsonl")
        if not data_path.exists():
            continue
        argv = [
            "python",
            "-m",
            "hexorcist.eval",
            "--model",
            model,
            "--data",
            str(data_path),
            "--out",
            f"/mnt/hx/runs/{run_name}-{suffix}",
            "--best-of",
            str(best_of),
            "--batch-size",
            str(batch_size),
        ]
        if adapter is not None:
            argv += ["--adapter", adapter]
        logs.append(_run(argv))
        volume.commit()
    return logs


@app.function(image=image, cpu=8, memory=8192, volumes={"/mnt/hx": volume}, timeout=20 * 60)
def check() -> str:
    """Run the grader selfcheck on dev and release decompile records inside the judged image."""
    return "\n".join(
        [
            _run(["python", "-m", "hexorcist", "specs"]),
            _run(["python", "-m", "hexorcist.grader", "selfcheck", "/mnt/hx/data/dev.jsonl", "--hang", "8"]),
            _run(["python", "-m", "hexorcist.grader", "selfcheck", "/mnt/hx/data/release.jsonl", "--hang", "8"]),
        ]
    )


@app.function(image=image, gpu="H100", cpu=8, memory=32768, volumes={"/mnt/hx": volume}, timeout=45 * 60)
def evaluate(  # noqa: PLR0913 - Modal remote entrypoint args
    *,
    model_dir: str = "base",
    out_dir: str = "/mnt/hx/runs/eval-dev",
    split: str = "dev",
    adapter_dir: str = "",
    best_of: int = 1,
    batch_size: int = 32,
    limit: int = 0,
) -> str:
    """Unified eval for base, Full-FT checkpoints, or LoRA adapters at any `--best-of N`."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    from hexorcist.eval import resolve_checkpoint  # noqa: PLC0415

    resolved = (
        snapshot_download(MODEL, revision=REVISION)
        if model_dir == "base"
        else resolve_checkpoint(model_dir, "config.json")
    )
    argv = [
        "python",
        "-m",
        "hexorcist.eval",
        "--model",
        resolved,
        "--data",
        f"/mnt/hx/data/{split}.jsonl",
        "--out",
        out_dir,
        "--best-of",
        str(best_of),
        "--batch-size",
        str(batch_size if best_of == 1 else min(batch_size, 8)),
    ]
    if adapter_dir:
        argv += ["--adapter", adapter_dir]
    if limit:
        argv += ["--limit", str(limit)]
    log = _run(argv)
    volume.commit()
    return log


@app.function(image=image, gpu="H100", cpu=8, memory=49152, volumes={"/mnt/hx": volume}, timeout=40 * 60)
def sft(run_name: str = "sft-v2", batch_size: int = 32) -> str:
    """Run LoRA SFT on 1x H100, then evaluate the adapter directly on dev + sysc-eval."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    out = f"/mnt/hx/checkpoints/{run_name}-ministral3-3b-decompile"
    logs = [
        _run(
            ["python", "scripts/training/sft.py", "/opt/hx/hexorcist/recipes/sft.yaml", f"--output_dir={out}"],
            cwd="/workspace",
        )
    ]
    volume.commit()
    base = snapshot_download(MODEL, revision=REVISION)
    logs.extend(_eval_splits(base, run_name, adapter=out, batch_size=batch_size))
    return "\n".join(logs)


@app.function(image=image, gpu="H100:4", cpu=16, memory=131072, volumes={"/mnt/hx": volume}, timeout=45 * 60)
def full_sft(run_name: str = "full-sft-v5-abi", data_file: str = "sft-v5-abi.jsonl", batch_size: int = 32) -> str:
    """Run 4x H100 FSDP2 Full Fine-Tuning on `/mnt/hx/data/{data_file}`, then evaluate on dev + sysc-eval."""
    import yaml  # noqa: PLC0415

    from hexorcist.eval import resolve_checkpoint  # noqa: PLC0415

    out = f"/mnt/hx/checkpoints/{run_name}-ministral3-3b-decompile"
    cfg = yaml.safe_load(Path("/opt/hx/hexorcist/recipes/sft_full.yaml").read_text())
    cfg["dataset"] = [f"/mnt/hx/data/{data_file}"]
    cfg["output_dir"] = out
    rendered = Path(f"/tmp/{run_name}.yaml")  # noqa: S108 - container scratch
    rendered.write_text(yaml.safe_dump(cfg, sort_keys=False))
    logs = [_run(["torchrun", "--nproc_per_node=4", "scripts/training/sft.py", str(rendered)], cwd="/workspace")]
    volume.commit()
    logs.extend(_eval_splits(resolve_checkpoint(out, "config.json"), run_name, batch_size=batch_size))
    return "\n".join(logs)


@app.function(image=image, gpu="H100", cpu=8, memory=49152, volumes={"/mnt/hx": volume}, timeout=20 * 60)
def merge(adapter_dir: str = "/mnt/hx/checkpoints/sft-ministral3-3b-decompile") -> str:
    """Merge a LoRA adapter (or its latest checkpoint-* subdir) into a standalone checkpoint."""
    from hexorcist.eval import resolve_checkpoint  # noqa: PLC0415

    log = _run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            resolve_checkpoint(adapter_dir, "adapter_config.json"),
            "--output_dir",
            f"{adapter_dir}-merged",
            "--base_revision",
            REVISION,
        ],
        cwd="/workspace",
    )
    volume.commit()
    return log


def _sample_sharded(  # noqa: PLR0913 - rollout shard config
    model_path: str,
    rl_data: str,
    grpo_data: str,
    *,
    k: int,
    batch_size: int,
    reward_mode: str,
    num_gpus: int = 4,
) -> list[str]:
    """Shard rollout sampling + CPU grading across `num_gpus` in parallel and merge the JSONL shards."""
    shards = [Path(f"/tmp/grpo-shard-{i}.jsonl") for i in range(num_gpus)]  # noqa: S108 - container scratch

    def _run_shard(idx: int) -> str:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(idx)}
        return _run(
            [
                "python",
                "-m",
                "hexorcist.rl",
                "--model",
                model_path,
                "--data",
                f"/mnt/hx/data/{rl_data}",
                "--out",
                str(shards[idx]),
                "--k",
                str(k),
                "--batch-size",
                str(batch_size),
                "--workers",
                "4",
                "--reward-mode",
                reward_mode,
                "--shard-idx",
                str(idx),
                "--num-shards",
                str(num_gpus),
            ],
            env=env,
        )

    with ThreadPoolExecutor(max_workers=num_gpus) as pool:
        logs = list(pool.map(_run_shard, range(num_gpus)))

    out_path = Path(grpo_data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as dst:
        for shard in shards:
            dst.write(shard.read_text())
    shard_stats = [json.loads(s.with_suffix(".stats.json").read_text()) for s in shards]
    total_prompts = sum(s["prompts"] for s in shard_stats)
    total_samples = sum(s["total_samples"] for s in shard_stats)
    merged = {
        "prompts": total_prompts,
        "total_samples": total_samples,
        "informative_groups": sum(s["informative_groups"] for s in shard_stats),
        "pass_at_1": round(sum(s["pass_at_1"] * s["total_samples"] for s in shard_stats) / max(1, total_samples), 4),
        "pass_at_k": round(sum(s["pass_at_k"] * s["prompts"] for s in shard_stats) / max(1, total_prompts), 4),
        "mean_reward": round(
            sum(s["mean_reward"] * s["total_samples"] for s in shard_stats) / max(1, total_samples), 4
        ),
        "k": k,
        "num_shards": num_gpus,
    }
    out_path.with_suffix(".stats.json").write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(f"Merged {num_gpus} shards: {json.dumps(merged)}\n")
    sys.stdout.flush()
    return logs


@app.function(image=image, gpu="H100:4", cpu=16, memory=131072, volumes={"/mnt/hx": volume}, timeout=45 * 60)
def grpo(  # noqa: PLR0913 - Modal remote entrypoint args
    *,
    k: int = 8,
    batch_size: int = 8,
    sft_name: str = "full-sft-v5-abi",
    run_name: str = "grpo-v5",
    rl_data: str = "rl-v5.jsonl",
    reward_mode: str = "sharp",
) -> str:
    """Sample k completions across 4x H100, run 4-GPU Offline GRPO, and eval on dev + sysc."""
    import yaml  # noqa: PLC0415

    from hexorcist.eval import resolve_checkpoint  # noqa: PLC0415

    sft_dir = f"/mnt/hx/checkpoints/{sft_name}-ministral3-3b-decompile"
    logs: list[str] = []
    try:
        model_path = resolve_checkpoint(sft_dir, "config.json")
    except ValueError:
        model_path = f"{sft_dir}-merged"
        if not Path(model_path, "config.json").exists():
            logs.append(
                _run(
                    [
                        "python",
                        "scripts/after_training/merge_peft_adapters.py",
                        "--adapter_dir",
                        resolve_checkpoint(sft_dir, "adapter_config.json"),
                        "--output_dir",
                        model_path,
                        "--base_revision",
                        REVISION,
                    ],
                    cwd="/workspace",
                )
            )
            volume.commit()
    grpo_data = f"/mnt/hx/data/{run_name}.jsonl"
    grpo_out = f"/mnt/hx/checkpoints/{run_name}-ministral3-3b-decompile"
    if not (Path(grpo_data).exists() and Path(grpo_data).stat().st_size > 0):
        logs.extend(
            _sample_sharded(
                model_path,
                rl_data,
                grpo_data,
                k=k,
                batch_size=batch_size,
                reward_mode=reward_mode,
                num_gpus=4,
            )
        )
        volume.commit()
    cfg = yaml.safe_load(Path("/opt/hx/hexorcist/recipes/offline_grpo.yaml").read_text())
    cfg["model_name_or_path"] = model_path
    cfg["dataset"] = [grpo_data]
    cfg["output_dir"] = grpo_out
    cfg["gradient_accumulation_steps"] = 8
    rendered = Path(f"/tmp/{run_name}.yaml")  # noqa: S108 - container scratch
    rendered.write_text(yaml.safe_dump(cfg, sort_keys=False))
    logs.append(
        _run(["torchrun", "--nproc_per_node=4", "scripts/training/grpo/offline.py", str(rendered)], cwd="/workspace")
    )
    volume.commit()
    logs.extend(_eval_splits(model_path, run_name, adapter=grpo_out, batch_size=32))
    return "\n".join(logs)


@app.local_entrypoint()
def main(  # noqa: PLR0913, PLR0917 - Modal CLI entrypoint flags
    job: str = "check",
    limit: int = 0,
    batch_size: int = 32,
    split: str = "dev",
    run_name: str = "full-sft-v5-abi",
    data_file: str = "sft-v5-abi.jsonl",
    model_dir: str = "base",
    adapter_dir: str = "",
    out_dir: str = "",
    best_of: int = 1,
) -> None:
    valid = get_args(Job)
    if job not in valid:
        raise ValueError(f"unknown job {job!r}; expected one of {valid}")
    if job == "check":
        print(check.remote())  # noqa: T201
        return
    if job == "eval":
        target_out = out_dir or f"/mnt/hx/runs/{run_name}-bestof{best_of}-{split}"
        call = evaluate.spawn(
            model_dir=model_dir,
            out_dir=target_out,
            split=split,
            adapter_dir=adapter_dir,
            best_of=best_of,
            batch_size=batch_size,
            limit=limit,
        )
    elif job == "sft":
        call = sft.spawn(run_name=run_name, batch_size=batch_size)
    elif job == "full-sft":
        call = full_sft.spawn(run_name=run_name, data_file=data_file, batch_size=batch_size)
    elif job == "merge":
        call = merge.spawn()
    else:
        call = grpo.spawn(run_name=run_name, rl_data=data_file)
    print(f"spawned {job}: {call.object_id}; results land on the hexorcist volume")  # noqa: T201
