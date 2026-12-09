"""Modal jobs in the public Halo image: grader check, dev baseline, LoRA SFT, adapter eval, and final merge.

Upload data once to the volume before running remote jobs:
  modal volume put hexorcist data/hexorcist/v1/dev.jsonl data/dev.jsonl
  modal volume put hexorcist data/hexorcist/v1/release.jsonl data/release.jsonl
  modal volume put hexorcist data/hexorcist/train-v2/sft-train.jsonl data/sft-train.jsonl

Run from the repository root, for example:
  modal run hexorcist/modal_app.py --job check
  modal run --detach hexorcist/modal_app.py --job baseline --limit 100
"""

import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Literal, get_args

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
REVISION = "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
ROOT = Path(__file__).resolve().parent.parent
Job = Literal["check", "baseline", "sft", "full-sft", "eval", "best-of", "merge", "grpo"]

app = modal.App("hexorcist")
# Keep the image tiny: ship only code + recipes; datasets and checkpoints live on the persistent Modal Volume.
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


def _run(argv: list[str], cwd: str = "/opt/hx") -> str:
    """Run a command, streaming stdout/stderr live to Modal logs and failing loud on non-zero exit."""
    header = f"$ {' '.join(argv)}\n"
    sys.stdout.write(header)
    sys.stdout.flush()
    tail: deque[str] = deque(maxlen=200)
    with subprocess.Popen(
        argv,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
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


@app.function(image=image, cpu=8, memory=8192, volumes={"/mnt/hx": volume}, timeout=20 * 60)
def check() -> str:
    """Run the grader selfcheck on dev and release decompile records inside the judged image."""
    out = [
        _run(["python", "-m", "hexorcist", "specs"]),
        _run(["python", "-m", "hexorcist.grader", "selfcheck", "/mnt/hx/data/dev.jsonl", "--hang", "8"]),
        _run(["python", "-m", "hexorcist.grader", "selfcheck", "/mnt/hx/data/release.jsonl", "--hang", "8"]),
    ]
    return "\n".join(out)


@app.function(image=image, gpu="H100", cpu=8, memory=32768, volumes={"/mnt/hx": volume}, timeout=45 * 60)
def baseline(limit: int = 0, batch_size: int = 32, split: str = "dev") -> str:
    """Score the pinned base model on dev or release; results stay on the volume."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - only in the image

    model = snapshot_download(MODEL, revision=REVISION)
    out = Path(f"/mnt/hx/runs/baseline-{split}")
    argv = [
        "python",
        "-m",
        "hexorcist.eval",
        "--model",
        model,
        "--data",
        f"/mnt/hx/data/{split}.jsonl",
        "--out",
        str(out),
        "--batch-size",
        str(batch_size),
    ]
    if limit:
        argv += ["--limit", str(limit)]
    log = _run(argv)
    volume.commit()
    return log


@app.function(image=image, gpu="H100", cpu=8, memory=49152, volumes={"/mnt/hx": volume}, timeout=40 * 60)
def sft(run_name: str = "sft-v2", batch_size: int = 32) -> str:
    """Train LoRA SFT into a fresh versioned checkpoint dir, then evaluate directly on dev (and sysc-eval if present)."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - only in the image

    out = f"/mnt/hx/checkpoints/{run_name}-ministral3-3b-decompile"
    logs = [
        _run(
            ["python", "scripts/training/sft.py", "/opt/hx/hexorcist/recipes/sft.yaml", f"--output_dir={out}"],
            cwd="/workspace",
        )
    ]
    volume.commit()
    base = snapshot_download(MODEL, revision=REVISION)
    for split, out_dir in (("dev", f"/mnt/hx/runs/{run_name}-dev"), ("sysc-eval", f"/mnt/hx/runs/{run_name}-sysc")):
        data_path = Path(f"/mnt/hx/data/{split}.jsonl")
        if not data_path.exists():
            continue
        logs.append(
            _run(
                [
                    "python",
                    "-m",
                    "hexorcist.eval",
                    "--model",
                    base,
                    "--adapter",
                    out,
                    "--data",
                    str(data_path),
                    "--out",
                    out_dir,
                    "--batch-size",
                    str(batch_size),
                ]
            )
        )
        volume.commit()
    return "\n".join(logs)


@app.function(image=image, gpu="H100:4", cpu=16, memory=131072, volumes={"/mnt/hx": volume}, timeout=45 * 60)
def full_sft(run_name: str = "full-sft-v4-4gpu", data_file: str = "sft-v4.jsonl", batch_size: int = 32) -> str:
    """Run 4x H100 FSDP2 Full Fine-Tuning on `/mnt/hx/data/{data_file}`, then evaluate on dev + sysc-eval."""
    import yaml  # noqa: PLC0415 - only in the image

    out = f"/mnt/hx/checkpoints/{run_name}-ministral3-3b-decompile"
    recipe_cfg = yaml.safe_load(Path("/opt/hx/hexorcist/recipes/sft_full.yaml").read_text())
    recipe_cfg["dataset"] = [f"/mnt/hx/data/{data_file}"]
    recipe_cfg["output_dir"] = out
    # 4 GPUs x batch 4 x grad_accum 1 = effective batch 16 (~64K tokens/step), ~4x faster wall-clock.
    recipe_cfg["per_device_train_batch_size"] = 4
    recipe_cfg["gradient_accumulation_steps"] = 1
    rendered = Path(f"/tmp/{run_name}.yaml")  # noqa: S108 - container scratch
    rendered.write_text(yaml.safe_dump(recipe_cfg, sort_keys=False))
    logs = [_run(["torchrun", "--nproc_per_node=4", "scripts/training/sft.py", str(rendered)], cwd="/workspace")]
    volume.commit()
    ckpts = sorted(
        (p for p in Path(out).glob("checkpoint-*") if p.is_dir() and (p / "config.json").exists()),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    model_dir = str(ckpts[-1]) if ckpts else out
    for split, out_dir in (("dev", f"/mnt/hx/runs/{run_name}-dev"), ("sysc-eval", f"/mnt/hx/runs/{run_name}-sysc")):
        data_path = Path(f"/mnt/hx/data/{split}.jsonl")
        if not data_path.exists():
            continue
        logs.append(
            _run(
                [
                    "python",
                    "-m",
                    "hexorcist.eval",
                    "--model",
                    model_dir,
                    "--data",
                    str(data_path),
                    "--out",
                    out_dir,
                    "--batch-size",
                    str(batch_size),
                ]
            )
        )
        volume.commit()
    return "\n".join(logs)


@app.function(image=image, gpu="H100", cpu=8, memory=32768, volumes={"/mnt/hx": volume}, timeout=45 * 60)
def eval_adapter(
    adapter_dir: str = "/mnt/hx/checkpoints/sft-ministral3-3b-decompile",
    out_dir: str = "/mnt/hx/runs/sft-dev",
    split: str = "dev",
    batch_size: int = 32,
) -> str:
    """Evaluate a saved LoRA adapter (or its latest checkpoint-* subdir) on dev or release."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - only in the image

    base = snapshot_download(MODEL, revision=REVISION)
    argv = [
        "python",
        "-m",
        "hexorcist.eval",
        "--model",
        base,
        "--adapter",
        adapter_dir,
        "--data",
        f"/mnt/hx/data/{split}.jsonl",
        "--out",
        out_dir,
        "--batch-size",
        str(batch_size),
    ]
    log = _run(argv)
    volume.commit()
    return log


@app.function(image=image, gpu="H100", cpu=8, memory=32768, volumes={"/mnt/hx": volume}, timeout=45 * 60)
def eval_best_of(
    model_dir: str = "/mnt/hx/checkpoints/full-sft-v4-4gpu-ministral3-3b-decompile/checkpoint-410",
    out_dir: str = "/mnt/hx/runs/full-sft-v4-bestof8-dev",
    split: str = "dev",
    best_of: int = 8,
    batch_size: int = 8,
) -> str:
    """Evaluate a checkpoint with Recompile-Guided Best-of-N reranking (zero hidden tests)."""
    argv = [
        "python",
        "-m",
        "hexorcist.eval",
        "--model",
        model_dir,
        "--data",
        f"/mnt/hx/data/{split}.jsonl",
        "--out",
        out_dir,
        "--best-of",
        str(best_of),
        "--batch-size",
        str(batch_size),
    ]
    log = _run(argv)
    volume.commit()
    return log


@app.function(image=image, gpu="H100", cpu=8, memory=49152, volumes={"/mnt/hx": volume}, timeout=20 * 60)
def merge(adapter_dir: str = "/mnt/hx/checkpoints/sft-ministral3-3b-decompile") -> str:
    """Merge a LoRA adapter (or its latest checkpoint-* subdir) into a standalone checkpoint."""
    from hexorcist.eval import _resolve_adapter_dir  # noqa: PLC0415

    resolved = _resolve_adapter_dir(adapter_dir)
    merged = f"{adapter_dir}-merged"
    log = _run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            resolved,
            "--output_dir",
            merged,
            "--base_revision",
            REVISION,
        ],
        cwd="/workspace",
    )
    volume.commit()
    return log


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={"/mnt/hx": volume}, timeout=60 * 60)
def grpo(
    k: int = 8,
    batch_size: int = 8,
    sft_name: str = "full-sft-v4-4gpu",
    run_name: str = "grpo-v4",
    reward_mode: str = "sharp",
) -> str:
    """Sample k completions from a Full-FT or merged LoRA SFT checkpoint, run Offline GRPO, and eval on dev + sysc."""
    import yaml  # noqa: PLC0415 - only in the image

    from hexorcist.eval import _resolve_adapter_dir  # noqa: PLC0415

    sft_dir = f"/mnt/hx/checkpoints/{sft_name}-ministral3-3b-decompile"
    full_ckpts = sorted(
        (
            p
            for p in Path(sft_dir).glob("checkpoint-*")
            if p.is_dir() and (p / "config.json").exists() and not (p / "adapter_config.json").exists()
        ),
        key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
    )
    logs: list[str] = []
    if full_ckpts:
        merged = str(full_ckpts[-1])
    elif Path(sft_dir, "config.json").exists() and not Path(sft_dir, "adapter_config.json").exists():
        merged = sft_dir
    else:
        merged = f"{sft_dir}-merged"
        if not Path(merged, "config.json").exists():
            logs.append(
                _run(
                    [
                        "python",
                        "scripts/after_training/merge_peft_adapters.py",
                        "--adapter_dir",
                        _resolve_adapter_dir(sft_dir),
                        "--output_dir",
                        merged,
                        "--base_revision",
                        REVISION,
                    ],
                    cwd="/workspace",
                )
            )
            volume.commit()
    grpo_data = f"/mnt/hx/data/{run_name}.jsonl"
    grpo_out = f"/mnt/hx/checkpoints/{run_name}-ministral3-3b-decompile"
    logs.append(
        _run(
            [
                "python",
                "-m",
                "hexorcist.rl",
                "--model",
                merged,
                "--data",
                "/mnt/hx/data/rl-train.jsonl",
                "--out",
                grpo_data,
                "--k",
                str(k),
                "--batch-size",
                str(batch_size),
                "--reward-mode",
                reward_mode,
            ]
        )
    )
    volume.commit()
    recipe_cfg = yaml.safe_load(Path("/opt/hx/hexorcist/recipes/offline_grpo.yaml").read_text())
    recipe_cfg["model_name_or_path"] = merged
    recipe_cfg["dataset"] = [grpo_data]
    recipe_cfg["output_dir"] = grpo_out
    rendered = Path(f"/tmp/{run_name}.yaml")  # noqa: S108 - container scratch
    rendered.write_text(yaml.safe_dump(recipe_cfg, sort_keys=False))
    logs.append(_run(["python", "scripts/training/grpo/offline.py", str(rendered)], cwd="/workspace"))
    volume.commit()
    for split, out_dir in (("dev", f"/mnt/hx/runs/{run_name}-dev"), ("sysc-eval", f"/mnt/hx/runs/{run_name}-sysc")):
        data_path = Path(f"/mnt/hx/data/{split}.jsonl")
        if not data_path.exists():
            continue
        logs.append(
            _run(
                [
                    "python",
                    "-m",
                    "hexorcist.eval",
                    "--model",
                    merged,
                    "--adapter",
                    grpo_out,
                    "--data",
                    str(data_path),
                    "--out",
                    out_dir,
                    "--batch-size",
                    "32",
                ]
            )
        )
        volume.commit()
    return "\n".join(logs)


@app.local_entrypoint()
def main(  # noqa: PLR0913, PLR0917 - Modal CLI entrypoint flags
    job: str = "check",
    limit: int = 0,
    batch_size: int = 32,
    split: str = "dev",
    run_name: str = "sft-v2",
    data_file: str = "sft-v4.jsonl",
) -> None:
    valid = get_args(Job)
    if job not in valid:
        raise ValueError(f"unknown job {job!r}; expected one of {valid}")
    if job == "check":
        print(check.remote())  # noqa: T201
        return
    if job == "baseline":
        call = baseline.spawn(limit=limit, batch_size=batch_size, split=split)
    elif job == "sft":
        call = sft.spawn(run_name=run_name, batch_size=batch_size)
    elif job == "full-sft":
        call = full_sft.spawn(
            run_name=run_name if run_name != "sft-v2" else "full-sft-v4-4gpu",
            data_file=data_file,
            batch_size=batch_size,
        )
    elif job == "eval":
        call = eval_adapter.spawn(split=split, batch_size=batch_size)
    elif job == "best-of":
        call = eval_best_of.spawn(split=split)
    elif job == "merge":
        call = merge.spawn()
    elif job == "grpo":
        call = grpo.spawn()
    else:
        raise ValueError(f"job {job!r} has no dispatcher")
    print(f"spawned {job}: {call.object_id}; results land on the hexorcist volume")  # noqa: T201
