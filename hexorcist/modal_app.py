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
from pathlib import Path
from typing import Literal, get_args

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
REVISION = "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
ROOT = Path(__file__).resolve().parent.parent
Job = Literal["check", "baseline", "sft", "eval", "merge", "grpo"]

app = modal.App("hexorcist")
# Keep the image tiny: ship only code + recipes; datasets and checkpoints live on the persistent Modal Volume.
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": "/opt/hx", "HF_HOME": "/mnt/hx/hf", "HF_HUB_DISABLE_TELEMETRY": "1"})
    .add_local_dir(ROOT / "hexorcist", "/opt/hx/hexorcist", ignore=[".venv", "**/__pycache__", "tests"])
)
volume = modal.Volume.from_name("hexorcist", create_if_missing=True, version=2)


def _run(argv: list[str], cwd: str = "/opt/hx") -> str:
    """Run a command and fail loud on non-zero exit so broken stages never cascade."""
    done = subprocess.run(argv, capture_output=True, text=True, check=False, cwd=cwd)
    log = f"$ {' '.join(argv)}\nexit {done.returncode}\n{done.stdout[-4000:]}{done.stderr[-4000:]}"
    if done.returncode != 0:
        raise RuntimeError(log)
    return log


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


@app.function(image=image, gpu="H100", cpu=8, memory=49152, volumes={"/mnt/hx": volume}, timeout=30 * 60)
def sft(batch_size: int = 32) -> str:
    """Train LoRA SFT on /mnt/hx/data/sft-train.jsonl, then evaluate the adapter directly on dev (no 8 GB merge)."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - only in the image

    out = "/mnt/hx/checkpoints/sft-ministral3-3b-decompile"
    logs = [_run(["python", "scripts/training/sft.py", "/opt/hx/hexorcist/recipes/sft.yaml"], cwd="/workspace")]
    volume.commit()
    base = snapshot_download(MODEL, revision=REVISION)
    eval_argv = [
        "python",
        "-m",
        "hexorcist.eval",
        "--model",
        base,
        "--adapter",
        out,
        "--data",
        "/mnt/hx/data/dev.jsonl",
        "--out",
        "/mnt/hx/runs/sft-dev",
        "--batch-size",
        str(batch_size),
    ]
    logs.append(_run(eval_argv))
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
def grpo(k: int = 8, batch_size: int = 8) -> str:
    """Merge SFT v1, sample k completions on rl-train.jsonl, run Offline GRPO, and eval on dev."""
    from hexorcist.eval import _resolve_adapter_dir  # noqa: PLC0415

    sft_dir = "/mnt/hx/checkpoints/sft-ministral3-3b-decompile"
    merged = f"{sft_dir}-merged"
    grpo_data = "/mnt/hx/data/grpo-v1.jsonl"
    grpo_out = "/mnt/hx/checkpoints/grpo-v1-ministral3-3b-decompile"
    logs: list[str] = []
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
            ]
        )
    )
    volume.commit()
    logs.append(
        _run(
            ["python", "scripts/training/grpo/offline.py", "/opt/hx/hexorcist/recipes/offline_grpo.yaml"],
            cwd="/workspace",
        )
    )
    volume.commit()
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
                "/mnt/hx/data/dev.jsonl",
                "--out",
                "/mnt/hx/runs/grpo-v1-dev",
                "--batch-size",
                "32",
            ]
        )
    )
    volume.commit()
    return "\n".join(logs)


@app.local_entrypoint()
def main(job: str = "check", limit: int = 0, batch_size: int = 32, split: str = "dev") -> None:
    valid = get_args(Job)
    if job not in valid:
        raise ValueError(f"unknown job {job!r}; expected one of {valid}")
    if job == "check":
        print(check.remote())  # noqa: T201
        return
    if job == "baseline":
        call = baseline.spawn(limit=limit, batch_size=batch_size, split=split)
    elif job == "sft":
        call = sft.spawn(batch_size=batch_size)
    elif job == "eval":
        call = eval_adapter.spawn(split=split, batch_size=batch_size)
    elif job == "merge":
        call = merge.spawn()
    elif job == "grpo":
        call = grpo.spawn()
    else:
        raise ValueError(f"job {job!r} has no dispatcher")
    print(f"spawned {job}: {call.object_id}; results land on the hexorcist volume")  # noqa: T201
