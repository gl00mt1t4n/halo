"""Modal jobs in the public Halo image: the grader check, the dev baseline, and (later) SFT.

Run from the repository root, for example: `modal run hexorcist/modal_app.py::check`.
"""

import json
import subprocess
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ROOT = Path(__file__).resolve().parent.parent

app = modal.App("hexorcist")
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": "/opt/hx", "HF_HOME": "/mnt/hx/hf", "HF_HUB_DISABLE_TELEMETRY": "1"})
    .add_local_dir(ROOT / "hexorcist", "/opt/hx/hexorcist", ignore=[".venv", "**/__pycache__", "tests"])
    .add_local_dir(ROOT / "data/hexorcist/v1", "/opt/hx/data", ignore=["*.md"])
)
volume = modal.Volume.from_name("hexorcist", create_if_missing=True, version=2)


def _decompile_only(split: str) -> Path:
    path = Path(f"/tmp/{split}-decompile.jsonl")  # noqa: S108 - the container's own scratch
    lines = Path(f"/opt/hx/data/{split}.jsonl").read_text().splitlines()
    path.write_text("".join(line + "\n" for line in lines if json.loads(line)["task"]["kind"] == "decompile"))
    return path


def _run(argv: list[str], cwd: str = "/opt/hx") -> str:
    done = subprocess.run(argv, capture_output=True, text=True, check=False, cwd=cwd)
    return f"$ {' '.join(argv)}\nexit {done.returncode}\n{done.stdout[-4000:]}{done.stderr[-4000:]}"


@app.function(image=image, cpu=8, memory=8192, timeout=1800)
def check() -> str:
    """Run the grader in the judges' image: toolchain identity, then selfcheck on every decompile record."""
    out = [
        _run(["gcc", "--version"]),
        _run(["python", "-c", "from hexorcist import toolchain; print(toolchain.identity())"]),
    ]
    out += [
        _run(["python", "-m", "hexorcist.grader", "selfcheck", str(_decompile_only(s)), "--hang", "8"])
        for s in ("dev", "release")
    ]
    return "\n".join(out)


@app.function(image=image, gpu="H100", cpu=8, memory=32768, volumes={"/mnt/hx": volume}, timeout=3 * 3600)
def baseline(limit: int = 0, batch_size: int = 64) -> str:
    """Score the base model on the dev decompile records; results stay on the volume."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415 - only in the image

    model = snapshot_download(MODEL, revision=REVISION)
    out = Path("/mnt/hx/runs/baseline-dev")
    argv = ["python", "-m", "hexorcist.eval", "--model", model, "--data", str(_decompile_only("dev"))]
    argv += ["--out", str(out), "--batch-size", str(batch_size)] + (["--limit", str(limit)] if limit else [])
    log = _run(argv)
    volume.commit()
    return log


@app.function(image=image, gpu="H100", cpu=8, memory=65536, volumes={"/mnt/hx": volume}, timeout=6 * 3600)
def sft() -> str:
    """Train the LoRA recipe on /mnt/hx/data/sft-train.jsonl, merge it, and score the merged model on dev.

    Upload the rows first: `modal volume put hexorcist <rows>.jsonl data/sft-train.jsonl`.
    """
    out = "/mnt/hx/checkpoints/sft-qwen3-4b-decompile"
    merged = f"{out}-merged"
    log = [_run(["python", "scripts/training/sft.py", "/opt/hx/hexorcist/recipes/sft.yaml"], cwd="/workspace")]
    merge = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", out, "--output_dir", merged]
    log.append(_run(merge, cwd="/workspace"))
    volume.commit()
    argv = ["python", "-m", "hexorcist.eval", "--model", merged, "--data", str(_decompile_only("dev"))]
    log.append(_run([*argv, "--out", "/mnt/hx/runs/sft-dev", "--batch-size", "64"]))
    volume.commit()
    return "\n".join(log)


@app.local_entrypoint()
def main(job: str = "check", limit: int = 0) -> None:
    if job == "check":
        print(check.remote())  # noqa: T201
        return
    # Long jobs are spawned: with `modal run --detach` they keep running after this client exits.
    call = baseline.spawn(limit=limit) if job == "baseline" else sft.spawn()
    print(f"spawned {job}: {call.object_id}; results land on the hexorcist volume")  # noqa: T201
