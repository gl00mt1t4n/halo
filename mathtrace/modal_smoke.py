"""Smoke test: Halo 1.3.0 image on one Modal H100, a few SFT steps.

    modal run mathtrace/modal_smoke.py
"""

from pathlib import Path

import modal

app = modal.App("mathtrace-smoke")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def smoke() -> int:
    import os

    import torch
    import whitehalo as wh

    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    result = wh.sft(
        wh.example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        overrides=[
            wh.override("output_dir", "/mnt/halo/checkpoints/smoke"),
            wh.override("report_to", "none"),
            wh.override("max_steps", 5),
        ],
    )
    volume.commit()
    return result.returncode


@app.local_entrypoint()
def main() -> None:
    rc = smoke.remote()
    print("halo sft return code:", rc)
    if rc != 0:
        raise SystemExit(rc)
