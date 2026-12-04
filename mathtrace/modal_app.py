"""Halo on Modal: shared app, image and volume. Smoke test: modal run mathtrace/modal_app.py::smoke"""

import os

import modal

app = modal.App("mathtrace")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .pip_install("whitehalo==1.3.0", "typing_extensions>=4.14", "aiohttp>=3.12")
    .env({"HALO_IN_CONTAINER": "1", "PYTHONPATH": "/workspace", "HF_HOME": "/vol/hf"})
)
gpu_fn = app.function(
    image=image,
    gpu="H100",
    volumes={"/vol": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)


@gpu_fn
def smoke() -> None:
    import whitehalo as wh

    os.chdir("/workspace")
    overrides = {"output_dir": "/vol/checkpoints/smoke", "report_to": "none", "max_steps": 5}
    result = wh.sft(
        wh.example("examples/sft/qwen3/qwen3-4b-ultrachat-lora.yaml"),
        overrides=[wh.override(k, v) for k, v in overrides.items()],
    )
    volume.commit()
    assert result.returncode == 0, f"halo sft failed: {result.returncode}"
