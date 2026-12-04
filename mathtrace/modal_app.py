"""Halo on Modal: shared app, image and volume. Smoke test, from the repo root: modal run -m mathtrace.modal_app::smoke"""

import os

import modal

from mathtrace.config import GPU, HALO_VERSION, TRAIN_IMAGE

app = modal.App("mathtrace")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .pip_install(f"whitehalo=={HALO_VERSION}", "typing_extensions>=4.14", "aiohttp>=3.12")
    .env({"HALO_IN_CONTAINER": "1", "PYTHONPATH": "/workspace", "HF_HOME": "/vol/hf"})
    .add_local_python_source("mathtrace")
)
gpu_fn = app.function(
    image=image,
    gpu=GPU,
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
