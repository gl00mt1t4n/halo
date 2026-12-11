# Hexorcist-3B

Post-training [`mistralai/Ministral-3-3B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) with **White Circle Halo 1.3.0** to decompile stripped `gcc -O0..-O3 -S` x86-64 assembly back into compilable, functionally verified C.

Built for the **White Circle Halo Competition** (`ft-mistral`, partner tracks: `modal`, `lovable`).

- **Live Arena**: https://hexorcist.lovable.app
- **Writeup**: https://hexorcist.lovable.app/?view=writeup
- **Checkpoint (Apache-2.0)**: https://huggingface.co/gl00mt1t4n/hexorcist-3b
- **Datasets & Trajectories**: https://huggingface.co/datasets/gl00mt1t4n/hexorcist-data
- **Team lead**: `@gl00mt1t4n`

## Results

Greedy single-shot `pass@1` against hidden `assert` tests inside a seccomp-isolated `gcc` harness (unless Best-of-N is noted):

| Split / Metric | Base Ministral-3-3B | Hexorcist-3B (`v5-ABI`) | Delta |
|---|---:|---:|---:|
| **Untouched Release (`release.jsonl`, 696 tasks)** | **9.05%** (63/696) | **29.31%** (204/696) | **3.24x** (+20.26 pp, 163W / 22L) |
| Release `-O0` / `-O1` / `-O2` / `-O3` | 14.9% / 9.2% / 6.3% / 5.8% | 40.2% / 25.3% / 25.9% / 25.9% | up to 4.5x at `-O3` |
| Release HumanEval subset | 9.8% | 28.5% | 2.9x (matches Dev 28.8%) |
| Release compile rate / crashes | 80.2% / 127 | 92.5% / 43 | +12.3 pp / -66% crashes |
| Dev (`dev.jsonl`, 676 tasks) single-shot | 7.84% (53/676) | 36.83% (249/676) | 4.70x |
| Dev Recompile-Guided Best-of-4 (zero hidden tests) | 9.76% | **40.38%** (273/676) | 4.14x, **99.0% compile rate** |
| Dev Offline GRPO v5 ablation (dropped) | 36.83% (Full-FT) | 34.32% | -2.51 pp (honestly dropped) |
| Zero-shot Systems-C (`sysc-eval.jsonl`, 60 tasks) | 93.3% compile / 18 crashes | **100.0% compile / 3 crashes** | -83% crashes (0/60 full pass) |

## Reproduce Evaluation

Runs keyless on 1x H100 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (~6 min):

```bash
python -m hexorcist.eval \
  --model gl00mt1t4n/hexorcist-3b \
  --data hf://gl00mt1t4n/hexorcist-data/eval/release.jsonl \
  --out /tmp/hx-release \
  --best-of 1 --batch-size 32 --seed 0
```

For the base model, pass `--model mistralai/Ministral-3-3B-Instruct-2512-BF16 --revision ef287ce8b4b5f858eaf679e9d6402265beb8624f`.

## Training Recipe

Trained with Halo 1.3.0 on 4x H100 DDP (`hexorcist/recipes/sft_full.yaml`, 22,240 `gcc -S` format-matched ExeBench + MBPP + Systems-C rows with deterministic System V AMD64 `ABI:` scratchpads):

```bash
torchrun --nproc_per_node=4 scripts/training/sft.py hexorcist/recipes/sft_full.yaml
```

## Module Map

| File | Role |
|---|---|
| `toolchain.py`, `asm.py` | Pinned `gcc -O0..-O3 -S` compilation, symbol stripping, and normalized assembly similarity |
| `grader.py` | Seccomp-isolated C compilation + hidden `assert` harness with nonce-verified check counting |
| `abi.py` | Deterministic System V AMD64 register-to-parameter `ABI:` scratchpad generator |
| `factory.py`, `exebench.py`, `systems_c.py` | Dataset construction and cross-split assembly decontamination (0 leaks) |
| `eval.py`, `cli.py` | Keyless HF/local evaluation, recompile-guided Best-of-N ranking, and paired win/loss diffs |
| `recipes/` | Halo YAML configs for LoRA SFT (`sft.yaml`), 4x H100 Full-FT (`sft_full.yaml`), and Offline GRPO (`offline_grpo.yaml`) |
| `modal_app.py`, `demo_api.py` | Modal training/eval runners and scale-to-zero FastAPI demo backend |
| `tests/` | 78 CPU tests covering grader isolation, decontamination, eval, and competition submission rules |
