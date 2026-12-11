# Hexorcist-3B

Fine-tuning [`mistralai/Ministral-3-3B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) with **White Circle Halo 1.3.0** to decompile stripped `gcc -O0..-O3 -S` x86-64 assembly back into compilable, test-verified C.

Built for the **White Circle Halo Competition** (`ft-mistral`, partner tracks: `modal`, `lovable`).

- **Live Arena**: https://hexorcist.lovable.app
- **Writeup**: https://hexorcist.lovable.app/?view=writeup
- **Weights (Apache-2.0)**: https://huggingface.co/gl00mt1t4n/hexorcist-3b
- **Datasets & Agent Traces**: https://huggingface.co/datasets/gl00mt1t4n/hexorcist-data
- **Launch Post**: https://x.com/gl00mt1t4n/status/2131259906585919862
- **Team lead**: `@gl00mt1t4n`

---

## Headline Results

All scores below are single-shot greedy `pass@1` against hidden `assert` tests inside a seccomp `gcc` sandbox, unless Best-of-4 is noted. Recipes were tuned on **676 Dev tasks** and evaluated once on **696 untouched Release tasks**.

- **4.5x** over base at heavy `-O3` optimization (`5.8% -> 25.9%`) and **3.24x** overall (`9.1% -> 29.3%`, 163 wins vs 22 losses)
- **Beats 7x-10x larger models** on all 174 untouched Release `-O2` tasks: **Hexorcist-3B 25.9%** vs **Qwen3-Coder-30B 19.5%** vs **gpt-oss-20b 16.1%** (Base 3B: `6.3%`)
- **99.0% compilable C** and **40.4% Dev accuracy** with zero-oracle Best-of-4 (recompile 4 guesses with `gcc -S`, pick the closest assembly match, zero hidden tests)
- **66% fewer runtime crashes** on Release (`127 -> 43`)

| Split / Metric | Base 3B | Hexorcist-3B | Delta |
|---|---:|---:|---:|
| Untouched Release (`release.jsonl`, 696 tasks) | 9.1% | **29.3%** | **3.24x** |
| Release `-O0` / `-O1` / `-O2` / `-O3` | 14.9% / 9.2% / 6.3% / 5.8% | **40.2% / 25.3% / 25.9% / 25.9%** | up to **4.5x** |
| Release HumanEval subset (100% held out) | 9.8% | **28.5%** | 2.9x (matches Dev 28.8%) |
| Release compile rate / runtime crashes | 80.2% / 127 | **92.5% / 43** | +12.3 pp / -66% |
| Dev (`dev.jsonl`, 676 tasks) single-shot | 7.8% | **36.8%** | 4.70x |
| Dev Best-of-4 (zero hidden tests) | 9.8% | **40.4%** | **99.0% compile** |
| Zero-shot Systems-C (`sysc-eval.jsonl`, 60 tasks) | 93.3% compile / 18 crashes | **100.0% compile / 3 crashes** | -83% crashes (0.0% pass) |

---

## The Dataset

Early runs trained on standard `objdump` hex disassembly, which hurt `-O1` and `-O3` performance. Compiling real C functions with the exact target `gcc` flags closed the format gap and drove the largest single accuracy jump.

- **7,449** real C functions from `jordiae/exebench` compiled across `-O0..-O3` (`+9.5%` pass@1 from format matching alone)
- **22,240** total training rows (ExeBench + MBPP + Systems-C), 100% compiler-generated with zero LLM teacher data
- **0 cross-split leaks**: caught and removed 13 exact-assembly leaks across splits that C 5-gram Jaccard missed
- **100% HumanEval held out** from training (`28.8%` Dev vs `28.5%` Release, zero overfitting)

---

## The Grader & Sandbox

No LLM-as-a-judge. Every candidate C function is compiled and run against hidden `assert` tests inside a hardened Linux sandbox built so a model cannot cheat the grader.

- **Seccomp syscall filter** + `0.5s` runtime caps; hidden test harness compiles from stdin (`gcc -x c -`) so nothing readable sits in `/tmp`
- **Symbol isolation** via `objcopy --keep-global-symbol=func0`, preventing candidate code from overriding `main` or `strcmp`
- **Anti-cheat checks**: inline assembly rejected at preprocess time; passed checks counted via per-run nonces over raw syscalls
- **79 automated tests** (`pytest`, `ruff`, `mypy --strict`, and grader escape probes)

---

## Training, RL & Infra (Halo 1.3.0 + Modal)

Ran the full training ladder on Modal H100s inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (about `$70` in Modal credits total), keeping only what actually improved held-out accuracy.

- **LoRA SFT** (1.9k rows): `7.8% -> 25.3%` Dev
- **LoRA GRPO**: `25.7%` Dev
- **Full-FT on all 3B text weights** (4x H100 DDP, Pixtral vision tower untouched, 22.2k rows): `35.2%` Dev
- **System V AMD64 ABI scratchpad** (`ABI: rdi=const int* arr, esi=int n...` prepended before the C block): `36.8%` Dev (`Full-FT v5-ABI`, shipped checkpoint)
- **Honest GRPO ablation**: 4x H100 Offline GRPO v5 (1,500 MBPP+SysC prompts, `kl_beta=0.04`) regressed Dev to `34.3%`, so it was dropped
- **Zero-oracle Best-of-4**: recompiling 4 guesses with `gcc -S` and picking the closest assembly match reached `40.4%` Dev and `99.0%` compile rate

---

## Using It & Reproducing

You can test `Hexorcist-3B` live at **https://hexorcist.lovable.app** across ~180 C functions and `-O0..-O3` flags (or paste your own C / raw x86-64) against Base `Ministral-3-3B`, `gpt-oss-20b`, and `Qwen3-Coder-30B-A3B`.

**Reproduce Release evaluation** (keyless, ~6 min on 1x H100 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`):

```bash
python -m hexorcist.eval \
  --model gl00mt1t4n/hexorcist-3b \
  --data hf://gl00mt1t4n/hexorcist-data/eval/release.jsonl \
  --out /tmp/hx-release \
  --best-of 1 --batch-size 32 --seed 0
```

For the base model, pass `--model mistralai/Ministral-3-3B-Instruct-2512-BF16 --revision ef287ce8b4b5f858eaf679e9d6402265beb8624f`.

**Reproduce training** (4x H100 DDP in Halo 1.3.0):

```bash
torchrun --nproc_per_node=4 scripts/training/sft.py hexorcist/recipes/sft_full.yaml
```

---

## Limits

- Targets single-function `gcc -S` x86-64 assembly (`func0`), not whole stripped ELF binaries, call graphs, or C++ templates.
- On 60 unseen multi-loop Systems-C algorithms (`sysc-eval.jsonl`), compile rate hits `100.0%` and crashes drop `18 -> 3` (`-83%`), but full-test pass rate remains `0.0%`.

---

## Module Map

| File | Role |
|---|---|
| `toolchain.py`, `asm.py` | Pinned `gcc -O0..-O3 -S` compilation, symbol stripping, normalized assembly similarity |
| `grader.py` | Seccomp-isolated C compilation + hidden `assert` harness with nonce-verified check counting |
| `abi.py` | Deterministic System V AMD64 register-to-parameter `ABI:` scratchpad generator |
| `factory.py`, `exebench.py`, `systems_c.py` | Dataset construction and cross-split assembly decontamination |
| `eval.py`, `cli.py` | Keyless `hf://` & local evaluation, Best-of-N recompile ranking, paired win/loss diffs |
| `recipes/` | Halo YAML configs (`sft.yaml`, `sft_full.yaml`, `offline_grpo.yaml`) |
| `modal_app.py`, `demo_api.py` | Modal training/eval runners and scale-to-zero FastAPI demo backend |
| `tests/` | 79 CPU tests covering grader isolation, decontamination, eval, and submission rules |
