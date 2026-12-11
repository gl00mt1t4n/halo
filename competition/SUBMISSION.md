# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-3B-Instruct-2512-BF16` (rev `ef287ce8b4b5f858eaf679e9d6402265beb8624f`)
- Best-use tracks: `modal`, `lovable`
- Team lead: `@gl00mt1t4n`
- Branch of the public fork that holds the final code: `work` (`https://github.com/gl00mt1t4n/halo/tree/work`)
- Writeup & Live Arena: `https://hexorcist.lovable.app/?view=writeup`
- Checkpoint: `https://huggingface.co/gl00mt1t4n/hexorcist-3b`
- Datasets & Trajectories: `https://huggingface.co/datasets/gl00mt1t4n/hexorcist-data`

## What changed and why

Hexorcist-3B post-trains `Ministral-3-3B-Instruct-2512-BF16` with White Circle Halo 1.3.0 to decompile stripped `gcc -O0..-O3 -S` x86-64 assembly back into compilable, functionally verified C. All code lives in `hexorcist/` (seccomp-isolated `gcc` grader, assembly decontamination pipeline, `exebench` compiler factory, deterministic System V AMD64 `ABI:` scratchpad generator, Halo 4x H100 Full-FT SFT & Offline GRPO recipes, keyless `eval.py`, and scale-to-zero Modal demo API). Matching exact `gcc -S` symbolic assembly rather than `objdump` hex, unlocking all 3B text weights (leaving the Pixtral vision tower untouched), and prepending an explicit `ABI:` register map drove a 3.24x jump on the untouched Release split. An Offline GRPO v5 ablation on 1,500 MBPP+SysC prompts regressed Dev `pass@1` from 36.83% to 34.32% and was dropped; the `Full-FT v5-ABI` checkpoint (`checkpoint-424`) is shipped.

## Result

Headline metric: greedy single-shot `pass@1` on the untouched Release split (`eval/release.jsonl`, 696 tasks, `do_sample=False`, `seed=0`, `max_new_tokens=1536`, `batch_size=32`, BF16, 1x H100 in `halo:hopper-1.3.0`):

- **Base Ministral-3-3B -> Hexorcist-3B (`v5-ABI`)**: **9.05%** (63/696) -> **29.31%** (204/696) (**3.24x**, +20.26 pp, 163 wins / 22 losses)
- Release `-O0`: 14.9% -> 40.2%
- Release `-O1`: 9.2% -> 25.3%
- Release `-O2`: 6.3% -> 25.9% (4.1x)
- Release `-O3`: 5.8% -> 25.9% (4.5x)
- Release HumanEval subset: 9.8% -> 28.5% (matches Dev 28.8%, zero overfitting)
- Release compile rate: 80.2% -> 92.5%; runtime crashes: 127 -> 43 (-66%)
- Dev (`dev.jsonl`, 676 tasks) single-shot: 7.84% -> 36.83% (4.70x)
- Dev Recompile-Guided Best-of-4 (zero hidden tests, `gcc -S` + `asm.similarity`): 9.76% -> 40.38% (99.0% compile rate)
- Dev Offline GRPO v5 ablation (dropped): 36.83% -> 34.32%
- Zero-shot Systems-C (`sysc-eval.jsonl`, 60 tasks): compile rate 93.3% -> 100.0%, runtime crashes 18 -> 3 (-83%), full pass@1 0.0% -> 0.0%

## How to reproduce

```bash
python -m hexorcist.eval --model gl00mt1t4n/hexorcist-3b --data hf://gl00mt1t4n/hexorcist-data/eval/release.jsonl --out /tmp/hx-release --best-of 1 --batch-size 32 --seed 0
```

Runs on 1x H100 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` in ~6 minutes with no tokens or extra installs. For the base model, pass `--model mistralai/Ministral-3-3B-Instruct-2512-BF16 --revision ef287ce8b4b5f858eaf679e9d6402265beb8624f`.

## What it builds on

- LLM4Decompile / `LLM4Binary/decompile-eval` (rev `b9271fae`, CC0)
- `jordiae/exebench` (real C functions compiled with pinned `gcc -O0..-O3 -S`)
- `mistralai/Ministral-3-3B-Instruct-2512-BF16` (rev `ef287ce8b4b5f858eaf679e9d6402265beb8624f`, Apache-2.0)
- White Circle Halo 1.3.0

## Limits

Targets single-function x86-64 `gcc -S` assembly (`func0`). Whole-binary call graphs, C++ templates, and obfuscated or packed binaries are not supported. On 60 unseen Systems-C algorithms (`sysc-eval.jsonl`), compile rate hits 100.0% and runtime crashes fall from 18 to 3, but full-test pass rate remains 0.0%.

## Acknowledgment

- Rules read and accepted by: @gl00mt1t4n, 2026-12-05
