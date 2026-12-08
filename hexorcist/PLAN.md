# Hexorcist project plan

Ship one small local model (`mistralai/Ministral-3-3B-Instruct-2512-BF16`, `ft-mistral` track, `modal` partner track) that turns gcc x86-64 assembly into C that recompiles and passes the original tests. Post-train it with Halo 1.3.0 (SFT + 1 bounded round of Offline GRPO). The final evaluator runs in the public Halo image without API keys or extra installs.

V1 is single-shot, decompile-only (Security / Reverse Engineering positioning). Assembly repair stays out of v1 training, evaluation, and the demo; PR1's patch code and tests stay intact without further investment. Multi-turn retry loops, `gpt-oss-20b`, and `LLM4Decompile` reruns are cut from the critical path (cite published HumanEval-Decompile numbers in the writeup instead).

PR0 and PR1 are complete. Land the remaining work on private `work` in the order below. All repetitive operations (data audit, cost/step estimation, evaluation diffing, toolchain specs, Modal dispatch) go through the reproducible `python -m hexorcist` (`hx`) CLI. Get separate approval for paid GPU runs and for publication in PR8.

```mermaid
flowchart LR
    P0[PR0 Competition entry] --> P1[PR1 Grader and data]
    P1 --> P2A[PR2a Cleanup, CLI & isolation]
    P2A --> P2[PR2 Ministral-3-3B baseline]
    P2 --> P3[PR3 Clean SFT + RL data]
    P3 --> P4[PR4 LoRA SFT]
    P4 --> P5[PR5 Bounded Offline GRPO]
    P5 --> P6[PR6 Release eval]
    P4 -->|Skip RL if no lift| P6
    P6 --> P7[PR7 Demo and writeup]
    P7 --> P8[PR8 Submission]
```

## Evidence and scoring

The local handoff reports an early premise pilot on 40 C functions from `LLM4Binary/decompile-eval` at gcc `-O2`:

| Model | C passed tests | Identical assembly on recompile | Patch passed tests |
|---|---:|---:|---:|
| Claude Sonnet 5.5 | 36/40 | 11/40 | 35/40 |
| gpt-oss-20b | 8/40 | 0/40 | 11/40 |
| Qwen3-Coder-30B-A3B | 5/40 | 1/40 | 7/40 |

Early Qwen3-4B dev baseline (2026-12-08, H100, greedy, 2048 new tokens, revision `cdbee75f`, before switching to `ft-mistral`): 44/676 dev decompile tasks passed (6.5%: O0 17/169, O1 11/169, O2 7/169, O3 9/169), with 463/676 (68.5%) truncated mid-prose.

Give the model a fixed system prompt (overriding Ministral 3's date-injecting default and suppressing prose) plus one function's assembly, and ask for compilable C in one ` ```c ` block. Keep references and private tests out of every prompt.

Use single-shot decompile test pass rate as the headline score. Keep invalid, empty, and truncated replies in the denominator. Report results by optimization level (`O0`–`O3`) and paired win/loss/tie counts (`hx eval diff`). Exact assembly match is a diagnostic when toolchain identities match. Do not grade program speed.

## PR0 Confirm competition entry

- [x] `work` descends from `base_commit` (`2e91de0e...`) on Halo's `competition` branch; `origin` is private; `public` is a direct fork of `whitecircle/halo`.
- [x] Acknowledgment recorded in `competition/SUBMISSION.md` (`@gl00mt1t4n, 2026-12-05`).
- [x] Track updated to `ft-mistral`, model to `mistralai/Ministral-3-3B-Instruct-2512-BF16` (pinned revision `ef287ce8b4b5f858eaf679e9d6402265beb8624f`), and `partner_tracks: ["modal"]` in `competition/submission.yaml` and `competition/SUBMISSION.md`. `final_review` stays `false`.

## PR1 Build the grader and data factory

- [x] Core modules (`toolchain.py`, `asm.py`, `tasks.py`, `grader.py`, `factory.py`), tests, strict `ruff ALL` and `mypy --strict` gates in `hexorcist/pyproject.toml`.
- [x] Live selfcheck in `halo:hopper-1.3.0` (gcc 13.3) on all 1,372 dev+release decompile records: 0 mismatches, hanging answers timed out.

## PR2a Codebase cleanup, reproducible CLI, and grader isolation

- [ ] Files: `toolchain.py`, `grader.py`, `tasks.py`, `factory.py`, `eval.py`, `modal_app.py`, `cli.py`, `recipes/sft.yaml`, and tests.
- [ ] **Grader isolation**: Compile `harness.c` via stdin (`gcc -x c -`) so the nonce and hidden tests never touch disk as readable text; skip `-save-temps=obj` on harness builds; add `fchmod`, `fchown`, `fchmodat2`, `prlimit64`, `setpriority`, `sched_setaffinity` to the seccomp blocklist; verify in `halo:hopper-1.3.0`.
- [ ] **Data hygiene**: Add assembly-level decontamination (exact + normalized instruction sequence) to eliminate the 21 dev / 12 release exact assembly leaks found in v1; strip unused `#include <assert.h>` and C comments from SFT targets; deduplicate identical assemblies across opt levels in train; skip `unstable()` when `--patches 0`.
- [ ] **Eval & Modal hardening**: Support `AutoModelForImageTextToText` (Ministral 3) and `AutoModelForCausalLM` (Qwen3) via `AutoConfig`; support `--adapter` (PEFT) so checkpoints evaluate without an 8 GB merge; pass fixed system prompt and FlashAttention; overlap CPU grading with GPU generation; make `modal_app.py` fail fast on non-zero exit codes, reject unknown job names, tighten timeouts (30–45 min), and read clean decompile JSONL from the Modal Volume instead of baking 24 MB of patch data into the image.
- [ ] **Reproducible CLI (`python -m hexorcist` / `hx`)**: `hx data build|export-sft|audit`, `hx estimate` (exact token/step/warmup/eval/Modal-$ preflight), `hx eval` + `hx eval diff`, `hx specs`, and `hx verify-submission`.
- [ ] **Typed boundaries**: Replace untyped `dict[str, Any]` returns in `eval.py` and `factory.py` with typed dataclasses/`TypedDict`s, and add contract tests for `sft.yaml` and assembly decontamination.

## PR2 Measure the Ministral-3-3B base model

- [ ] Run `hx estimate` locally first, then run a 100-item dev smoke + full 676-row dev baseline on `mistralai/Ministral-3-3B-Instruct-2512-BF16` (`ef287ce8...`) with the fixed code-only system prompt and `max_new_tokens=1536`.
- [ ] Record pass rate by opt level (`O0`–`O3`), truncation rate, mean tokens, and Modal cost. If 3B base shows severe capacity limits even after SFT, `Ministral-3-8B-Instruct-2512-BF16` is a 1-line fallback.

## PR3 Build clean decompile SFT + RL training data

- [ ] Rebuild clean decompile-only `train` (and optionally `dev`/`release` on `gcc 13.3` in the Halo image so `exact`/`similarity` diagnostics work during judging).
- [ ] Run `hx data audit` and require: 0 cross-split source overlaps, 0 cross-split exact assembly overlaps, 0 `#include <assert.h>` artifacts or comments in SFT targets, and verified token-length distribution vs `max_length: 4096`.
- [ ] Reserve a held-out slice of harder `-O2`/`-O3` train sources (e.g., ~150–200 sources) for PR5 Offline GRPO so the SFT model is not saturated on RL prompts.

## PR4 Train and measure the LoRA SFT checkpoint

- [ ] Files: `hexorcist/recipes/sft.yaml` (calibrated step/warmup/eval math verified by `hx estimate`: `model_revision` pinned, `use_liger_kernel: false`, `assistant_message_template: "[/INST]"`, language-model-only `lora_target_modules` regex, `packing: true`, `warmup_steps: 0.05`, realistic `eval_steps`, `max_length: 4096`).
- [ ] Run bounded LoRA SFT on 1× H100 on Modal (< 10 min, < $1). Evaluate the LoRA adapter directly on dev with `eval.py --adapter` and compare against base via `hx eval diff`.
- [ ] Keep checkpoint if dev pass rate improves under the same budget.

## PR5 Bounded Offline GRPO round

- [ ] Probe reward variance on the reserved RL prompts (`k=8` completions per prompt, graded by the isolated PR2a grader). Proceed only if non-degenerate groups (mixed pass/fail) exceed 20%.
- [ ] Files: `hexorcist/rl.py`, `hexorcist/recipes/offline_grpo.yaml`, `hexorcist/tests/test_rl.py`.
- [ ] Run 1 bounded round of Halo Offline GRPO (`scripts/training/grpo/offline.py`, `loss_type: dapo`, deterministic gcc+test binary reward: `1.0` for `PASSED`, `0.0` otherwise). Evaluate on dev via `hx eval diff`; keep only if it beats SFT.

## PR6 Freeze and replay the release eval

- [ ] Merge only the winning LoRA adapter with `scripts/after_training/merge_peft_adapters.py --base_revision ef287ce8b4b5f858eaf679e9d6402265beb8624f`.
- [ ] Pin release data, model revisions, image, seeds, and `finetune.eval_command` in `hexorcist/eval_manifest.json`.
- [ ] Replay base and winning checkpoint on release (3 seeds, documenting deterministic greedy or low-temp sampling explicitly) inside a clean `halo:hopper-1.3.0` container with no keys or installs.

## PR7 Demo and writeup

- [ ] Publish a crisp public writeup + side-by-side `x86-64 asm → Base C (FAIL) vs Hexorcist-3B C (PASS)` showcase on a HuggingFace Space (or Lovable to also enter `lovable` partner track).
- [ ] Include: method, `-O0`–`-O3` before/after chart, reproduction command, `builds_on` credits, `Team lead: @gl00mt1t4n`, and a `Platforms used` table (Modal GPU-minutes & spend).

## PR8 Assemble and publish the submission

- [ ] Upload public merged checkpoint, training/eval datasets (with Halo Competition model/dataset cards), and trufflehog-scrubbed trajectories to Hugging Face.
- [ ] Fill `competition/submission.yaml` and `competition/SUBMISSION.md`, publish the X post linking the writeup, set `final_review: true`, run `hx verify-submission`, and push `work` to `public` well before **Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC)**.
