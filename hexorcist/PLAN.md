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
    P3 --> P4[PR4 LoRA SFT v1]
    P4 --> P5[PR5 Offline GRPO v1]
    P5 --> P5B[PR5b Systems-C data expansion & SFT+GRPO v2]
    P5B --> P6[PR6 Release eval]
    P6 --> P7[PR7 Lovable demo and writeup]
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

- [x] Files: `toolchain.py`, `grader.py`, `tasks.py`, `factory.py`, `eval.py`, `modal_app.py`, `cli.py`, `recipes/sft.yaml`, and tests.
- [x] **Grader isolation**: Compile `harness.c` via stdin (`gcc -x c -`) so the nonce and hidden tests never touch disk as readable text; skip `-save-temps=obj` on harness builds; add `fchmod`, `fchown`, `fchmodat2`, `prlimit64`, `setpriority`, `sched_setaffinity` to the seccomp blocklist; verified in `halo:hopper-1.3.0`.
- [x] **Data hygiene**: Added assembly-level decontamination (exact + normalized instruction sequence) to eliminate the 21 dev / 12 release exact assembly leaks found in v1; stripped unused `#include <assert.h>` and C comments from SFT targets; deduplicated identical assemblies across opt levels in train; skipped `unstable()` when `--patches 0`.
- [x] **Eval & Modal hardening**: Supported `AutoModelForImageTextToText` (Ministral 3) and `AutoModelForCausalLM` (Qwen3) via `AutoConfig`; supported `--adapter` (PEFT) and full checkpoints; passed fixed system prompt and FlashAttention; overlapped CPU grading with GPU generation; unified `modal_app.py` evaluation and live log streaming.
- [x] **Reproducible CLI (`python -m hexorcist` / `hx`)**: `hx data build|export-sft|audit`, `hx estimate`, `hx eval` + `hx eval-diff`, `hx specs`.
- [x] **Typed boundaries**: Replaced untyped `dict[str, Any]` returns in `eval.py` and `factory.py` with typed dataclasses/`TypedDict`s, and added contract tests for `sft.yaml`, ABI scratchpad, Recompile-Guided Best-of-N, and assembly decontamination.

## PR2 Measure the Ministral-3-3B base model

- [x] Full 676-row dev baseline on `mistralai/Ministral-3-3B-Instruct-2512-BF16` (`ef287ce8...`, `SYSTEM_PROMPT`, greedy, `max_new_tokens=1536`, 8 min on H100): **53 / 676 (7.84%)** — `O0` 22/169 (13.02%), `O1` 10/169 (5.92%), `O2` 10/169 (5.92%), `O3` 11/169 (6.51%). HumanEval 14/312 (4.5%), MBPP 39/364 (10.7%). Only 3/676 truncated, 0 empty, mean 228.8 tokens.

## PR3 Build clean decompile SFT + RL training data

- [x] Decontaminated `data/hexorcist/train-v2/` (dropped 13 leaked sources → 0 cross-split source or assembly overlaps), stripped comments and unused `#include <assert.h>`, deduplicated identical opt-level assemblies: **1,922 SFT rows** (`sft-train.jsonl`) + **588 RL holdout rows** (147 sources, `rl-train.jsonl`). Verified `ok: true` via `python -m hexorcist data audit`.

## PR4 Train and measure the LoRA SFT v1 checkpoint

- [x] Trained `hexorcist/recipes/sft.yaml` on 1× H100 (`checkpoint-156`, ~$0.31) and evaluated adapter directly on 676 dev tasks: **171 / 676 (25.30%, +17.46 pp, 3.23× base)** — `O0` 28.40%, `O1` 24.26%, `O2` 24.26%, `O3` 24.26%. HumanEval **58/312 (18.6%, 4.1×)**, MBPP **113/364 (31.0%, 2.9×)**. Paired `eval-diff`: **133 wins vs 15 losses**, 0 truncated, mean 140.6 tokens (−38.5%), `build_failed` down 80% (146 → 29), with 208/396 failing tasks already passing ≥1 check.

## PR5 Bounded Offline GRPO v1

- [x] Built `hexorcist/rl.py`, `hexorcist/recipes/offline_grpo.yaml`, Modal `--job grpo`, and `hexorcist/tests/test_rl.py`.
- [x] Sampled `k=8` completions on 588 held-out RL prompts (4,704 rollouts): **377/588 (64.1%) informative groups**, `pass@1` 32.3%, **`pass@8` 47.6%**, mean reward 0.4072.
- [x] Trained Halo Offline GRPO (`checkpoint-95`) over merged SFT v1 and evaluated on 676 dev tasks: **174 / 676 (25.74%, +17.90 pp, 3.28× base)** — `O0` 27.81%, `O1` 23.67%, **`O2` 26.63% (4.5× base)**, **`O3` 24.85% (3.8× base)**; `build_failed` dropped to **16/676 (97.6% compile rate)**, 0 truncated, 140.5 mean tokens.

## PR5b Production C & Systems-C Expansion + SFT/GRPO v2

- [x] Built `hexorcist/systems_c.py` (8 train families + 5 strictly disjoint held-out showcase families: CRC32, RC4, Stack VM, IEEE-754 union, IPv4/CIDR; 0 rejected, 0 leaks) and `hexorcist/exebench.py`.
- [x] Assembled `data/hexorcist/v2/sft-v2.jsonl` (6,348 rows, LoRA SFT v2: 25.59%, `O0` 34.9%, crashes cut 78→44) and `data/hexorcist/v3/sft-v3.jsonl` (**11,791 100% `gcc -S`-matched rows** from `jordiae/exebench` + MBPP + Systems-C + GRPO passes).
- [x] **Full-FT SFT v3** (`checkpoint-224`, all 3B text weights unlocked): **229 / 676 (33.88%, +26.04 pp, 4.32× base)** — `O0` 39.6%, `O1` 32.5% (5.5×), `O2` 32.5% (5.5×), `O3` 30.8% (4.7×); **HumanEval 83/312 (26.6%, 5.9×)**, **MBPP 146/364 (40.1%)**; 191 wins vs 15 losses vs Base.
- [x] Scaled ExeBench to **7,449 compiled functions → 22,240 `gcc -S` rows** (`sft-v4.jsonl`), trained **Full-FT SFT v4** (4× H100, `checkpoint-410`: **35.21%** Dev `pass@1`, **42.31%** Dev `Best-of-8` with 99.85% compile rate) and **Offline GRPO v4** (34.91% Dev `pass@1`).
- [x] Added deterministic System V AMD64 **`ABI:` scratchpad** (`hexorcist/abi.py`, 22,163/22,240 rows tagged → `sft-v5-abi.jsonl`) and trained winning **Full-FT v5-ABI** (`checkpoint-424`, 4× H100):
  - **Dev `pass@1`**: **249 / 676 (36.83%, 4.70× Base)** — `O0` 43.2%, `O1` 34.3%, `O2` 34.9%, `O3` 34.9%, HumanEval **28.8%** (6.4×), MBPP **43.7%**, crashes 44.
  - **Dev `Best-of-4`** (Recompile-Guided Reranking, zero hidden tests): **273 / 676 (40.38%, 4.14× Base Best-of-4 = 9.76%)** — **217 wins vs 10 losses**, `O0` 51.5%, HumanEval 30.1%, MBPP 49.2%, **99.0% compile rate** (`build_failed` = 7).

## PR6 Freeze and replay the release eval

- [x] Model locked in: Full-FT v5-ABI (`checkpoint-424`, full weights — no LoRA merge needed).
- [x] Official PR6 **Untouched Release Eval (`release.jsonl`, 696 tasks, single-shot `pass@1`, greedy)**:
  - **Base Ministral-3-3B (`ef287ce8`)**: **63 / 696 (9.05%)** — `O0` 14.9%, `O1` 9.2%, `O2` 6.3%, `O3` 5.8%, HumanEval 9.8%, MBPP 8.4%, `build_failed` 138, `crashed` 127.
  - **Hexorcist-3B (`Full-FT v5-ABI`, `checkpoint-424`)**: **204 / 696 (29.31%, 3.24× Base, +20.26 pp)** — **163 wins vs 22 losses**, `O0` 40.2%, `O1` 25.3%, `O2` 25.9% (4.1×), `O3` 25.9% (4.5×), **HumanEval 28.5%** (matches dev 28.8% with zero overfitting), MBPP 30.0%, `build_failed` 52, `crashed` 43 (−66%).
- [ ] Pin public Hugging Face model/dataset IDs, image, and `finetune.eval_command` (`--best-of 1`, ~5 min/run inside 30-min rerun budget) and replay on clean `halo:hopper-1.3.0` container with no keys or installs.

## PR7 Interactive Lovable + Modal Demo and Writeup

- [ ] Add `"lovable"` alongside `"modal"` in `partner_tracks` (triple-track synergy: `ft-mistral` + `modal` + `lovable`).
- [ ] Expose a lightweight `@modal.fastapi_endpoint` serving live `C or x86-64 asm → Base Ministral-3-3B vs Hexorcist-3B` with live compile-and-test verification (~1–2 s/call).
- [ ] Build the public **Lovable** writeup + browser-native interactive playground:
  - **"Crack the Black-Box App"**: 3 accessible interactive widgets (Secret Password Lock, Rigged Score Game, Hidden Message Decoder) where clicking **Decompile with Hexorcist-3B** exposes the hidden C logic live.
  - **"Round-Trip Proof"**: Pick an everyday preset or type C → compile & strip to x86-64 → watch Base Ministral-3-3B fail/crash while Hexorcist-3B recovers working, test-passing C.
  - **Real-World Open-Source Peek & `-O0`→`-O3` Slider**: Side-by-side decompilation of real functions (`curl`, `unqlite`, `mbed-crypto`, `CRC32`, `RC4`) across optimization levels.
  - Full `-O0`–`-O3` & HumanEval/MBPP/Systems-C before/after charts, reproduction command, `builds_on` credits (LLM4Decompile, AutoDecompiler, CoDe-R, `decompile-bench`), `Team lead: @gl00mt1t4n`, and a `Platforms used` table (Modal GPU-minutes & spend, Lovable).

## PR8 Assemble and publish the submission

- [ ] Upload public merged checkpoint, training/eval datasets (with Halo Competition model/dataset cards), and trufflehog-scrubbed trajectories to Hugging Face.
- [ ] Fill `competition/submission.yaml` and `competition/SUBMISSION.md`, publish the X post linking the writeup, set `final_review: true`, run `hx verify-submission`, and push `work` to `public` well before **Dec 13, 11:59 PM PT (Dec 14, 7:59 AM UTC)**.
