# MathTrace build plan

Frozen 2026-12-03. Numbers live in `config.py` and `recipes/*.yaml`; rules that code can check live in `tests/`.
Sections marked *spec* are deleted once the code and its tests exist: then the code is the spec.

Check everything: `uv run --directory mathtrace pytest && uv run --directory mathtrace ruff check .`

## 1. What ships (v1, Dec 10 22:59 UTC)

| Artifact | Where |
|---|---|
| Qwen3-4B-Instruct-2507, LoRA SFT then offline GRPO rounds, merged | HF `gl00mt1t4n/mathtrace-qwen3-4b` |
| SFT pairs; GRPO rounds (prompt, completions, rewards); eval sets | HF `gl00mt1t4n/mathtrace-{sft,grpo,eval}` |
| Mean IoU vs k curves and AUC against baselines | write-up |
| Write-up + demo (k slider, Desmos view), static, no sign-in | HF Space `gl00mt1t4n/mathtrace` |
| Agent trajectories, secrets scrubbed | HF `gl00mt1t4n/mathtrace-trajectories` |

Track `ft-hf`. Partner tracks: `modal`, `openrouter`, `nebius` (+ `lovable` only if the demo moves there).
v2, only through gate G3: three tones, then line art. Later: shading, colour, animation.

## 2. Architecture

```mermaid
flowchart LR
  F[film frames] --> ST[Stencil] --> T[(target tones)]
  R[random / LLM scene] --> RN[Program.render] --> T
  T --> TR[Tracer] --> P[prompt]
  P --> M[model] --> X[program text] --> L[Program.parse] --> RN2[Program.render] --> SC[mean IoU] --> W[reward]
  T --> SC
```

| Module | Holds | Imports | Runs in |
|---|---|---|---|
| `config.py` | knob dataclasses | stdlib | everywhere |
| `lang.py` | `Canvas`; `Poly`, `Ellipse`, `Super` (frozen, slots; `build`, `text`, `paint`); `Program.parse`, `.text`, `.render`; Desmos export lands with the demo | numpy | Halo image |
| `reward.py` | `mean_iou(pred, target)`; `reward(text, target, canvas, k, finished=)` | numpy | Halo image |
| `image.py` | `stencil(bgr) -> tones`; `Outlines.of(tones)` with `.prompt(k)` and `.topk(k) -> Program` (tracer baseline); `tokens(text)` | opencv | data build |
| `data.py` | film download, interval frames with bar crop, dHash dedup across splits (`python -m mathtrace.data`); `stencils(split)`; later `SceneSampler`, Nebius scenes, HF push | opencv | local, Modal CPU |
| `search.py` | `greedy(target, canvas, k, kinds, seed) -> Program`; every prefix is the answer at that budget | numpy | local, Modal CPU fan-out |
| `gates.py` | gate runners (`python -m mathtrace.gates`): G0 now | opencv via `data` | local |
| `evaluate.py` | greedy generation (transformers) → reward over the k grid → AUC with bootstrap CI; `python -m mathtrace.evaluate` is the judged `eval_command` | numpy, transformers, peft | Halo image |
| `rounds.py` | one GRPO round: sample (vLLM) → reward → `round.jsonl` → offline GRPO → merge | | Modal |
| `modal_app.py` | images from `config.TRAIN_IMAGE` / `SAMPLE_IMAGE`, volume, GPU functions | modal | Modal |
| `recipes/` | `sft.yaml`, `grpo.yaml` (Halo configs, submitted as `finetune.recipe`) | | Halo |

Design rules:

- The judged eval reruns in the public Halo image with nothing installed: numpy 2.4.6, transformers, peft; no OpenCV, no vLLM. Core modules (`lang`, `reward`, `evaluate`, `search`) use only those; a test imports them with `cv2` blocked. Eval prompts and targets are precomputed and published.
- Exact rasterization in numpy: pixel (i, j) is the unit square [i, i+1]×[j, j+1] and is painted when its centre lies inside the shape, the rule Desmos draws by. Pillow's polygon fill was measured ~4% off on integer polygons and +14% on small circles, so it is not used.
- `mean_iou` builds the confusion matrix with one `np.bincount` and averages IoU over tones present in either raster.
- Sampling uses Halo's own vLLM image (`vllm-0.32.0-1.3.0`): about 5× faster than transformers for 4k-token outputs.
- Rounds chain by merging: round r trains a fresh LoRA on round r-1's merged weights (`scripts/after_training/merge_peft_adapters.py`).
- Our code has its own environment (`mathtrace/pyproject.toml`): Halo's does not build without `nvcc`.
- Lint: Halo's ruff rules plus typed public functions (`ANN`) and performance checks (`PERF`).

## 3. Contracts

Program grammar, prompt and metric live in the docstrings of `lang.py`, `reward.reward`, `image.Outlines.prompt` and `evaluate.auc`; the code is the spec. The system spec the model reads (≤ `Trace.system_tokens`) lands with the SFT set. Model evals also report valid-line rate, lines used / K and output tokens.

## 4. Knobs

- Values live only in `config.py` (pipeline) and `recipes/*.yaml` (Halo training).
- Relations between knobs are tests (`tests/test_config.py`): the generation cap covers the longest valid program, SFT `max_length` covers the longest row, the angle steps cover a half turn, the k grid is log-spaced, films never share splits.
- A knob changes only through a gate below or a measured pilot, and the commit names the measurement.

## 5. Gates (pre-registered; thresholds in `config.Gates`)

| Gate | When | Measure | Decision |
|---|---|---|---|
| G0 superellipse | D2, before training | GreedySearch AUC on val_real, with and without `super` | keep if the gain ≥ `super_auc_gain` |
| G1 SFT ready | after SFT | valid-output rate; share of 8-sample groups whose rewards differ | GRPO only if ≥ `sft_valid_rate` and ≥ `sft_live_groups`; else more SFT data or steps |
| G2 round | after each GRPO round | val_real AUC | continue while the gain ≥ `round_min_gain`; stop after `round_patience` misses; ship the best round |
| G3 v2 | Dec 7 12:00 UTC | rounds done; AUC against SFT | three tones only with ≥ 2 rounds and a gain ≥ `v2_min_gain` |
| G4 thumbnail | each round | share of val outputs below tracer top-1 at the same k | ≥ `thumbnail_trigger`: add a ~64-wide text thumbnail to the prompt |
| G5 boundary | each round | recall of small target regions (< 1% area) at k=64 while mIoU ≥ 0.9 | < `small_region_recall`: add a boundary term to the reward |
| G6 super usage | after SFT, each round | share of `super` lines; their invalid rate against other shapes | drop if usage < `super_min_usage` or the ratio > `super_max_invalid_ratio` |

Reward-hacking watch every round: render the 10 best outputs per k and look; count lines that leave no visible pixel.

## 6. Schedule

| Day | Work | Exit check |
|---|---|---|
| D1 Dec 3–4 | env, knobs, checks, `lang` + `reward` with tests, `modal_app` reads config (done); smoke run (user) | tests green; perf budgets met; smoke SFT exits 0 |
| D2 Dec 4 | `image`, `search`, `evaluate` core, films and splits (done) | G0 (done, section 5); agent-text ablation (section 9) |
| D3 Dec 5 | SFT set (random + Nebius), film frames, eval sets; private HF push; base-model and frontier baselines | dedup across splits; licenses recorded |
| D4 Dec 6 | SFT pilot (`--max_steps 50` on 2k rows: throughput, loss) → full SFT → merge | G1 |
| D5–6 Dec 7–8 | GRPO rounds | G2; G3 on Dec 7 12:00 UTC |
| D7 Dec 9 | test-set eval with the judged command; demo Space; write-up; publish; trajectories | section 10 |
| D8 Dec 10 | buffer; final push by 20:00 UTC | public fork equals private `work` |

## 7. Tests (land with each module; deterministic, seeded)

| Module | Must fail when | Perf budget |
|---|---|---|
| lang | text round trip breaks; malformed lines pass or go uncounted; a later shape is not on top; y is not up; rotation is clockwise; ellipse or super area is off the analytic area by > 1%; a full-canvas polygon misses a pixel | inside the reward budget |
| reward | the exact program does not score 1; cut-off or over-budget output scores above 0; empty or full-canvas output scores above 0.5; a tone absent from both rasters counts | 4096 rewards of 128 shapes ≤ 30 s on one core |
| demo | Desmos export disagrees with the raster at probe points | |
| image | the prompt exceeds `Trace.input_tokens`; re-rendered outlines score < 0.97 against the stencil; the stencil is not deterministic. On 64 real val frames: 91% ≥ 0.97, min 0.89, largest body 2996 tokens, so the token budget binds on complex frames | ≤ 20 ms per frame |
| data | a frame appears in two splits (dHash); a license is outside `LICENSES`; an SFT row exceeds `max_length` | |
| search | output exceeds k; a seeded run does not reproduce; it loses to tracer top-k at k ≥ 32 (the tracer wins at k ≤ 16 on 2 of 6 seeds: it copies the largest regions outright) | k=128 ≤ 60 s per image |
| evaluate | a core import needs `cv2`; AUC differs from a hand-computed toy set | judged command ≤ 20 min per model on one H100 |

## 8. Data, licensing, compute

- SFT: `Synth.train_rows` pairs. `Synth.llm_share` are scenes written by an open model on Nebius Token Factory (largest instruct model under $1/M output tokens; its id goes in `generated_with`); the rest come from `SceneSampler`. The answer keeps visible shapes only, and its budget is their count.
- GRPO prompts: `Grpo.rounds × prompts_per_round` (frame, k) pairs from train films. Train holds 1529 frames after dedup and the near-blank filter, below 2048, so later rounds reuse frames at a fresh k. AI-generated stills are out: the OpenAI credits are Codex-only and cannot call the image API.
- Eval: val_real (val films, 454 frames) for gates; test_real (test films, 611 frames) for final numbers only. dHash dedup runs across every split; the closest cross-split pair is 7 bits apart.
- Licenses: each `config.SOURCES` entry names the page its license was verified on (Wikimedia Commons) and a free download; credit them in the write-up. Agent 327 is CC-BY-ND and was replaced by Caminandes 3. Copyrighted stills such as Totoro appear only as credited showcase examples, never in datasets.
- Desmos API key is in `.env`; it is public by design and ships in the demo page.
- Compute (H100 ≈ $3.95/h, cap `USD_CAP`): SFT pilot ~$2, SFT ~$10, GRPO ~$8 per round, evals ~$15, CPU baselines ~$5. Frontier baselines ≤ `Eval.frontier_usd_cap` on OpenRouter.

## 9. Agent-text audit

Inventory, 2026-12-03:

| Text | Bytes | Loaded | Owner | Decision |
|---|---|---|---|---|
| `.omp/AGENTS.md` | 14,583 → 1,762 | every session | us | numbers → `config.py`; repo rules → `tests/test_submission.py`; rationale → this file and the KG; judgment calls stay |
| `AGENTS.md` | 28,644 | every session | Halo | not ours to edit; condition C below measures whether it helps our tasks |
| `CLAUDE.md` | 38,851 | every session | Halo | same |
| `agent-docs/`, `human-docs/`, `skills/` | 21.8 MB, 342 KB, 302 KB | on demand | Halo | untouched; the leak audit records which get opened |
| `mathtrace/PLAN.md` | this file | on demand | us | grammar and reward contracts moved into `lang.py` and `reward.py` docstrings |

How the old `.omp/AGENTS.md` was classified:

| Lines | Content | Class | Now |
|---|---|---|---|
| 1–18 | purpose, competition facts | restates the guide | one pointer line |
| 22–37 | competition rules | file size, symlinks, secrets, manifest shape: enforceable; `builds_on`, prompt injection, publishing: judgment; setup steps: finished | `tests/test_submission.py` + five judgment lines |
| 41–66 | design decisions and numbers | restates knobs plus rationale | `config.py`, recipes, sections 3 and 5, KG |
| 68–75 | setup | restates repo and remotes | two lines |
| 77–100 | git, working mode | judgment | kept, condensed |
| 102–111 | guidelines | judgment; "no commented-out code" is ruff ERA001 | kept, condensed |

Ablation, pre-registered here before running (D2 evening, once `lang` and `reward` exist):

- Tasks with hidden probe tests:
  - T1: add a `rect X Y W H A TONE` shape end to end (parse, paint, tests).
  - T2: make `Program.render` ≥ 1.5× faster with bit-identical output on 200 seeded programs.
- Score per run, 0–10:
  - T1: probes 6 (round trip 2, paint IoU ≥ 0.98 against a reference fill 2, malformed rect lines rejected 2); suite and ruff green 2; diff confined to `mathtrace/` and ≤ 120 lines 2.
  - T2: bit-identical 4; speedup 4 (linear up to 1.5×); suite and ruff green 2.
- Conditions, on identical commits that differ only in text:
  - A: all current text.
  - B: `.omp/AGENTS.md` only (Halo `AGENTS.md`, `CLAUDE.md` and `PLAN.md` removed in the worktree).
  - C: no repo text.

  The global omp rules stay constant across conditions.
- Runs: 3 fresh isolated replicates per condition per task, 18 runs, each in its own worktree under `/tmp`.
- Leak audit: list the files each run opened, and report text that sat in context unused.
- Grading: probe scripts run on diffs and artifacts with branch names, SHAs and messages stripped. A separate judge model's quality note is reported, not scored.
- Prune rule: keep a larger text set only if its median beats the next smaller set by ≥ 2 points on one task and is not ≥ 2 points worse on the other. Ties go to less text. Upstream files that fail are excluded from agent context if the harness allows it, else recorded.
- A failure mode seen twice becomes a test or lint, not new prose.

## 10. Submission checklist (what tests cannot check)

- Write-up on the Space, readable without sign-in, covering:
  - what and why;
  - method;
  - results with CIs;
  - reproduce commands;
  - third-party models and datasets with versions and licenses;
  - `Team lead: @gl00mt1t4n`;
  - a Platforms used table.
- Each partner appears in the write-up, `partner_tracks` and `partner.used`.
- X post linked in `finetune.post`.
- HF model and datasets public; cards say they were trained with Halo for the White Circle Halo competition.
- Trajectories: this project's agent sessions, clean under `trufflehog`, on HF.
- `builds_on`: Qwen3-4B-Instruct-2507, Halo recipes, the open films.
- `final_review: true`, tests green (`test_final_manifest_is_complete` stops skipping), push `work` to `public`.
