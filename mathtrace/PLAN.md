# MathTrace build plan

Frozen 2026-12-03; v1 redesigned 2026-12-04 (section 2). Numbers live in `config.py` and `recipes/*.yaml`; rules that code can check live in `tests/`.
Sections marked *spec* are deleted once the code and its tests exist: then the code is the spec.

Check everything: `uv run --directory mathtrace pytest && uv run --directory mathtrace ruff check .`

## 1. What ships (v1, Dec 10 22:59 UTC)

| Artifact | Where |
|---|---|
| Qwen3-4B-Instruct-2507, LoRA SFT then offline GRPO rounds, merged | HF `gl00mt1t4n/mathtrace-qwen3-4b` |
| SFT pairs; GRPO rounds (prompt, completions, rewards); eval sets | HF `gl00mt1t4n/mathtrace-{sft,grpo,eval}` |
| Score vs k curves and AUC against search and frontier baselines | write-up |
| Write-up + demo (k slider, Desmos view), static, no sign-in | HF Space `gl00mt1t4n/mathtrace` |
| Agent trajectories, secrets scrubbed | HF `gl00mt1t4n/mathtrace-trajectories` |

Track `ft-hf`. Partner tracks: `modal`, `openrouter`, `nebius` (+ `lovable` only if the demo moves there).
v1 (user decision, Dec 4): curve-only line art at 384 wide; every line a Desmos equation (section 2). Budget: `Lang.k_max` = 128 by default, a knob not a cap; SFT rows are ~80% K=128 and ~20% K in {64, 192} so the model reads the budget from the prompt header and K can rise later with a data rebuild. Greyscale is hatching density (light: none, mid: sparse, dark: dense), choice pending the shading sheet (section 5, G3). Later, only if time: face-landmark weighting of the detail score (section 5), colour, animation.

## 2. Architecture

```mermaid
flowchart LR
  F[film frame] --> T[(target: dark areas, outlines, ink lines)]
  T --> S[search: fit then pick] --> D[SFT answers, importance-ordered]
  T --> P[prompt, format open] --> M[model] --> X[lines] --> L[Program.parse] --> R[render] --> SC[score] --> W[reward]
  T --> SC
```

Language: `y`/`x` lines are the polynomial through 2–4 integer points over their domain; `ellipse X Y RX RY` is an outline. Black ink on white, no tones, no widths; fills are spaced hatching. Score: tone (dark areas, 8 px cells), outline and detail soft F-scores (full credit within 1.5 px, none beyond 6), per-line precision, per-feature detail recall; 0 when over budget or cut off.

Why (measured on a Saitama frame and 6 val frames, Dec 4): polygon fills looked vague; curves at k=16 read as a caricature and at 525 lines as a pen illustration (score 0.966). Search fell from 15–32 s to ~2 s per frame for 128 lines. Frontier LLMs given exact traced outlines just copy them (Gemini-4-neon effort=low 0.916 vs greedy 0.886 on the old task, $3.34), so the prompt format decides whether the task is hard: exact traced lines or a lossy grid, still open.

| Module | Holds | Imports | Runs in |
|---|---|---|---|
| `config.py` | knob dataclasses | stdlib | everywhere |
| `lang.py` | `Canvas`; curve and ellipse lines; `Program.parse`, `.text`, `.render`; `desmos(line)` | numpy | Halo image |
| `reward.py` | `score(masks, target)`; `reward(text, target, k, finished=)` | numpy | Halo image |
| `image.py` | `targets(bgr)`: dark areas, outlines, thinned ink lines, traced paths | opencv | data build |
| `data.py` | film download, interval frames, bar crop, dHash dedup (`python -m mathtrace.data`); `targets(split)` | opencv | local |
| `search.py` | `draw(target, k)`: fitted candidates, lazy-greedy pick; every prefix is the answer at that budget | numpy | local |
| `evaluate.py` | generation → score over the k grid → AUC with bootstrap CI; `python -m mathtrace.evaluate` is the judged `eval_command` | numpy, transformers, peft | Halo image |
| `rounds.py` | one GRPO round: sample (vLLM) → reward → `round.jsonl` → offline GRPO → merge | | Modal |
| `modal_app.py` | images from `config.TRAIN_IMAGE` / `SAMPLE_IMAGE`, volume, GPU functions | modal | Modal |
| `recipes/` | `sft.yaml`, `grpo.yaml` (Halo configs, submitted as `finetune.recipe`) | | Halo |

Design rules:

- The judged eval reruns in the public Halo image with nothing installed: numpy 2.4.6, transformers, peft; no OpenCV, no vLLM. Core modules (`lang`, `reward`, `evaluate`, `search`) use only those; a test imports them with `cv2` blocked. Eval prompts and targets are precomputed and published.
- Rendering in numpy: a line inks every pixel a densely sampled point of it falls in; distances for the score are exact up to the 6 px tolerance, so no OpenCV is needed to score.
- Sampling uses Halo's own vLLM image (`vllm-0.32.0-1.3.0`): about 5× faster than transformers for 4k-token outputs.
- Rounds chain by merging: round r trains a fresh LoRA on round r-1's merged weights (`scripts/after_training/merge_peft_adapters.py`).
- Our code has its own environment (`mathtrace/pyproject.toml`): Halo's does not build without `nvcc`.
- Lint: Halo's ruff rules plus typed public functions (`ANN`) and performance checks (`PERF`).

## 3. Contracts

Program grammar and metric live in the docstrings of `lang.py`, `reward.score` and `evaluate.auc`; the code is the spec. The prompt and the model's system spec land with the SFT set once the prompt format is chosen. Model evals also report valid-line rate, lines used / K and output tokens.

## 4. Knobs

- Values live only in `config.py` (pipeline) and `recipes/*.yaml` (Halo training).
- Relations between knobs are tests (`tests/test_config.py`): the generation cap covers the longest valid program, SFT `max_length` covers the longest row, the angle steps cover a half turn, the k grid is log-spaced, films never share splits.
- A knob changes only through a gate below or a measured pilot, and the commit names the measurement.

## 5. Gates (pre-registered; thresholds in `config.Gates`)

| Gate | When | Measure | Decision |
|---|---|---|---|
| G0 superellipse (done Dec 4) | D2, before training | GreedySearch AUC on 64 val_real frames, with and without `super` | gain −0.0046, 95% CI [−0.0071, −0.0022], negative at every k: `super` dropped. Rerun: `git show bf0e1d2a:mathtrace/gates.py`. Caveat: at fixed compute `super` took a third of the candidates |
| G1 SFT ready | after SFT | valid-output rate; share of 8-sample groups whose rewards differ | GRPO only if ≥ `sft_valid_rate` and ≥ `sft_live_groups`; else more SFT data or steps |
| G2 round | after each GRPO round | mean val_real score at K = 128 (scores of the first 16/32/64 lines reported beside it) | continue while the gain ≥ `round_min_gain`; stop after `round_patience` misses; ship the best round |
| G3 greyscale | before the SFT set | shading sheet: Saitama + 3 val frames, one dark level vs 3 tones vs 3 tones with cross-hatched darks | user picks by eye |
| G4 prompt (decided Dec 4) | before the SFT set | user chose exact traced lines (dark-area outlines and ink lines as point lists, simplified to fit) | input budget set from the measured prompt size on every val frame |
| G5 feature weighting (later) | after G2, only if time | a misplaced eye or mouth costs < 0.01 today (calibration, Dec 4) | add face-landmark weighting to the detail score |

Reward-hacking watch every round: render the 10 best outputs per k and look; count lines that leave no visible pixel.

## 6. Schedule

| Day | Work | Exit check |
|---|---|---|
| D1 Dec 3–4 | env, knobs, checks, `lang` + `reward` with tests, `modal_app` reads config (done); smoke run (user) | tests green; perf budgets met; smoke SFT exits 0 |
| D2 Dec 4 | `image`, `search`, `evaluate` core, films and splits (done) | G0 (done, section 5); agent-text ablation (section 9) |
| D3 Dec 5 | v1 language, targets, score, search with tests (done); G3; K as a knob, G2 at K=128; prompt builder and system spec; build every SFT row and the val/test targets | tests green; every prompt fits the input budget; every row fits SFT `max_length` |
| D4 Dec 6 | smoke run (user); SFT pilot (throughput decides how many rows train) → full SFT → merge | G1 |
| D5–6 Dec 7–8 | GRPO rounds | G2 |
| D7 Dec 9 | test-set eval with the judged command; demo Space; write-up; publish; trajectories | section 10 |
| D8 Dec 10 | buffer; final push by 20:00 UTC | public fork equals private `work` |

## 7. Tests (land with each module; deterministic, seeded)

| Module | Must fail when | Perf budget |
|---|---|---|
| lang | text round trip breaks; malformed or off-canvas lines pass or go uncounted; the Desmos export disagrees with the render at probe points | inside the reward budget |
| reward | a complete drawing does not beat an empty one by far; 1 px jitter costs as much as 3 px; junk on light areas does not lower the score; cut-off or over-budget output scores above 0 | 4096 rewards ≤ 30 s on one core |
| image | targets are not deterministic | |
| data | a frame appears in two splits (dHash); a license is outside `LICENSES`; an SFT row exceeds `max_length` | |
| search | a prefix is invalid or scores below a shorter one | 128 lines at 384 wide ≤ 3 s |
| evaluate | a core import needs `cv2`; AUC differs from a hand-computed toy set | judged command ≤ 20 min per model on one H100 |

## 8. Data, licensing, compute

- SFT: search drawings of every train frame (1529), each cut at its K from the importance order; built in full because building is free, then the SFT pilot's measured tokens/s decides how many rows train, with ~50 held out for validation loss. Mirrored frames double the rows if more are needed. The synthetic-scene plan is dropped, so Nebius has no job unless a new one earns its place.
- GRPO prompts: `Grpo.rounds × prompts_per_round` train frames at K = 128; train holds 1529 frames, so later rounds reuse frames. AI-generated stills are out: the OpenAI credits are Codex-only and cannot call the image API.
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
