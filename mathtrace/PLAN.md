# MathTrace plan: text to Desmos

Written 2026-12-04, replacing the image plan (`git show 15c9c920:mathtrace/PLAN.md`). Execution starts on the user's go.
Numbers live in `config.py` and `recipes/*.yaml`. Section 4 lists the knobs this plan adds; each row moves into `config.py` with its PR and leaves this file.

Check everything: `uv run --directory mathtrace pytest && uv run --directory mathtrace ruff check .`

## 1. What changes

Qwen3-4B-Instruct-2507 learns to draw a typed subject ("a pelican riding a bicycle") as Desmos equations in the `lang.py` grammar, unchanged. Training is SFT on judge-filtered teacher drawings, then offline GRPO rounds rewarded by a vision-model judge of the rendered drawing. A different, open classifier scores the judged eval, so organizers rerun it without keys.

```mermaid
flowchart LR
  C[QuickDraw categories] --> P[prompts] --> T[teacher LLM, Nebius] --> R[render] --> J[VLM judge, Nebius] --> S[best of N: SFT rows]
  S --> F[Halo SFT, Modal] --> Q[Qwen3-4B] --> G[8 samples per prompt, vLLM] --> R2[render] --> J2[VLM judge] --> O[Halo offline GRPO] --> Q
  Q --> E[eval: CLIP 345-way + text guard, held-out categories]
```

PRs land as commits on `work` (repo rule), in this order:

| PR | Change | Depends on | Review-gated |
|---|---|---|---|
| PR1 prune | delete the image pipeline | none | no |
| PR2 prompts | categories, splits, system spec, prompt rows | PR1 | no |
| PR3 judge | render to PNG, Nebius VLM rubric score, reward | PR2 | yes: judge must match the user's eye |
| PR4 score | open-classifier eval, `python -m mathtrace.evaluate` | PR2 | no |
| PR5 teacher | Nebius teacher, best of N, SFT rows; pilot is the kill gate | PR2, PR3 | yes: spend and kill gate |
| PR6 sft | dataset, recipe, Modal SFT, base and SFT eval | PR4, PR5 | no |
| PR7 rounds | offline GRPO rounds | PR3, PR4, PR6 | no |
| PR8 demo | Modal endpoint, Lovable app | PR6 | yes: UI |
| PR9 ship | write-up, cards, manifest, trajectories, public push | PR7, PR8 | yes: final review |

PR3 and PR4 are independent once PR2 lands. PR8 runs beside PR7, serving the SFT model until the best round replaces it.

## 2. Settled by prototype (Dec 4, throwaway scratch at `/tmp/mt-proto`)

| Question | Evidence | Decision |
|---|---|---|
| Grammar enough for drawn subjects? | Six one-shot drawings written as raw grammar text with no render feedback (fish, pelican on bicycle, house, cat, sailboat, runner): 12 to 25 lines, 0 invalid. CLIP ViT-L/14 ranks the true label first among 351 labels (QuickDraw's 345 plus ours) on all six, p 0.86 to 0.99. Sheet: `/tmp/mt-proto/teacher.png` | keep `lang.py` unchanged; no fills, colour or rotation |
| Equation budget and output length | 18.5 tokens per line on Qwen's tokenizer; the six drawings use 218 to 426 tokens; the system spec is 274 tokens | `k_max` falls to 64 lines; completion cap from `Lang.max_new_tokens(64)`, a quarter of today's |
| Base model validity and headroom | Base Qwen3-4B-Instruct-2507 (Q4_K_M GGUF on CPU, temperature 1.0, same spec, 12 samples): 81% of lines valid, 7 to 13 lines per drawing, every render unrecognizable, true label ranked 73 to 288 of 351, p ≤ 0.003. Sheet: `/tmp/mt-proto/base0.png` | SFT before GRPO: base groups have no reward spread. Headroom is large |
| Open classifier as judged eval | Among 40 labels both CLIP-L and SigLIP2-base saturate on good drawings (p ≥ 0.99). Among 351 labels a drawing with half its lines dropped falls to p 0.001 to 0.81, while complete ones stay high | eval metric is the mean true-label probability among all 345 categories, not top-1 among few |
| Text hacking | The word FISH drawn in strokes scores p 0.974 for "fish" among 351 labels (CLIP-L). A two-way query, drawing vs "the word X in capital letters", gives 0.89 to 1.0 on three words alone and ≤ 0.04 on all six drawings, but ≤ 0.20 on a drawing with a small label beside it | eval zeroes a render when the guard fires; the training judge zeroes any letters; the training reward never uses CLIP. Labels on a drawing stay a known hole, checked by the per-round audit |
| Vision judge on Nebius | The public catalog lists image-input models: Nemotron 3.5 Super VL, DeepSeek V4.1 Flash, Kimi-K3.1-Pro, Inkling-2-Small, MiniMax-M3.1-Flash, Muse Spark Open, GLM-5.2, Gemma-3-27b-it | judge candidates chosen in PR3; the key's access is unproven (section 7) |

Prior art to credit: RLRF (Rodriguez et al., NeurIPS 2025) trains text-to-SVG with CLIP and VLM-judge rewards and reports text-in-image reward hacking. Our angle is Desmos equations under a line budget, a 4B text-only policy, and Halo offline GRPO.

## 3. PRs

Status Dec 5: PR1 to PR5 landed. Kill gate passed, at the threshold. Outcomes:

- PR2: 1120 train prompts, 25 val, 40 test; the longest prompt is 299 Qwen tokens. The Desmos paste is not done yet.
- PR3: on the 21-render calibration set, DeepSeek-V4.1-Flash scored every teacher drawing 8, base samples 0 to 6 and words 0, which beats Gemma-3-27b (scribbles up to 6, level with teacher) and Nemotron-3.5-VL (empty replies). Spend was under $0.10. Throughput at 4096 renders is unmeasured. Scores saturate at 8 on good drawings, so G1 must confirm the reward still spreads within groups.
- PR4: on CPU the fixture drawings score 0.80 for the four teacher drawings with a category and 0.0009 for base; the words are zeroed.
- PR5 pilot, 25 prompts × 4 drawings × 2 teachers, $1.03: 20 of 25 prompts keep a drawing (gate 0.8). DeepSeek-V4.1-Flash keeps all 20 alone, and GLM-5.3-Flash adds none, so it is dropped. 34% of DeepSeek replies hit the 8192-token cap while reasoning. Rerun with `reasoning_effort: low` ($0.44): 22 of 25 kept, 11% cut off, mean score 5.85 against 4.9, so low is the default. By eye, about 18 of the 20 first-run kept drawings deserve the score, and the hot air balloon reads as a bottle. Sheet: `/tmp/teacher_pilot.png`. The full run at low effort is about $22 for 1120 prompts, under the $25 cap, and waits for the user's spend go.

### PR1 prune

- [x] Depends on: none.
- [x] Files: delete `image.py`, `contour.py`, `contour_eval.py`, `search.py`, `data.py`, `pilot.py`, `reward.py`, `evaluate.py` and `tests/{conftest,test_image,test_contour,test_contour_eval,test_search,test_data,test_pilot,test_reward,test_evaluate}.py`; edit `config.py` (drop `Stencil`, `Score`, `Trace`, `Frames`, `Source`, `LICENSES`, `SOURCES`, `Search`, `Eval`), `tests/test_config.py`, `pyproject.toml` and `uv.lock` (drop OpenCV). The local `test-run.py` goes too.
- [x] Change: only `lang.py`, `tokens.py`, `modal_app.py`, `config.Lang`, `config.Grpo`, `config.Gates`, the recipes and `tests/{test_lang,test_config,test_submission}.py` remain.
- [x] Result: `git grep -E "mathtrace\.(image|search|data|reward|contour)"` returns nothing.
- [x] Unit: suite and ruff green.
- [x] Live: the fish from `/tmp/mt-proto/drawings.py` renders bit-identically before and after the prune.
- [x] Perf: n/a, `lang.py` is untouched.

### PR2 prompts

- [x] Depends on: PR1.
- [x] Files: `prompts.py`, `categories.txt` (QuickDraw's 345, CC-BY 4.0), `config.py` (`Prompts`, `Lang.k_max`), `tests/test_prompts.py`, `tests/test_config.py`.
- [x] Change: seeded split of whole categories into train, val and test; prompt rows of the system spec (the prototype spec at `/tmp/mt-proto/base_test.py`, budget from `LANG.k_max`) plus `Draw {subject}.`; train subjects are each category plain and with a few modifiers.
- [x] Result: `python -m mathtrace.prompts` prints split sizes and five sample prompts.
- [x] Unit: splits are disjoint and cover every category; the spec's example parses with 0 invalid lines; the longest prompt fits `grpo.yaml` `max_prompt_length` (in `test_config.py`).
- [ ] Live: paste the spec example's `desmos()` export into Desmos and see the smiley.
- [x] Perf: n/a.

### PR3 judge

- [x] Depends on: PR2.
- [x] Files: `judge.py`, `config.py` (`Judge`), `tests/test_judge.py`.
- [x] Change: `png(text)` renders with ink grown 1 px, as in the prototype. `score(subject, text)` asks a Nebius vision model, via the OpenAI-compatible API, for a 0 to 10 recognizability score as JSON. Any letters or digits score 0. Results are cached by hash of model, prompt and text. `reward(subject, text, finished)` is 0 when the output is cut off, over budget or has an invalid line, and score / 10 otherwise. A failed call raises; it never becomes a reward of 0.
- [x] Result: `python -m mathtrace.judge SHEET` scores a folder of drawings and writes a contact sheet with scores.
- [x] Unit: over-budget, cut-off and invalid outputs return 0 without a call; malformed judge JSON raises; the cache hits on identical input.
- [x] Live (user runs, about $0.05): the 21-render calibration set (six proxy-teacher drawings, twelve base samples, three words alone). Pass when every teacher drawing outscores every base sample, every word scores 0, and the user agrees with the judge on at least 16 of 20 shown renders. Pick the cheapest candidate that passes.
- [ ] Perf: renders judged per minute at `Judge.concurrency`; fails when 4096 renders, one GRPO round, take over 15 minutes.

### PR4 score

- [x] Depends on: PR2.
- [x] Files: `evaluate.py`, `config.py` (`Eval`), `tests/test_evaluate.py`, `tests/fixtures/drawings.json` (the prototype's teacher, base and word drawings).
- [x] Change: CLIP ViT-L/14 at a pinned revision classifies each render among the 345 categories. The metric is the mean true-label probability over test categories, with top-1, top-5, valid-line rate, lines used and guard hits reported beside it. The guard zeroes a render. Paired bootstrap CI for gains. `python -m mathtrace.evaluate --model PATH` generates with transformers and peft (no vLLM in the Halo image) and scores; `--drawings FILE` scores API outputs (teacher, frontier) with the same code.
- [x] Result: one JSON per model with the metric and its CI.
- [x] Unit: fixtures reproduce the prototype ordering (teacher mean p ≥ 0.8, base ≤ 0.05, words zeroed); the bootstrap matches a hand-computed toy set. The CLIP test is marked `clip` and skipped when torch is missing, so the pre-commit hook stays numpy-only.
- [x] Live: `python -m mathtrace.evaluate --drawings tests/fixtures/drawings.json` on CPU prints the prototype numbers.
- [ ] Perf: judged command per model on one H100; fails above 20 minutes.

### PR5 teacher (kill gate)

- [x] Depends on: PR2, PR3.
- [x] Files: `teacher.py`, `config.py` (`Teacher`), `tests/test_teacher.py`.
- [x] Change: a Nebius text model writes `Teacher.n` drawings per train prompt with the system spec. Each is rendered and judged, and the best one at or above `Teacher.keep` becomes an SFT `messages` row, length-checked with `tokens.py`.
- [x] Result: `sft_rows.jsonl` plus a kept-rate and cost report.
- [x] Unit: rows round-trip through the Qwen chat template; rejected drawings never become rows.
- [x] Live, the pilot (user approves about $1 to $2): 50 train prompts × 4 drawings, two teacher candidates from the Nebius list. Kill gate: at least `Gates.teacher_kept` of prompts keep a drawing, and the user agrees with the judge on 20 renders. A fail switches to the fallback (section 6).
- [ ] Perf: dollars per kept drawing; fails when the full set would exceed `Teacher.usd_cap`.

### PR6 sft

- [ ] Depends on: PR4, PR5.
- [ ] Files: `recipes/sft.yaml`, `modal_app.py`, `tests/test_config.py`.
- [ ] Change: full teacher run over train prompts; publish `gl00mt1t4n/mathtrace-sft` (user); SFT on Modal (user); merge; eval base and SFT on val categories.
- [ ] Result: merged SFT model on the volume; eval JSONs for base and SFT.
- [ ] Unit: `max_length` covers the longest row (`test_config.py`).
- [ ] Live, gate G1: valid-line rate ≥ `Gates.sft_valid_rate` and, on 64 val prompts with 8 samples each, the share of groups whose judge scores differ ≥ `Gates.sft_live_groups`. Else more rows or steps.
- [ ] Perf: SFT tokens per second from the pilot; fails when the full set needs more than `Teacher.sft_hours` of H100.

### PR7 rounds

- [ ] Depends on: PR3, PR4, PR6.
- [ ] Files: `rounds.py`, `recipes/grpo.yaml`, `modal_app.py`, `config.py` (`Grpo`).
- [ ] Change: each round samples `Grpo.group` completions per prompt with Halo's vLLM image, scores them with `judge.reward`, writes `round.jsonl`, runs Halo offline GRPO on a fresh LoRA, then merges. `max_completion_length` comes from `LANG.max_new_tokens(LANG.k_max)`.
- [ ] Result: one merged model and one eval JSON per round.
- [ ] Unit: round rows match Halo's offline GRPO schema (prompt, completions, rewards).
- [ ] Live, gate G2: continue while the val metric from PR4, which training never sees, gains ≥ `Gates.round_min_gain`; stop after `Gates.round_patience` misses; ship the best round. Every round, look at the 10 best renders, count guard hits and lines that ink nothing, and compare judge gains with eval gains. A judge gain with a flat eval is hacking.
- [ ] Perf: wall time and dollars per round; fails above `Grpo.round_usd`.

### PR8 demo

- [ ] Depends on: PR6.
- [ ] Files: `serve.py` (Modal endpoint), the Lovable project (outside the repo, linked from the write-up).
- [ ] Change: prompt in, base and tuned drawings side by side as live Desmos graphs, with lines used.
- [ ] Unit: the endpoint returns valid grammar for a fixed prompt.
- [ ] Live: the user drives the app with three prompts, including the pelican, and checks the graphs match `judge.png` renders.
- [ ] Perf: first drawing latency; fails above 15 s warm.

### PR9 ship

- [ ] Depends on: PR7, PR8.
- [ ] Files: `competition/submission.yaml`, `SUBMISSION.md`, model and dataset cards, write-up.
- [ ] Change: test-set eval of base, SFT, best round, teacher and frontier models (OpenRouter, ≤ `Eval.frontier_usd_cap`); blind human preference pairs; publish model, datasets, eval data, trajectories; push `work` to `public`.
- [ ] Live: section 8 checklist complete; `test_final_manifest_is_complete` passes.
- [ ] Perf: judged command within PR4's limit on the final model.

## 4. Knobs this plan adds (move into `config.py` with their PR)

| Knob | Proposed | PR |
|---|---|---|
| `Teacher.sft_hours` | 3 | PR6 |
| `Grpo.round_usd` | 15 | PR7 |

## 5. Schedule

| Day | Work | Exit check |
|---|---|---|
| Dec 5 | PR1 to PR4; PR3 calibration and PR5 pilot (user spend) | kill gate |
| Dec 6 | full teacher run, SFT, base and SFT eval | G1 |
| Dec 7 to 8 | GRPO rounds; PR8 beside them | G2 |
| Dec 9 | test eval, frontier baselines, preference pairs, write-up, publishing | section 8 |
| Dec 10 | buffer; final push by 20:00 UTC | public fork equals private `work` |

## 6. Fallback

If the kill gate fails: image to Desmos RL, where the model must beat the deterministic fitter at a binding budget K of 32, 64, 128 or 256, rewarded by `contour_eval.score` (restore from `15c9c920`), in offline GRPO rounds.

## 7. Unproven

- The Nebius key reaches the image-input models (one free `GET /v1/models`, user).
- Teacher drawings from Nebius models reach the proxy teacher's quality (PR5 pilot).
- The VLM judge agrees with the user's eye (PR3 live).
- Base behaviour at bf16 matches the Q4 prototype (PR6 base eval).
- The judged-eval environment can download CLIP weights; if not, the eval must ship them in the eval dataset (PR4).
- RL adds over SFT. Without a measured gain the write-up is a distillation story and says so.

## 8. Sponsors and submission

| Sponsor | Job | Track |
|---|---|---|
| Nebius Token Factory | teacher, judge | Best use of Token Factory |
| Modal | SFT, vLLM sampling, GRPO, demo endpoint | Best use of Modal |
| Hugging Face | base model, published model and datasets, Space | `ft-hf` (main) |
| Lovable | demo app | Best use of Lovable |
| OpenRouter | frontier baselines | Best use of OpenRouter |

White Circle is skipped: its track wants an agent, and its policies see text, not renders.

Checklist (what tests cannot check):

- Write-up readable without sign-in: what and why, method, results with CIs, reproduce commands, third-party models and data with versions and licenses, `Team lead: @gl00mt1t4n`, a Platforms used table.
- Each partner appears in the write-up, `partner_tracks` and `partner.used`.
- X post linked in `finetune.post`.
- HF model and datasets public; cards say they were trained with Halo for the White Circle Halo competition.
- Trajectories of this project's agent sessions, clean under `trufflehog`, on HF.
- `builds_on`: Qwen3-4B-Instruct-2507, Halo recipes, QuickDraw categories, CLIP ViT-L/14, the Nebius teacher and judge models, RLRF as prior art.
- `final_review: true`, tests green, push `work` to `public`.

The agent-text ablation of the old plan never ran and is dropped; its pre-registration stays in `git show 15c9c920:mathtrace/PLAN.md`, section 9.
