# MathTrace plan: text to detailed Desmos scenes

Rewritten 2026-12-05 after the scene and tracer prototypes (section 2). The icon plan it replaces is at `git show aaf982ad:mathtrace/PLAN.md`; the image plan at `git show 15c9c920:mathtrace/PLAN.md`. Execution starts on the user's go.
Numbers live in `config.py` and `recipes/*.yaml`. Section 4 lists the knobs this plan changes; each row moves into `config.py` with its PR and leaves this file.
Evidence sheets: `data/mathtrace/proto/` (gitignored).

Check everything: `uv run --directory mathtrace pytest && uv run --directory mathtrace ruff check .`

## 1. What changes

Qwen3-4B-Instruct-2507 learns to draw a typed scene ("a steam train crossing a stone arch bridge over a river") as a detailed line illustration of up to 256 Desmos equations in the unchanged `lang.py` grammar. SFT on judge-filtered teacher drawings, then offline GRPO rounds rewarded by a vision judge that scores detail and prompt fidelity. A keyless CLIP check is the judged eval.

```mermaid
flowchart LR
  P[scene prompts, themes held out] --> T[teacher LLM, Nebius] --> R[render] --> J[VLM judge, detail rubric] --> S[best of N: SFT rows]
  S --> F[Halo SFT, Modal] --> Q[Qwen3-4B] --> G[8 samples per prompt, vLLM] --> R2[render] --> J2[VLM judge] --> O[Halo offline GRPO] --> Q
  Q --> E[eval: CLIP prompt retrieval among held-out prompts, keyless]
```

Landed (Dec 5, `362fc544`..`aaf982ad`): PR1 prune, PR2 icon prompts, PR3 judge, PR4 icon eval, PR5 teacher. PR6 to PR8 rework them for scenes. Order:

| PR | Change | Depends on | Review-gated |
|---|---|---|---|
| PR6 scenes | scene prompts and themes, 256-line budget, length caps | none | no |
| PR7 judge v2 | detail rubric, recalibrated on scenes | PR6 | yes: judge vs the user's eye |
| PR8 eval v2 | CLIP prompt retrieval replaces 345-way naming | PR6 | no |
| PR9 teacher run | full teacher set, SFT rows | PR6, PR7 | yes: spend |
| PR10 sft | Modal SFT, base and SFT eval, gate G1 | PR8, PR9 | no |
| PR11 rounds | offline GRPO rounds, gate G2 | PR7, PR8, PR10 | no |
| PR12 demo | Modal endpoint, Lovable app | PR10 | yes: UI |
| PR13 ship | write-up, cards, manifest, trajectories, public push | PR11, PR12 | yes: final review |

PR7 and PR8 are independent once PR6 lands. PR12 runs beside PR11.

## 2. Settled by prototype (Dec 5)

| Question | Evidence | Decision |
|---|---|---|
| Is the tracer a source of detailed training drawings? | Traced 8 val film frames, 8 cel-animation frames and 6 free line-art images at 64, 128 and 256 lines (`tracer_*.png`). Only flat anime-style frames read well (`tracer_saitama.png`). Dark or rendered frames become rows of hatching, and line art becomes fragmented dashes. The image score still reads 0.85 to 0.97 because it rewards tone coverage, not legibility. A caption cannot predict where hatching rows sit | the tracer stays out of the pipeline; it is in history at `15c9c920` if a showcase wants it |
| Can the teacher draw detailed scenes in our grammar? | DeepSeek-V4.1-Flash drew six scenes with a 256-line budget: pelican on a bicycle with spoked wheels, a fox over a fence, a lighthouse, a samurai, a train on an arch bridge, a cat by a fireplace (`teacher_scenes.png`). 110 to 256 lines, all finished, about $0.02 each; low reasoning effort used 13k output tokens on average, high 21k | target is the detailed scene; budget rises to 256 lines; teacher effort stays low |
| Does the judge spread scores on scenes? | A detail rubric scored the 12 scenes 4 to 8, the proxy icon pelican 6, and base Qwen scribbles 1 to 2. The old recognizability rubric gave every good drawing 8 | PR7 adopts the detail rubric |
| Is there a keyless eval for scenes? | CLIP ViT-L/14 put the true prompt first among the six for 11 of 12 scene renders; base scribbles score lower similarity (0.17 to 0.22 against 0.22 to 0.40). Similarity does not track quality: the icon pelican scored above both scene pelicans | judged eval is CLIP retrieval of the true prompt among held-out prompts; quality claims come from blind judge and human comparisons |
| Output length | Teacher scenes use 17.7 tokens per line, so 256 lines is about 4.5k tokens; `Lang.max_new_tokens(256)` is 8705 | caps in section 4 |

Earlier facts that still hold: base Qwen3-4B draws unrecognizable scribbles in this grammar (`base_qwen.png`), so SFT comes first; CLIP rewards drawn words, so the training reward is the VLM judge with a letters rule and never CLIP.

## 3. PRs

### PR6 scenes

- [ ] Depends on: none.
- [ ] Files: `prompts.py`, `scenes.json` (generated prompt list), `config.py` (`Prompts`, `Lang.k_max`), `recipes/{sft,grpo}.yaml`, `tests/{test_prompts,test_config}.py`; delete `categories.txt`.
- [ ] Change: one Nebius call per theme writes scene prompts (subject, action, setting) for about 30 themes such as farm animals, trains, castles, sports, kitchens. Whole themes split into train, val and test. The system spec asks for a detailed illustration within `LANG.k_max` lines.
- [ ] Result: `python -m mathtrace.prompts` prints theme and prompt counts per split and samples.
- [ ] Unit: no theme in two splits; no duplicate prompt; the longest prompt fits `grpo.yaml` `max_prompt_length` and `sft.yaml` `max_length` covers it plus `LANG.max_new_tokens(LANG.k_max)`.
- [ ] Live: read 20 sampled prompts; each names a drawable subject and setting.
- [ ] Perf: n/a.

### PR7 judge v2

- [ ] Depends on: PR6.
- [ ] Files: `judge.py`, `tests/test_judge.py`, `tests/fixtures/drawings.json` (add the 12 prototype scenes).
- [ ] Change: the detail rubric from the prototype replaces the recognizability rubric; the cache key includes the rubric text.
- [ ] Unit: unchanged contract tests (invalid outputs score 0 without a call, malformed replies raise, cache hits).
- [ ] Live: score the fixtures. Pass when base scribbles and words score ≤ 2, scenes spread over at least 4 points, and the user agrees with 16 of 20 shown scores.
- [ ] Perf: renders judged per minute; fails when one round's 4096 renders take over 15 minutes.

### PR8 eval v2

- [ ] Depends on: PR6.
- [ ] Files: `evaluate.py`, `config.py` (`Eval`), `tests/test_evaluate.py`.
- [ ] Change: for each held-out drawing, CLIP ranks its true prompt among all test prompts. The metric is top-1 retrieval accuracy, with mean similarity, valid rate, lines used and guard hits beside it. Bootstrap CI over themes. Drawn words are zeroed by the guard as before.
- [ ] Unit: on fixtures, scenes retrieve their prompt at rank 1 in at least 10 of 12 and base scribbles score lower similarity than scenes of the same prompt.
- [ ] Live: CPU run on the fixtures reproduces the prototype.
- [ ] Perf: judged command per model on one H100; fails above 20 minutes.

### PR9 teacher run

- [ ] Depends on: PR6, PR7.
- [ ] Files: `teacher.py`, `config.py` (`Teacher`).
- [ ] Change: the teacher draws `Teacher.n` scenes per train prompt; the judge keeps the best at or above `Teacher.keep`.
- [ ] Unit: existing teacher tests.
- [ ] Live: pilot on 25 prompts first (about $1); then the full run after the user's go. The pilot fails when under half the prompts keep a drawing.
- [ ] Perf: dollars per kept row; fails when the full run would pass `Teacher.usd_cap`.

### PR10 sft

- [ ] Depends on: PR8, PR9.
- [ ] Files: `recipes/sft.yaml`, `modal_app.py`, `tests/test_config.py`.
- [ ] Change: publish `gl00mt1t4n/mathtrace-sft` (user); SFT on Modal (user); merge; eval base and SFT on val prompts.
- [ ] Unit: `max_length` covers the longest row.
- [ ] Live, gate G1: valid-output rate ≥ `Gates.sft_valid_rate`; on 64 val prompts with 8 samples each, the share of groups whose judge scores differ ≥ `Gates.sft_live_groups`.
- [ ] Perf: SFT tokens per second from a pilot; fails when the full set needs more than `Teacher.sft_hours` of H100.

### PR11 rounds

- [ ] Depends on: PR7, PR8, PR10.
- [ ] Files: `rounds.py`, `recipes/grpo.yaml`, `modal_app.py`, `config.py` (`Grpo`).
- [ ] Change: each round samples `Grpo.group` completions per train prompt with Halo's vLLM image, scores them with `judge.reward`, writes `round.jsonl`, runs Halo offline GRPO on a fresh LoRA, then merges.
- [ ] Unit: round rows match Halo's offline GRPO schema.
- [ ] Live, gate G2: continue while val CLIP retrieval and the val judge score both gain ≥ `Gates.round_min_gain`; stop after `Gates.round_patience` misses. Each round, look at the 10 best renders and count guard hits. A judge gain with flat retrieval is hacking.
- [ ] Perf: wall time and dollars per round; fails above `Grpo.round_usd`.

### PR12 demo

- [ ] Depends on: PR10.
- [ ] Files: `serve.py` (Modal endpoint); the Lovable project, linked from the write-up.
- [ ] Change: prompt in, base and tuned drawings side by side as live Desmos graphs.
- [ ] Live: the user drives three prompts, the pelican among them.
- [ ] Perf: first drawing latency warm; fails above 60 s for 256 lines.

### PR13 ship

- [ ] Depends on: PR11, PR12.
- [ ] Files: `competition/submission.yaml`, `SUBMISSION.md`, model and dataset cards, write-up.
- [ ] Change: test eval of base, SFT, best round, teacher and frontier models (OpenRouter, ≤ `Eval.frontier_usd_cap`); blind judge comparisons with a judge model other than the training one; a small blind human preference set; publish everything; push `work` to `public`.
- [ ] Live: section 8 checklist complete; `test_final_manifest_is_complete` passes.

## 4. Knobs this plan changes (move into `config.py` with their PR)

| Knob | Proposed | PR |
|---|---|---|
| `Lang.k_max` | 256 | PR6 |
| `Prompts` | about 30 themes, 20 to 40 prompts each; 4 val and 6 test themes | PR6 |
| `grpo.yaml` `max_prompt_length`, `max_completion_length`; `sft.yaml` `max_length` | 512, 8705, 9216 | PR6 |
| `Teacher.n`, `Teacher.keep`, `Teacher.usd_cap` | 2, 6, 30 | PR9 |
| `Teacher.sft_hours` | 3 | PR10 |
| `Grpo.round_usd` | 15 | PR11 |

## 5. Schedule

| Day | Work | Exit check |
|---|---|---|
| Dec 5 to 6 | PR6 to PR8; PR9 pilot, then the full run on the user's go | PR7 calibration; PR9 pilot |
| Dec 6 to 7 | SFT, base and SFT eval | G1 |
| Dec 7 to 8 | GRPO rounds; PR12 beside them | G2 |
| Dec 9 | test eval, baselines, comparisons, write-up, publishing | section 8 |
| Dec 10 | buffer; final push by 20:00 UTC | public fork equals private `work` |

## 6. Spend (estimates, not measured at scale)

- Teacher: about 800 train prompts × 2 drawings × $0.016 ≈ $26, plus about $1 of judging. The user approves before the full run.
- GRPO: 512 prompts × 8 completions × 4.5k tokens ≈ 18M generated tokens per round on Modal, plus about $2.50 of judging per round.
- Nebius so far: about $1.85.

## 7. Unproven

- A 4B model learns to compose 256-line scenes from about 800 to 1600 SFT rows (G1).
- RL adds over SFT. Without a measured gain the write-up is a distillation story and says so.
- The detail judge agrees with the user's eye (PR7 live).
- Base behaviour at bf16 matches the Q4 prototype (PR10 base eval).
- The judged-eval environment can download CLIP weights; if not, the eval data ships them (PR8).

## 8. Sponsors and submission

| Sponsor | Job | Track |
|---|---|---|
| Nebius Token Factory | prompts, teacher, judge | Best use of Token Factory |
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
- `builds_on`: Qwen3-4B-Instruct-2507, Halo recipes, CLIP ViT-L/14, the Nebius teacher and judge models, RLRF as prior art.
- `final_review: true`, tests green, push `work` to `public`.
