# Hexorcist project plan

Ship one local model that turns gcc x86-64 assembly into C that recompiles and passes the original tests. Post-train it with Halo 1.3.0. The final evaluator runs in the public Halo image without API keys or extra installs.

V1 is decompile-only. Assembly repair stays out of v1 training, evaluation, and the demo. Keep PR1's patch code, tests, and dataset intact. The patch-only dynamic Valgrind migration and 50-run regrade do not gate v1.

PR0 and PR1 are complete. Land the remaining work on private `work` in the order below. No implementation PR branches independently from `work`; each waits for its predecessor, except PR2a, which only has to land before PR5. PR6 can take the PR4 checkpoint directly if PR5 is skipped or adds no gain. Review the isolation evidence before RL rewards the model, the eval command before PR2 merges, and the demo before PR7 merges. Get separate approval for API or GPU costs and for publication in PR8.

```mermaid
flowchart LR
    P0[PR0 Competition entry] --> P1[PR1 Grader and data]
    P1 --> P2[PR2 Decompile baseline]
    P2 --> P3[PR3 Decompile training data]
    P3 --> P4[PR4 SFT]
    P1 --> P2A[PR2a Grader isolation]
    P4 --> P5[PR5 Optional RL]
    P2A --> P5
    P5 --> P6[PR6 Release eval]
    P4 -->|Skip RL| P6
    P6 --> P7[PR7 Demo and writeup]
    P7 --> P8[PR8 Submission]
```

## Evidence and scoring

The local handoff reports a pilot on 40 C functions from `LLM4Binary/decompile-eval` at gcc `-O2`. The patch pilot retained only mutations that caused an assertion to fail. These are premise checks on a public benchmark, not held-out results for Hexorcist.

| Model | C passed tests | Identical assembly on recompile | Patch passed tests |
|---|---:|---:|---:|
| Claude Sonnet 5.5 | 36/40 | 11/40 | 35/40 |
| gpt-oss-20b | 8/40 | 0/40 | 11/40 |
| Qwen3-Coder-30B-A3B | 5/40 | 1/40 | 7/40 |

The `gpt-oss-20b` counts include 19 empty decompile replies and 13 empty patch replies through OpenRouter. The cause is unverified. The handoff reports a median of two changed lines for successful patches. Keep identical assembly as a diagnostic. Equivalent C can compile differently.

Give the model one function's assembly and ask for compilable C. On a retry, return permitted build or test feedback only. Keep references and private tests out of every prompt. Use small functions from redistributable sources. Arbitrary binary uploads and vulnerability reproduction are out of scope.

Use the decompile test pass rate as the headline score. Keep invalid, empty, and truncated replies in the denominator. Report results by optimization level and treat variants of the same source as related, not independent samples. Under the same decoding budget, report first-attempt success and success with at most one retry separately, plus feedback calls and generated tokens. Exact assembly match is a diagnostic when the toolchain identities match. Do not grade program speed.

For each performance gate, measure the named comparison first on the same fixed inputs and environment. Record the run count and spread. The thresholds are acceptance limits, not results. An implementation PR is done when its unit, live, and performance checks pass and you keep the evidence.

## PR0 Confirm competition entry

- Verify that `work` descends from the recorded Halo `competition` base. Check that `origin` is private, its collaborators match the accepted team, and `public` is a direct fork of `whitecircle/halo`.
- Confirm App access to both repositories with the participant. Record their acknowledgment in `competition/SUBMISSION.md`.
- Record the intended `ft-hf` entry and `Qwen/Qwen3-4B-Instruct-2507` in `competition/submission.yaml` and `competition/SUBMISSION.md`. Verify that the fields agree and `final_review` stays false.
- Push the entry commit only to private `origin/work`. Clear PR0 before starting PR1.

## PR1 Build the grader and data factory

Historical record of the two-task prototype. Its checked boxes record PR1 evidence, not proof of isolation for live model grading.

- [x] Depends on the completed PR0 entry checks and the existing `hexorcist/` scaffold.
- [x] Files. `hexorcist/toolchain.py` (pinned gcc and sandbox), `asm.py` (listings, mutations, patch format), `tasks.py` (records, prompts), `grader.py` (harness, verdicts, `selfcheck`/`bench` CLI), `factory.py` (sources, splits, build CLI), their tests and a real-row fixture under `hexorcist/tests/`, and strict ruff and mypy gates in `hexorcist/pyproject.toml`.
- [x] Build tasks from the pinned `LLM4Binary/decompile-eval` HumanEval and MBPP C problems (CC0) at `-O0` to `-O3`. Retain a patch task only if the original passes and the mutation fails a visible test. Split by source before generating variants or mutations: all of HumanEval goes to dev and release, and MBPP goes 80/10/10. Drop train functions that nearly copy held-out ones. Record provenance and license for each source. Reject sources whose results change across opt levels or under ASan and UBSan, and sources whose tests pass a stub.
- [x] Result. A task bundle identifies the task type, disassembly, and any visible failure. Private grader inputs hold the build metadata and extra tests. Model-generated code runs under CPU, memory and output caps behind a seccomp filter that refuses new processes and threads, a second exec, sockets, file writes and deletes, and signals to other processes, for root too.
- [x] Unit. Test that splits stay disjoint across variants. Reject malformed edits and edits outside the supplied function.
- [x] Live. Build dev and release, then run `python -m hexorcist.grader selfcheck` on both locally. Every gold answer must pass, every untouched patch listing must fail at its shown line, a wrong answer must fail, and hanging answers must time out without blocking the next task. Mutants that Valgrind sees reading uninitialised or invalid memory are rejected where Valgrind passes the correct listing (it misreads glibc's vectorized string code in 63 of 343 sources, which keep the 16 repeat runs as their filter). Result: two builds byte-identical, 0 mismatches on 5,137 records (1,372 decompile and 3,765 patch tasks from 343 sources, built in 318 s). The same check runs in the public image in PR2. This laptop has no Docker and too little disk for the 14.6 GB image.
- [x] Performance. Time the same compile and test work directly with gcc before adding the grader. On a fixed fixture batch, fail if the grader's 95th-percentile latency exceeds twice that baseline. Result on 200 dev records: baseline p95 156 ms, grader p95 227 ms cold and 154 ms warm, 1.45× cold.

## PR2a Verify grader isolation

- [ ] Depends on PR1. Must land before PR5: base models in PR2 and SFT checkpoints in PR4 are not optimized against the grader, so the current sandbox covers them; RL rewards passing, which gives a policy a reason to forge records or read the grader's files. Inspect the restrictions of the public Halo image before choosing an implementation. No paid run without approval.
- [ ] Files. `hexorcist/toolchain.py`, `hexorcist/grader.py`, and `hexorcist/tests/test_grader.py`.
- [ ] Isolate compilation and execution of candidate C. Neither may access credentials, grader-owned files, or unrelated processes. Keep verdict verification outside the candidate's trust boundary. The current worker is not sufficient; adding syscall denials alone does not establish that boundary.
- [ ] Result. A reviewer can identify what the worker can access and what the public image enforces. If the image cannot support the boundary, stop before running model answers and review alternatives with the operator.
- [ ] Unit. Verify a good answer, a wrong answer, a timeout followed by a good answer, and refusal of access to a disposable private fixture.
- [ ] Live. In the public image, run the decompile grader on known-good, wrong, and hanging fixture answers. Confirm that the private fixture stays inaccessible and the trusted checker supplies the verdict. Get operator review before RL grades model answers.
- [ ] Performance. Run the same fixed decompile batch through the existing plain gcc benchmark baseline first, using trusted fixtures. Require cold grader p95 at most 2× baseline p95 on the same host.

## PR2 Measure the base models

- [ ] Depends on PR1. Use the existing 676 decompile dev records; keep the 696 decompile release records out of model and prompt decisions. Pin the input manifest. Do not rebuild unless the image smoke check exposes a concrete compatibility problem. The first Modal job runs the grader selfcheck on the decompile records in the public image before any model is scored: the eval command must run where the judges run it.
- [x] Files. `hexorcist/eval.py`, `hexorcist/tests/test_eval.py`, and `hexorcist/modal_app.py` (the image check and the baseline job).
- [ ] Build one eval entry point for the base and eventual checkpoint. Filter patch records before creating prompts. Compare the PR0 Qwen base with `gpt-oss-20b` on the same dev cases with native chat templates and a fixed decoding budget. Score LLM4Decompile on its supported cases. Report the earlier pilot separately.
- [ ] Result. Record the selected base, model revision, prompt, inference reliability, and dev scores. Review any proposed model or track change separately before training. Qwen base so far (2026-12-08, one H100 run, greedy, 2048 new tokens, revision `cdbee75f`): 44 of 676 dev decompile tasks pass (6.5%): O0 17/169, O1 11/169, O2 7/169, O3 9/169. 463 replies hit the token budget while still reasoning in prose; 42 of the 213 that finished pass. `gpt-oss-20b` and LLM4Decompile are not measured yet.
- [x] Unit. A mixed fixture emits only decompile prompts and counts empty and truncated answers. A missing answer cannot inherit another result.
- [ ] Live. Score a small dev slice in the public Halo image with public weights, no credentials, and no installs. Confirm gold and wrong decompile fixtures still grade as expected. Review the command and score output before merge. Done on Modal, pending review: selfcheck on all 1,372 decompile records in `halo:hopper-1.3.0` (gcc 13.3) found 0 mismatches, and hanging answers timed out. Modal runs its own container runtime, not Docker, so Docker's default seccomp profile is still unchecked.
- [ ] Performance. On the same inputs and hardware, measure peak memory with each base's reference runner first, then with the eval command. Fail on swapping or when the run exceeds available memory.

## PR3 Build verified decompile training data

- [ ] Depends on a selected base and stable prompt contract.
- [ ] Files. `hexorcist/factory.py` and `hexorcist/tests/test_factory.py`. Write generated data outside Git.
- [ ] Build only MBPP train decompile records. Make the existing `--patches 0` skip mutation generation, Valgrind, and patch regrading, while preserving reference validation and split checks. Use the validated original C as the supervised answer. Teacher generation is outside this PR and needs a separate measured reason and approval.
- [ ] Result. Redistributable prompt and answer rows with source provenance and no dev or release source families.
- [ ] Unit. A decompile-only fixture builds without Valgrind, emits no patches, and is byte-identical across two builds. No held-out source enters the export.
- [ ] Live. Build a small licensed train slice and grade its original C answers with the PR2 grader. Require at least one kept source and every exported answer to pass.
- [ ] Performance. Time the current factory first on the same small train slice with `--patches 0`. Time the new path on the same machine and inputs. Fail if it is slower or still performs patch checks.

## PR4 Train and measure the SFT checkpoint

- [ ] Depends on verified, redistributable decompile rows and the approved training cap.
- [ ] Files. `hexorcist/recipes/sft.yaml` and its data contract check under `hexorcist/tests/`.
- [ ] Run a bounded SFT job with Halo 1.3.0 through `whitehalo` on approved compute. Save the recipe, dataset revision, seed, and checkpoint. Compare the checkpoint against the base using the same development cases and budgets.
- [ ] Result. Keep the checkpoint if it improves dev decompile pass rate under the same budget. If it does not, inspect source coverage and answer format before spending more.
- [ ] Unit. The training batch preserves task tags and assistant answer boundaries. Test that the long-row policy does not truncate a correct answer into the training target.
- [ ] Live. Load the pilot checkpoint with the PR2 eval command. Retain dev pass counts, optimization-level breakdown, and training cost.
- [ ] Performance. Record peak device memory before training with the base and the pilot inputs loaded. Run a train step on the same allocation. Any out-of-memory error or breach of the approved cost cap stops the run.

## PR5 Run bounded RL rounds

- [ ] Optional. Depends on the SFT checkpoint and a dev probe showing variation in rewards within answer groups. Skip if the probe finds no signal or no spend is approved.
- [ ] Files. `hexorcist/rl.py`, `hexorcist/recipes/offline_grpo.yaml`, and `hexorcist/tests/test_rl.py`.
- [ ] Sample decompile answers from the SFT checkpoint. Score them with the same grader and start with Halo offline GRPO. Give invalid or incorrect answers zero reward. Token and retry cost can only distinguish correct answers. Spot-check passing answers on extra inputs before scaling.
- [ ] Result. Select a checkpoint on dev only. Keep SFT if RL degrades correctness or adds no repeatable gain in success, generated tokens, or retries.
- [ ] Unit. A short wrong answer scores below a correct one. Empty, invalid, and failed answers get zero reward.
- [ ] Live. Score one group with both passing and failing answers and run one approved training round. Rerun the same development comparison before authorizing another round.
- [ ] Performance. Measure generated tokens and feedback calls on shared passing cases with SFT first. At equal accuracy, require a repeatable reduction in at least one count to claim an efficiency gain. If no cases pass for both checkpoints, report no efficiency comparison.

## PR6 Freeze and replay the release eval

- [ ] Depends on selecting one checkpoint on dev, either SFT from PR4 or the PR5 checkpoint. Do not use release to select it.
- [ ] Files. `hexorcist/eval_manifest.json` and the release-eval check under `hexorcist/tests/`.
- [ ] Pin the release data, model revisions, image, seeds, and command inputs. Run the same `finetune.eval_command` for the base and selected checkpoint on three paired seeds. Publish only numbers obtained from the replay. If there is no lift, report it. Do not train or reselect on these cases.
- [ ] Result. Report per-seed and aggregate decompile pass rates, outcomes by optimization level, retry counts, and the conditions needed to reproduce them.
- [ ] Unit. Check dataset and checkpoint revisions against the manifest. Reject any training source family in the release data.
- [ ] Live. Stage public-format weights and data in a clean Halo image. Run the exact eval command with no injected credentials or dependency installs. Require complete decompile results for both models on all three seeds.
- [ ] Performance. Time the base on the release workload first on the same hardware. Replay the tuned run under the same limits. Fail if any seed exceeds the run limit declared for release. Keep wall time out of the score.

## PR7 Build the demo and writeup

- [ ] Depends on the frozen checkpoint and release report.
- [ ] Files. `hexorcist/demo/` and `hexorcist/README.md`.
- [ ] Demo decompilation on fixed, redistributable examples compiled for the project. Show the assembly, the generated C, and the actual gcc and test result. Use one HF Space for the public demo and writeup unless there is a reason to use Lovable. Document local use and what the measurements do not cover.
- [ ] Result. An operator can run a decompile example with the released checkpoint. The writeup cites reused work and includes the required `Platforms used` section.
- [ ] Unit. A grader failure appears as a failure. Timeout and invalid-output states cannot display a pass.
- [ ] Live. Review a passing decompile and a failing answer in the running demo. Confirm the display agrees with the grader in both cases. Get operator review before merge.
- [ ] Performance. Time the same warm examples through the local runner first. On the same hardware, fail if the demo takes more than twice the local runner's end-to-end time.

## PR8 Assemble and publish the submission

- [ ] Depends on a reviewed demo, pinned results, and approval for publication.
- [ ] Files. `competition/submission.yaml` and `competition/SUBMISSION.md`. Stage weights, data, and scrubbed trajectories on Hugging Face outside Git.
- [ ] Fill the manifest and submission page together. Include the track, model, recipe, measured decompile results, and reproduction commands. Credit only the work used for v1 in `builds_on`. Publish the writeup and required X post, and set `final_review: true` in the approved submission commit.
- [ ] Result. An unauthenticated reviewer can retrieve the exact model, training and eval data, scrubbed trajectories, and writeup. After approval, push `work` to the public fork before the cutoff in the [official submission instructions](https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8).
- [ ] Unit. Run `uv run --directory hexorcist pytest tests/test_submission.py` against the final manifest. No tracking of private files, secret matches, symlinks, or submodules.
- [ ] Live. Resolve the final artifact links without signing in. Run a decompile smoke with the exact cited checkpoint and data revisions. Confirm the public fork points to the approved commit.
- [ ] Performance. Measure changed-file bytes against `base_commit` before adding the submission files. Fail at 10 MB per file or 100 MiB total. Keep model weights off Git.

Use the [participant guide](https://whitecircle.notion.site/Halo-Competition-Participant-Guide-426c3dbe979081339184c8e3efef870d) and [competition terms](https://whitecircle.com/halo/competition/terms.md) for track eligibility, release rights, and cutoff changes. The deadline comment in the checked-out manifest predates the guide's cutoff.
