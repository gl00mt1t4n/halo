# Hexorcist project plan

Ship one local model that turns x86-64 disassembly into C that passes the original tests and repairs benign logic bugs with small assembly edits. Post-train it with Halo 1.3.0. Grade both tasks with gcc and tests in the public Halo image. The evaluator needs no API keys or extra installs.

Land PR0 through PR8 in order on `work`, the private working branch. PR1 starts only after the entry checks in PR0 pass. Each later PR starts after its predecessor passes. The Files box in each implementation PR limits its scope. Review the eval command in PR2 and the demo in PR7 before merging them. Get separate approval for API or GPU costs and for anything published in PR8.

```mermaid
flowchart LR
    P0[PR0 Competition entry] --> P1[PR1 Grader and data]
    P1 --> P2[PR2 Base comparison]
    P2 --> P3[PR3 Teacher data]
    P3 --> P4[PR4 SFT]
    P4 --> P5[PR5 RL rounds]
    P5 --> P6[PR6 Release eval]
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

Use disassembly text as input. Decompile answers contain C. For patching, give the model one failing assertion and accept edits to the supplied function. On a retry, return feedback only from the visible build or test. Keep the reference answer and extra tests out of every model prompt. Start with small functions from original or redistributable code and mutations that introduce ordinary logic errors. Keep vulnerability reproduction and arbitrary binary uploads out of scope.

Use the mean of the two task pass rates as the headline score. Report each task separately, including invalid and empty outputs in the denominator. Under the same decoding budget, record first-attempt success, success with at most one retry, feedback calls, and generated tokens. Count changed instruction lines and tokens on passing patches. Favor smaller patches only after correctness. Do not grade program speed.

For each performance gate, measure the named comparison first on the same fixed inputs and environment. Record the run count and spread. The thresholds are acceptance limits, not results. An implementation PR is done when its unit, live, and performance checks pass and you keep the evidence.

## PR0 Confirm competition entry

- Verify that `work` descends from the recorded Halo `competition` base. Check that `origin` is private, its collaborators match the accepted team, and `public` is a direct fork of `whitecircle/halo`.
- Confirm App access to both repositories with the participant. Record their acknowledgment in `competition/SUBMISSION.md`.
- Record the intended `ft-hf` entry and `Qwen/Qwen3-4B-Instruct-2507` in `competition/submission.yaml` and `competition/SUBMISSION.md`. Verify that the fields agree and `final_review` stays false.
- Push the entry commit only to private `origin/work`. Clear PR0 before starting PR1.

## PR1 Build the grader and data factory

- [x] Depends on the completed PR0 entry checks and the existing `hexorcist/` scaffold.
- [x] Files. `hexorcist/toolchain.py` (pinned gcc and sandbox), `asm.py` (listings, mutations, patch format), `tasks.py` (records, prompts), `grader.py` (harness, verdicts, `selfcheck`/`bench` CLI), `factory.py` (sources, splits, build CLI), their tests and a real-row fixture under `hexorcist/tests/`, and strict ruff and mypy gates in `hexorcist/pyproject.toml`.
- [x] Build tasks from the pinned `LLM4Binary/decompile-eval` HumanEval and MBPP C problems (CC0) at `-O0` to `-O3`. Retain a patch task only if the original passes and the mutation fails a visible test. Split by source before generating variants or mutations: all of HumanEval goes to dev and release, and MBPP goes 80/10/10. Drop train functions that nearly copy held-out ones. Record provenance and license for each source. Reject sources whose results change across opt levels or under ASan and UBSan, and sources whose tests pass a stub.
- [x] Result. A task bundle identifies the task type, disassembly, and any visible failure. Private grader inputs hold the build metadata and extra tests. Model-generated code runs under CPU, memory and output caps behind a seccomp filter that refuses new processes and threads, a second exec, sockets, file writes and deletes, and signals to other processes, for root too.
- [x] Unit. Test that splits stay disjoint across variants. Reject malformed edits and edits outside the supplied function.
- [x] Live. Build dev and release, then run `python -m hexorcist.grader selfcheck` on both locally. Every gold answer must pass, every untouched patch listing must fail at its shown line, a wrong answer must fail, and hanging answers must time out without blocking the next task. Mutants that Valgrind sees reading uninitialised or invalid memory are rejected where Valgrind passes the correct listing (it misreads glibc's vectorized string code in 63 of 343 sources, which keep the 16 repeat runs as their filter). Result: two builds byte-identical, 0 mismatches on 5,137 records (1,372 decompile and 3,765 patch tasks from 343 sources, built in 318 s). The same check runs in the public image in PR2. This laptop has no Docker and too little disk for the 14.6 GB image.
- [x] Performance. Time the same compile and test work directly with gcc before adding the grader. On a fixed fixture batch, fail if the grader's 95th-percentile latency exceeds twice that baseline. Result on 200 dev records: baseline p95 156 ms, grader p95 227 ms cold and 154 ms warm, 1.45× cold.

## PR2 Measure the base models

- [ ] Depends on a grader and split manifest that pass PR1. Before any baseline score, rebuild dev and release on Ubuntu with `libc6-dbg`, so Valgrind runs on dynamic binaries for every source (closing the 63-source gap and heap overruns) and the task compiler matches the judges' gcc. Then grade every untouched patch listing 50 times and drop any task that disagrees.
- [ ] Files. `hexorcist/eval.py` and `hexorcist/tests/test_eval.py`.
- [ ] Build one eval entry point for the base model and the eventual checkpoint. Compare the PR0 Qwen base with `gpt-oss-20b` on the same development cases. Use each model's native chat template. For empty replies, separate token exhaustion, formatting errors, and provider failures using the response metadata and a second inference path. Measure an open LLM4Decompile baseline on its supported decompile cases. Keep the Sonnet pilot as a separate reference.
- [ ] Result. Confirm the recorded entry or propose a change based on the two-task development scores, inference reliability, and local fit. Record any approved model or track change in both submission files before training. Pin the model revision and decoding budget. Ask before dropping a task if neither base is viable on both.
- [ ] Unit. Empty and truncated outputs stay in the count. A missing answer cannot inherit a previous answer's score.
- [ ] Live. On a small development slice, run the same command with public model weights in the Halo image. Both tasks must produce scores with no keys. In the same job, run the grader `selfcheck` on dev and release. Review the command and score output before merge.
- [ ] Performance. Record peak memory with each base's reference runner before using the eval command. Repeat on the same local target. Fail if the new path swaps or exceeds available memory.

## PR3 Generate compiler-filtered teacher data

- [ ] Depends on a base model, a stable prompt contract, and an approved pilot cap.
- [ ] Files. `hexorcist/teacher.py` and `hexorcist/tests/test_teacher.py`. Store generated data outside Git.
- [ ] Build the MBPP train split with the PR1 factory first. Verify source and teacher terms before sending any cases. Use one approved teacher provider. Generate answers on the training split and keep only rows that pass the grader. Include a second attempt only when one compiler or test error leads to a passing answer.
- [ ] Result. Publishable Halo SFT rows with provenance, pass rates, and cost per kept row for each task.
- [ ] Unit. An unlicensed, failing, or out-of-split row cannot enter the SFT export.
- [ ] Live. Run one licensed batch through the teacher and grader. Both tasks must yield at least one distinct passing row. Inspect a successful retry if the batch produced one.
- [ ] Performance. Use the first pilot batch to establish kept rows per dollar. Project the cost for the next batch size. Stop if it exceeds the approved cap or if either task yields zero passing rows.

## PR4 Train and measure the SFT checkpoint

- [ ] Depends on passing, publishable teacher rows and the approved training cap.
- [ ] Files. `hexorcist/recipes/sft.yaml` and its data contract check under `hexorcist/tests/`.
- [ ] Run a bounded SFT job with Halo 1.3.0 through `whitehalo` on approved compute. Save the recipe, dataset revision, seed, and checkpoint. Compare the checkpoint against the base using the same development cases and budgets.
- [ ] Result. Keep the checkpoint for RL only if it improves correctness on at least one task without a drop on the other. If it fails, inspect teacher coverage and output format before adding compute.
- [ ] Unit. The training batch preserves task tags and assistant answer boundaries. Test that the long-row policy does not truncate a correct answer into the training target.
- [ ] Live. Load the pilot checkpoint with the PR2 eval command. Score both tasks. Retain per-task counts and the training cost.
- [ ] Performance. Record peak device memory before training with the base and the pilot inputs loaded. Run a train step on the same allocation. Any out-of-memory error or breach of the approved cost cap stops the run.

## PR5 Run bounded RL rounds

- [ ] Depends on the SFT checkpoint and its development results.
- [ ] Files. `hexorcist/rl.py`, `hexorcist/recipes/offline_grpo.yaml`, and `hexorcist/tests/test_rl.py`.
- [ ] Sample groups from the current checkpoint. Score them with the same grader and start with Halo offline GRPO. Give invalid or incorrect outputs zero reward. Use edit size, tokens, and retry cost only to prefer correct answers. Check for test special-casing on extra inputs before scaling. Skip a round if the groups give no reward variation.
- [ ] Result. Select one checkpoint on the development split. Stop if RL fails to maintain correctness on both tasks or shows no repeatable gain in success, patch size, or attempts. Keep the SFT checkpoint if RL adds nothing.
- [ ] Unit. A short wrong answer scores below a correct one. A patch that changes the tests earns zero.
- [ ] Live. Score one group with both passing and failing answers and run one approved training round. Rerun the same development comparison before authorizing another round.
- [ ] Performance. Measure changed lines, generated tokens, and feedback calls on the shared passing cases with SFT first. At equal per-task accuracy, require a repeatable reduction in at least one of those counts. If no cases pass for both checkpoints, report no efficiency comparison.

## PR6 Freeze and replay the release eval

- [ ] Depends on selecting a checkpoint without looking at the release split.
- [ ] Files. `hexorcist/eval_manifest.json` and the release-eval check under `hexorcist/tests/`.
- [ ] Pin the release data, model revisions, image, seeds, and command inputs. Run the same `finetune.eval_command` for the base and selected checkpoint on three paired seeds. Publish only numbers obtained from the replay. If there is no lift, report it. Do not train or reselect on these cases.
- [ ] Result. A report contains per-seed and aggregate scores, retry and patch-size counts, and the conditions needed to reproduce them.
- [ ] Unit. Check dataset and checkpoint revisions against the manifest. Reject any training source family in the release data.
- [ ] Live. Stage public-format weights and data in a clean Halo image. Run the exact eval command with no injected credentials or dependency installs. Require complete results for both models and both tasks on all three seeds.
- [ ] Performance. Time the base on the release workload first on the same hardware. Replay the tuned run under the same limits. Fail if any seed exceeds the run limit declared for release. Keep wall time out of the score.

## PR7 Build the demo and writeup

- [ ] Depends on the frozen checkpoint and release report.
- [ ] Files. `hexorcist/demo/` and `hexorcist/README.md`.
- [ ] Demo both tasks on fixed, redistributable examples compiled for the project. Show the disassembly, the C or edit, and the actual gcc and test result. Use one HF Space for the public demo and writeup unless there is a reason to use Lovable. Document how to run it locally and what the measured results do not cover.
- [ ] Result. An operator can run both examples with the released checkpoint. The writeup cites reused work and includes the required `Platforms used` section.
- [ ] Unit. A grader failure appears as a failure. Timeout and invalid-output states cannot display a pass.
- [ ] Live. Review one decompile and one initially failing patch example in the running demo. The patched example must pass after the displayed edit is applied. Get operator review before merge.
- [ ] Performance. Time the same warm examples through the local runner first. On the same hardware, fail if the demo takes more than twice the local runner's end-to-end time.

## PR8 Assemble and publish the submission

- [ ] Depends on a reviewed demo, pinned results, and approval for publication.
- [ ] Files. `competition/submission.yaml` and `competition/SUBMISSION.md`. Stage weights, data, and scrubbed trajectories on Hugging Face outside Git.
- [ ] Fill the manifest and submission page together. Include the track, model, recipe, measured results, and reproduction commands. Fill `builds_on` with the prior work actually used, such as LLM4Decompile, ZeroApp, datasets, and teacher models. Publish the writeup and required X post, and set `final_review: true` in the approved submission commit.
- [ ] Result. An unauthenticated reviewer can retrieve the exact model, training and eval data, scrubbed trajectories, and writeup. After approval, push `work` to the public fork before the cutoff in the [official submission instructions](https://whitecircle.notion.site/How-to-submit-426c3dbe979081f7af37c3387c946dd8).
- [ ] Unit. Run `uv run --directory hexorcist pytest tests/test_submission.py` against the final manifest. No tracking of private files, secret matches, symlinks, or submodules.
- [ ] Live. Resolve the final artifact links without signing in. Run a two-task smoke with the exact cited checkpoint and data revisions. Confirm the public fork points to the approved commit.
- [ ] Performance. Measure changed-file bytes against `base_commit` before adding the submission files. Fail at 10 MB per file or 100 MiB total. Keep model weights off Git.

Use the [participant guide](https://whitecircle.notion.site/Halo-Competition-Participant-Guide-426c3dbe979081339184c8e3efef870d) and [competition terms](https://whitecircle.com/halo/competition/terms.md) for track eligibility, release rights, and cutoff changes. The deadline comment in the checked-out manifest predates the guide's cutoff.
