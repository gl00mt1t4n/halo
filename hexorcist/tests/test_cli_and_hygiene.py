"""Tests for grader stdin isolation, data decontamination, target cleaning, CLI estimator, and eval diffing."""

import json
from dataclasses import replace
from pathlib import Path

from hexorcist import abi, cli, factory
from hexorcist.eval import EvalRow, Reply, _resolve_adapter_dir, diff_runs, select_best_by_recompile
from hexorcist.grader import Grader, Outcome
from hexorcist.tasks import SYSTEM_PROMPT, clean_c_target, reference_answer
from hexorcist.tests.test_grader import GREATER, GREATER_TESTS, decompile, source

RECIPE = Path(__file__).parents[1] / "recipes" / "sft.yaml"


def test_harness_source_never_written_to_disk():
    rec = decompile(source(GREATER, GREATER_TESTS), "extern int func0 (int x);", 3)
    with Grader() as grader:
        verdict = grader.grade(rec, reference_answer(rec))
        assert verdict.outcome is Outcome.PASSED
        files = list(Path(grader._dir.name).iterdir())  # noqa: SLF001
        suffixes = {p.suffix for p in files}
        assert suffixes == {".o"}


def test_clean_c_target_strips_comments_and_unused_assert_include():
    prelude = "#include <assert.h>\n#include <stdio.h>\n// helper note\n"
    fn = (
        '/* block */\nint func0(void) {\n    const char *s = "http://x /* keep */"; // trailing\n    return s[0];\n}\n'
    )
    cleaned = clean_c_target(prelude, fn)
    assert "assert.h" not in cleaned
    assert "// helper" not in cleaned
    assert "/* block */" not in cleaned
    assert "// trailing" not in cleaned
    assert '"http://x /* keep */"' in cleaned
    assert "#include <stdio.h>" in cleaned

    with_assert = clean_c_target("#include <assert.h>\n", "int func0(int x) { assert(x > 0); return x; }\n")
    assert "#include <assert.h>" in with_assert


def test_filter_asm_leaks_drops_identical_assembly_across_splits():
    src_held = replace(source("int func0(int a) { return a > 10; }\n", GREATER_TESTS), id="mbpp/0001")
    src_train_leak = replace(source("int func0(int z) { return z > 10; }\n", GREATER_TESTS), id="mbpp/0002")
    src_train_clean = replace(source("int func0(int z) { return z + 7; }\n", GREATER_TESTS), id="mbpp/0003")

    held = decompile(src_held, "extern int func0 (int a);", 3)
    leak = replace(
        decompile(src_train_leak, "extern int func0 (int z);", 3),
        task=replace(decompile(src_train_leak, "extern int func0 (int z);", 3).task, split="train"),
    )
    clean_rec = replace(
        decompile(src_train_clean, "extern int func0 (int z);", 3),
        task=replace(decompile(src_train_clean, "extern int func0 (int z);", 3).task, split="train"),
    )
    kept, drops = factory.filter_asm_leaks([leak, clean_rec], [held])
    assert [r.secret.source.id for r in kept] == ["mbpp/0003"]
    assert len(drops) == 1
    assert drops[0]["source_id"] == "mbpp/0002"


def test_sft_rows_include_system_prompt_and_dedupe_asm():
    src = replace(source("// comment\n" + GREATER, GREATER_TESTS), id="mbpp/0010", prelude="#include <assert.h>\n")
    r1 = decompile(src, "extern int func0 (int x);", 3, opt="O2")
    r1 = replace(r1, task=replace(r1.task, split="train"))
    r2 = replace(r1, task=replace(r1.task, id="mbpp/0010/O3/decompile", opt="O3"))
    rows = factory.sft_rows([r1, r2], dedupe_asm=True)
    assert len(rows) == 1
    assert rows[0]["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "assert.h" not in rows[0]["messages"][2]["content"]
    assert "// comment" not in rows[0]["messages"][2]["content"]


def test_eval_diff_runs_counts_wins_losses_and_deltas():
    def row(tid: str, outcome: str, tokens: int, *, trunc: bool = False) -> EvalRow:
        return {
            "id": tid,
            "opt": "O2",
            "outcome": outcome,
            "checks_passed": 3 if outcome == "passed" else 0,
            "checks": 3,
            "tokens": tokens,
            "truncated": trunc,
            "empty": False,
            "exact": None,
            "feedback": "",
            "reply": "",
        }

    base = [row("a", "failed", 1500, trunc=True), row("b", "passed", 300), row("c", "passed", 400)]
    cand = [row("a", "passed", 250), row("b", "passed", 280), row("c", "failed", 350)]
    diff = diff_runs(base, cand)
    assert (diff["wins"], diff["losses"], diff["both_pass"], diff["both_fail"]) == (1, 1, 1, 0)
    assert diff["delta_truncated"] == -1


def test_sft_recipe_passes_estimator_contract(tmp_path):
    data = tmp_path / "sft.jsonl"
    sample = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "x" * 900},
            {"role": "assistant", "content": "y" * 350},
        ]
    }
    data.write_text("".join(json.dumps(sample) + "\n" for _ in range(1800)))
    est = cli.estimate_sft(RECIPE, data, gpu="H100")
    assert est["ok"] is True, est["warnings"]
    assert est["total_steps"] >= 50
    assert est["warmup_fraction"] <= 0.10


def test_resolve_adapter_dir_picks_latest_checkpoint(tmp_path):
    (tmp_path / "checkpoint-50").mkdir()
    (tmp_path / "checkpoint-50" / "adapter_config.json").write_text("{}")
    (tmp_path / "checkpoint-156").mkdir()
    (tmp_path / "checkpoint-156" / "adapter_config.json").write_text("{}")
    assert _resolve_adapter_dir(str(tmp_path)) == str(tmp_path / "checkpoint-156")


def test_abi_summary_maps_int_pointer_and_float_registers():
    c_code = "double func0(const int *arr, double scale, int n) { return arr[0] * scale + n; }\n"
    assert abi.abi_summary(c_code) == "ABI: rdi=const int *arr, xmm0=double scale, rsi=int n -> xmm0=double"


def test_select_best_by_recompile_prefers_matching_compilable_candidate():
    rec = decompile(source(GREATER, GREATER_TESTS), "extern int func0 (int x);", 3)
    broken = Reply("```c\nint func0(int x) { syntax error }\n```", 10, truncated=False)
    wrong = Reply("```c\nint func0(int x) { return x * 99 + 7; }\n```", 12, truncated=False)
    gold = Reply(reference_answer(rec), 12, truncated=False)
    chosen = select_best_by_recompile(rec, [broken, wrong, gold])
    assert chosen == gold
