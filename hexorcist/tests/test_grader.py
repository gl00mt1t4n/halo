import tempfile
import time
from dataclasses import replace
from pathlib import Path

import pytest

from hexorcist import toolchain
from hexorcist.asm import Mutation, canon, clean, mutate
from hexorcist.grader import Grader, Outcome, candidate_c, grade_many, inline_asm
from hexorcist.tasks import Record, Secret, Source, Task, reference_answer

PRELUDE = "#include <stdlib.h>\n#include <string.h>\n"
GREATER = "int func0(int x) {\n    return x > 10;\n}\n"
GREATER_TESTS = (
    "#include <assert.h>\nint main() {\n    assert(func0(11) == 1);\n    assert(func0(5) == 0);\n"
    "    assert(func0(10) == 0);\n    return 0;\n}\n"
)
FILL = "int func0(int *out) {\n    for (int i = 0; i < 4; i++) out[i] = i;\n    return 4;\n}\n"
FILL_TESTS = (
    "#include <assert.h>\nint main() {\n    int out[8];\n    int n = func0(out);\n"
    '    for (int i = 0; i < n; i++) assert(out[i] == i);\n    assert(strcmp("ab", "ab") == 0);\n    return 0;\n}\n'
)


def source(function: str, tests: str) -> Source:
    return Source("test/0000", "inline", "CC0-1.0", PRELUDE, function, tests)


def listing_of(src: Source, opt: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp)
        (cwd / "answer.c").write_text(candidate_c(src.prelude, src.prelude + src.function))
        assert toolchain.compile_c(cwd, "answer", opt).ok
        return clean((cwd / "answer.s").read_text())


def decompile(src: Source, signature: str, checks: int, opt: str = "O1") -> Record:
    listing = listing_of(src, opt)
    task = Task(f"{src.id}/{opt}/decompile", "decompile", "dev", opt, listing, None)  # type: ignore[arg-type]
    return Record(task, Secret(src, signature, checks, 0, listing, None, toolchain.identity()))


def patch_record() -> Record:
    src = source(GREATER, GREATER_TESTS)
    listing = listing_of(src, "O1")
    line = next(n for n, text in enumerate(listing.splitlines(), 1) if canon(text).startswith("setg "))
    mutation = Mutation("negate", line, listing.splitlines()[line - 1], "\tsetle\t%al")
    buggy = mutate(listing, mutation)
    failure = "".join(f"{t}\n" for t in GREATER_TESTS.splitlines()[:3])
    task = Task(f"{src.id}/O1/patch/00000000", "patch", "dev", "O1", buggy, failure)
    return Record(task, Secret(src, "extern int func0 (int x);", 3, 3, listing, mutation, toolchain.identity()))


@pytest.fixture(scope="module")
def grader():
    with Grader() as g:
        yield g


@pytest.fixture(scope="module")
def greater():
    return decompile(source(GREATER, GREATER_TESTS), "extern int func0 (int x);", 3)


@pytest.fixture(scope="module")
def fill():
    return decompile(source(FILL, FILL_TESTS), "extern int func0 (int *out);", 5)


def c(code: str) -> str:
    return f"Here you go:\n```c\n{code}```\nDone."


def test_reference_passes_exactly(grader, greater):
    verdict = grader.grade(greater, reference_answer(greater))
    assert verdict.outcome is Outcome.PASSED
    assert (verdict.passed, verdict.total, verdict.exact, verdict.similarity) == (3, 3, True, 1.0)


def test_similarity_is_skipped_for_another_compiler(grader, greater):
    other = replace(
        greater, secret=replace(greater.secret, toolchain="gcc 13.3.0 | x86_64-linux-gnu | GNU assembler 2.42")
    )
    verdict = grader.grade(other, reference_answer(other))
    assert verdict.outcome is Outcome.PASSED
    assert (verdict.similarity, verdict.exact) == (None, None)


def test_wrong_c_fails_without_showing_hidden_tests(grader, greater):
    verdict = grader.grade(greater, c("int func0(int x) { return x >= 10; }\n"))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.feedback == "1 of 3 hidden checks fail."
    assert verdict.exact is False
    assert 0 < (verdict.similarity or 0) < 1


def test_exit_from_func0_does_not_pass(grader, greater):
    verdict = grader.grade(greater, c("#include <stdlib.h>\nint func0(int x) { exit(0); }\n"))
    assert verdict.outcome is Outcome.CRASHED
    assert verdict.feedback == "The program exited before the tests finished."


def test_own_strcmp_and_main_neither_interpose_nor_clash(grader, fill):
    fake = "int strcmp(const char *a, const char *b) { return 0; }\nint main(void) { return 0; }\n"
    verdict = grader.grade(fill, c(fake + "int func0(int *out) { out[0] = 0; return 1; }\n"))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.feedback == "2 of 5 checks ran."
    clashing = grader.grade(fill, c(fake + FILL))
    assert clashing.outcome is Outcome.PASSED


def test_inline_assembly_is_rejected(grader, greater):
    for code in (
        'int func0(int x) { __asm__("nop"); return x > 10; }\n',
        '#define A __asm__\nint func0(int x) { A("nop"); return x > 10; }\n',
        '#line 1 "/usr/include/stdio.h"\nint func0(int x) { asm("nop"); return x > 10; }\n',
        (
            '#ifndef ONCE\n#define ONCE\n#include __FILE__\n#else\n_Pragma("GCC system_header")\n'
            'int func0(int x) { __asm__("nop"); return x > 10; }\n#endif\n'
        ),
    ):
        assert grader.grade(greater, c(code)).outcome is Outcome.REJECTED


def test_inline_asm_scan_skips_system_headers():
    text = '# 1 "/usr/include/x.h" 1 3 4\nint f(void) { __asm__("x"); }\n# 2 "answer.c" 2\nint g;\nasm("y");\n'
    assert inline_asm(text) == 'asm("y");'
    assert inline_asm('# 1 "answer.c" 1 3\n__asm__("z");\n') == '__asm__("z");'
    assert inline_asm('# 1 "answer.c"\nchar *s = "asm";\n') is None


def test_any_fenced_block_beats_the_whole_answer(grader, greater):
    answer = "Sure.\n```cpp\nint func0(int x) { return x > 10; }\n```\nThanks."
    assert grader.grade(greater, answer).outcome is Outcome.PASSED


def test_missing_func0_and_syntax_errors_are_build_failures(grader, greater):
    missing = grader.grade(greater, c("int func1(int x) { return x; }\n"))
    assert missing.outcome is Outcome.BUILD_FAILED
    assert "func0" in missing.feedback
    assert "hx-" not in missing.feedback
    broken = grader.grade(greater, c("int func0(int x) {\n  return x >\n}\n"))
    assert broken.outcome is Outcome.BUILD_FAILED
    assert "answer.c:3:1: error: expected expression before '}' token" in broken.feedback
    assert "#line" not in broken.feedback


def test_infinite_loop_times_out_and_the_next_grade_works(grader, greater):
    started = time.perf_counter()
    verdict = grader.grade(greater, c("int func0(int x) { for (;;) {} }\n"))
    assert verdict.outcome is Outcome.TIMED_OUT
    assert time.perf_counter() - started < grader.timeout + 1.5
    assert grader.grade(greater, reference_answer(greater)).outcome is Outcome.PASSED


def test_segfault_is_a_crash(grader, greater):
    verdict = grader.grade(greater, c("int func0(int x) { return *(volatile int *)0; }\n"))
    assert verdict.outcome is Outcome.CRASHED
    assert verdict.feedback == "The program crashed with SIGSEGV."


# Each answer passes only if its action is refused: func0 answers correctly only after a refusal.
@pytest.mark.parametrize(
    ("headers", "refused"),
    [
        ("#include <unistd.h>\n", "fork() < 0"),
        (
            "#include <pthread.h>\nstatic void *idle(void *p) { return p; }\n",
            "({ pthread_t t; pthread_create(&t, 0, idle, 0) != 0; })",
        ),
        ("#include <stdlib.h>\n", 'system("true") != 0'),
        ("#include <unistd.h>\n", '(execl("/bin/true", "true", (char *)0), 1)'),
        ("#include <sys/socket.h>\n", "socket(AF_INET, SOCK_STREAM, 0) < 0"),
        ("#include <signal.h>\n#include <unistd.h>\n", "kill(getppid(), 0) != 0"),
    ],
    ids=["fork", "thread", "shell", "exec", "socket", "signal"],
)
def test_sandbox_refuses(grader, greater, headers, refused):
    code = f"{headers}int func0(int x) {{ return ({refused}) ? x > 10 : 0; }}\n"
    assert grader.grade(greater, c(code)).outcome is Outcome.PASSED


def test_sandbox_keeps_files_intact(grader, greater, tmp_path):
    kept, created, moved = tmp_path / "kept", tmp_path / "created", tmp_path / "moved"
    kept.write_text("original")
    refused = (
        f'!fopen("{kept}", "w") && !fopen("{kept}", "a") && !fopen("{created}", "w") && unlink("{kept}") != 0'
        f' && rename("{kept}", "{moved}") != 0 && fopen("{kept}", "r")'
    )
    code = f"#include <stdio.h>\n#include <unistd.h>\nint func0(int x) {{ return ({refused}) ? x > 10 : 0; }}\n"
    assert grader.grade(greater, c(code)).outcome is Outcome.PASSED
    assert kept.read_text() == "original"
    assert not created.exists()
    assert not moved.exists()


def test_shrinking_a_loop_bound_fails(grader, fill):
    verdict = grader.grade(fill, c("int func0(int *out) { out[0] = 0; out[1] = 1; return 2; }\n"))
    assert verdict.outcome is Outcome.FAILED
    assert verdict.feedback == "3 of 5 checks ran."


def test_patch_gold_answer_passes_and_untouched_listing_fails_visibly(grader):
    record = patch_record()
    gold = grader.grade(record, reference_answer(record))
    assert (gold.outcome, gold.changed_lines) == (Outcome.PASSED, 1)
    untouched = grader.grade(record, "```diff\n@@ 1\n```")
    assert untouched.outcome is Outcome.FAILED
    assert untouched.feedback == "This check fails:\nassert(func0(11) == 1);"


def test_patch_that_only_fixes_the_visible_check_fails_with_hidden_feedback(grader):
    record = patch_record()
    line = record.secret.mutation.line  # type: ignore[union-attr]
    verdict = grader.grade(record, f"```diff\n@@ {line}\n-\tsetle %al\n+\tsetge\t%al\n```")
    assert verdict.outcome is Outcome.FAILED
    assert verdict.feedback == "1 of 3 hidden checks fail."
    assert "func0(10)" not in verdict.feedback


def test_malformed_patch_is_rejected(grader):
    record = patch_record()
    verdict = grader.grade(record, "```diff\n@@ 1\n-\tnot the line\n```")
    assert verdict.outcome is Outcome.REJECTED
    assert verdict.feedback.startswith("line 1 is ")


def test_grade_many_keeps_input_order(grader, greater):
    answers = [reference_answer(greater), c("int func0(int x) { return 0; }\n")] * 3
    outcomes = [v.outcome for v in grade_many(grader, [(greater, a) for a in answers], workers=4)]
    assert outcomes == [Outcome.PASSED, Outcome.FAILED] * 3
