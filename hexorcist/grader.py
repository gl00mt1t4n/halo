"""The grader: test harness, sandboxed check runs, verdicts for decompile and patch answers, and its CLI."""

import argparse
import hashlib
import re
import secrets
import signal
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Self

from hexorcist import toolchain
from hexorcist.asm import PatchError, apply_patch, changed_lines, clean, instructions, similarity
from hexorcist.tasks import Record, Source, read_jsonl, reference_answer

RUN_TIMEOUT = 2.0
FEEDBACK_LINES = 20
ASSERT = re.compile(r"\bassert\s*\(")
MAIN = re.compile(r"\bmain\s*\(")
FENCE = re.compile(r"^```[ \t]*([\w+-]*)[^\n]*\n(.*?)^```", re.DOTALL | re.MULTILINE)
INLINE_ASM = re.compile(r"\b(asm|__asm|__asm__)\b")
STRING = re.compile(r'"(?:\\.|[^"\\])*"' + r"|'(?:\\.|[^'\\])*'")
LINE_MARKER = re.compile(r'^# (\d+) "((?:\\.|[^"\\])*)"')
# A candidate could relabel its own lines as a system header with these and hide inline assembly.
FORGED_MARKER = re.compile(r"^\s*#\s*(line\b|\d|pragma\s+GCC\s+system_header)", re.MULTILINE)
DECOMPILE_FENCES = ("c", "C", "")
PATCH_FENCES = ("diff", "patch", "asm", "")
CANDIDATE = "answer"

# Raw syscalls: a candidate cannot interpose on them the way it could on printf or write.
RUNTIME = r"""
static void hx_emit(const char *s, long n) {
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(1L), "D"(1L), "S"(s), "d"(n) : "rcx", "r11", "memory");
    (void)r;
}
static void hx_record(char kind, int line, int ok) {
    static const char tag[] = "\nHX" HX_NONCE " ";
    char buf[64], digits[12];
    int n = 0, d = 0;
    for (const char *p = tag; *p; p++) buf[n++] = *p;
    buf[n++] = kind;
    if (kind == 'C') {
        buf[n++] = ' ';
        do digits[d++] = (char)('0' + line % 10); while ((line /= 10) > 0);
        while (d) buf[n++] = digits[--d];
        buf[n++] = ' ';
        buf[n++] = ok ? '1' : '0';
    }
    buf[n++] = '\n';
    hx_emit(buf, n);
}
static void hx_check(int ok, int line) { hx_record('C', line, ok); }
#define HX_CHECK(...) hx_check(!!(__VA_ARGS__), __LINE__)
"""


class HarnessError(RuntimeError):
    """The test harness does not build: a broken record or toolchain, never a model failure."""


class Outcome(StrEnum):
    PASSED = "passed"
    REJECTED = "rejected"
    BUILD_FAILED = "build_failed"
    FAILED = "failed"
    CRASHED = "crashed"
    TIMED_OUT = "timed_out"


@dataclass(frozen=True, slots=True)
class Run:
    results: tuple[tuple[int, bool], ...]  # (test line, ok) per executed check, in order
    completed: bool
    status: int | None
    signal: int | None
    timed_out: bool
    build_error: str | None  # harness or link errors; the binary never ran


@dataclass(frozen=True, slots=True)
class Verdict:
    outcome: Outcome
    passed: int
    total: int
    feedback: str
    changed_lines: int | None
    similarity: float | None
    exact: bool | None


def extract(answer: str, fences: tuple[str, ...]) -> str:
    """Last block in a preferred language, else the last fenced block of any language, else the whole answer."""
    blocks = FENCE.findall(answer)
    preferred = [body for lang, body in blocks if lang in fences]
    return preferred[-1] if preferred else blocks[-1][1] if blocks else answer


def candidate_c(prelude: str, code: str) -> str:
    """Build the candidate translation unit: the prelude's includes, then the answer with its own line numbers."""
    includes = "".join(line + "\n" for line in prelude.splitlines() if line.lstrip().startswith("#include"))
    return f'{includes}#line 1 "{CANDIDATE}.c"\n{code.rstrip()}\n'


def inline_asm(preprocessed: str) -> str | None:
    """Return the first candidate-attributed line of a `.i` file that holds inline assembly."""
    # By file name, not system-header flags: `#include __FILE__` plus `_Pragma("GCC system_header")` sets the flags.
    ours = False
    for line in preprocessed.splitlines():
        marker = LINE_MARKER.match(line)
        if marker:
            ours = marker.group(2) == f"{CANDIDATE}.c"
        elif ours and INLINE_ASM.search(STRING.sub('""', line)):
            return line.strip()
    return None


def harness_c(source: Source, signature: str, nonce: str) -> str:
    tests = MAIN.sub("hx_main(", ASSERT.sub("HX_CHECK(", source.tests), count=1)
    return (
        f'{source.prelude}\n{signature}\n#define HX_NONCE "{nonce}"\n{RUNTIME}\n#line 1 "test.c"\n{tests}'
        "\nint main(void) { hx_main(); hx_record('E', 0, 1); return 0; }\n"
    )


def _trim(output: str, cwd: Path) -> str:
    lines = output.replace(f"{cwd}/", "").splitlines()
    return "\n".join(lines[:FEEDBACK_LINES] + (["..."] if len(lines) > FEEDBACK_LINES else []))


class Grader:
    """Grades answers against records; reuse one instance (and its compiled harnesses) across threads."""

    def __init__(self, timeout: float = RUN_TIMEOUT) -> None:
        self.timeout = timeout
        self.nonce = secrets.token_hex(8)
        self.record = re.compile(rf"^HX{self.nonce} (?:C (\d+) ([01])|(E))$", re.MULTILINE)
        self._dir = tempfile.TemporaryDirectory(prefix="hx-grader-")
        self._lock = threading.Lock()
        self._harnesses: dict[str, Future[toolchain.Tool]] = {}

    def close(self) -> None:
        self._dir.cleanup()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _harness(self, source: Source, signature: str, *, sanitize: bool) -> Path:
        text = harness_c(source, signature, self.nonce)
        key = hashlib.sha256(f"{sanitize}:{text}".encode()).hexdigest()[:16]
        with self._lock:
            future = self._harnesses.get(key)
            owner = future is None
            if future is None:
                future = self._harnesses[key] = Future()
        cwd = Path(self._dir.name)
        if owner:
            try:
                extra = toolchain.SANITIZE if sanitize else ()
                # Compile via stdin so the nonce and hidden tests never exist as readable source on disk.
                future.set_result(toolchain.compile_c_stdin(cwd, text, key, "O1" if sanitize else "O0", extra))
            except BaseException as error:  # waiting threads must see the failure, not block forever
                future.set_exception(error)
                raise
        built = future.result()
        if not built.ok:
            raise HarnessError(f"{source.id}: the test harness does not build:\n{built.output}")
        return cwd / f"{key}.o"

    def link_checks(self, source: Source, signature: str, obj: Path, *, sanitize: bool = False) -> str | None:
        """Link `obj` with the harness into `test` beside it; return link errors, or None."""
        harness = self._harness(source, signature, sanitize=sanitize)
        cwd = obj.parent
        linked = toolchain.link(cwd, [obj.name, str(harness)], "test", toolchain.SANITIZE if sanitize else ())
        return None if linked.ok else _trim(linked.output.replace(str(harness), "harness.o"), cwd)

    def reads_bad_memory(self, source: Source, signature: str, obj: Path) -> bool:
        """Whether Valgrind sees `obj` act on uninitialised or invalid memory under the tests.

        Such reads change with the memory layout, so a task built on one would grade differently run to run.
        Static linking: Valgrind cannot start on Arch's stripped dynamic loader.
        """
        harness = self._harness(source, signature, sanitize=False)
        cwd = obj.parent
        if not toolchain.link(cwd, [obj.name, str(harness)], "memcheck", ("-static",)).ok:
            return True
        return not toolchain.tool(["valgrind", "-q", "--error-exitcode=99", "./memcheck"], cwd).ok

    def run_checks(self, source: Source, signature: str, obj: Path, *, sanitize: bool = False) -> Run:
        error = self.link_checks(source, signature, obj, sanitize=sanitize)
        if error is not None:
            return Run(results=(), completed=False, status=None, signal=None, timed_out=False, build_error=error)
        return self.run_linked(obj.parent / "test", sanitize=sanitize)

    def run_linked(self, exe: Path, *, sanitize: bool = False) -> Run:
        ran = toolchain.run(exe, self.timeout, asan=sanitize)
        results, completed = [], False
        for line, ok, end in self.record.findall(ran.report):
            if end:
                completed = True
            else:
                results.append((int(line), ok == "1"))
        return Run(tuple(results), completed, ran.status, ran.signal, ran.timed_out, build_error=None)

    def grade(self, record: Record, answer: str) -> Verdict:
        with tempfile.TemporaryDirectory(prefix="hx-grade-") as tmp:
            cwd = Path(tmp)
            if record.task.kind == "decompile":
                return self._decompile(record, extract(answer, DECOMPILE_FENCES), cwd)
            return self._patch(record, extract(answer, PATCH_FENCES), cwd)

    def _decompile(self, record: Record, code: str, cwd: Path) -> Verdict:
        if FORGED_MARKER.search(code):
            return _early(record, Outcome.REJECTED, "#line, line markers and system_header pragmas are not allowed")
        (cwd / f"{CANDIDATE}.c").write_text(candidate_c(record.secret.source.prelude, code))
        # Plain output: the caret excerpt would quote the physical file, not the answer's own line.
        built = toolchain.compile_c(cwd, CANDIDATE, record.task.opt, ("-fdiagnostics-plain-output",))
        if not built.ok:
            return _early(record, Outcome.BUILD_FAILED, _trim(built.output, cwd))
        found = inline_asm((cwd / f"{CANDIDATE}.i").read_text(errors="replace"))
        if found:
            return _early(record, Outcome.REJECTED, f"inline assembly is not allowed: {found}")
        listing = clean((cwd / f"{CANDIDATE}.s").read_text(errors="replace"))
        scores: tuple[float | None, bool | None] = (None, None)
        # Another compiler turns even the original C into other assembly, so the score would measure the compiler.
        if record.secret.toolchain == toolchain.identity():
            scores = (similarity(listing, record.task.asm), instructions(listing) == instructions(record.task.asm))
        return self._verdict(record, cwd, changed=None, scores=scores)

    def _patch(self, record: Record, patch: str, cwd: Path) -> Verdict:
        try:
            listing = apply_patch(record.task.asm, patch)
        except PatchError as error:
            return _early(record, Outcome.REJECTED, str(error))
        changed = changed_lines(record.task.asm, listing)
        built = toolchain.assemble(cwd, CANDIDATE, listing)
        if not built.ok:
            return _early(record, Outcome.BUILD_FAILED, _trim(built.output, cwd), changed=changed)
        return self._verdict(record, cwd, changed=changed, scores=(None, None))

    def _verdict(
        self, record: Record, cwd: Path, *, changed: int | None, scores: tuple[float | None, bool | None]
    ) -> Verdict:
        localized = toolchain.localize(cwd, f"{CANDIDATE}.o")
        if not localized.ok:
            return _early(record, Outcome.BUILD_FAILED, _trim(localized.output, cwd), changed=changed)
        run = self.run_checks(record.secret.source, record.secret.signature, cwd / f"{CANDIDATE}.o")
        outcome, feedback = judge(record, run, self.timeout)
        passed = sum(ok for _, ok in run.results)
        return Verdict(outcome, passed, record.secret.checks, feedback, changed, scores[0], scores[1])


def _early(record: Record, outcome: Outcome, feedback: str, *, changed: int | None = None) -> Verdict:
    return Verdict(outcome, 0, record.secret.checks, feedback, changed, None, None)


def judge(record: Record, run: Run, timeout: float) -> tuple[Outcome, str]:
    """Turn a run into an outcome and the feedback a model may see; hidden test text never leaves here."""
    if run.build_error is not None:
        return Outcome.BUILD_FAILED, run.build_error
    if run.timed_out:
        return Outcome.TIMED_OUT, f"The tests did not finish within {timeout:g} s."
    failure = _failure(record, run)
    if failure:
        return Outcome.FAILED, failure
    if not run.completed:
        crash = f"crashed with {signal.Signals(run.signal).name}" if run.signal else "exited before the tests finished"
        return Outcome.CRASHED, f"The program {crash}."
    return Outcome.PASSED, f"All {record.secret.checks} checks pass."


def _failure(record: Record, run: Run) -> str | None:
    total = record.secret.checks
    failed = [line for line, ok in run.results if not ok]
    if failed and failed[0] <= record.secret.visible_through:
        return "This check fails:\n" + record.secret.source.tests.splitlines()[failed[0] - 1].strip()
    if failed:
        return f"{len(failed)} of {total} hidden checks fail."
    if run.completed and len(run.results) != total:
        return f"{len(run.results)} of {total} checks ran."
    return None


def grade_many(grader: Grader, items: Iterable[tuple[Record, str]], workers: int) -> list[Verdict]:
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda item: grader.grade(*item), items))


STUB = "long func0(void) { return 0; }\n"
WRONG_ANSWER = f"```c\n{STUB}```\n"
UNTOUCHED_ANSWER = "```diff\n@@ 1\n```\n"


def hanging_answer(record: Record) -> str:
    if record.task.kind == "decompile":
        return "```c\nvoid func0(void) { for (;;) {} }\n```\n"
    start = record.task.asm.splitlines().index("func0:") + 2
    return f"```diff\n@@ {start}\n+.Lhx_hang:\n+\tjmp\t.Lhx_hang\n```\n"


def untouched_feedback(failure: str) -> str:
    """Return the feedback the untouched answer to a patch task with this `failure` excerpt must get."""
    return "This check fails:\n" + failure.splitlines()[-1].strip()


def _selfcheck_items(records: list[Record], hang: int) -> list[tuple[Record, str, Outcome, str | None]]:
    """(record, answer, expected outcome, expected feedback or None) for every probe of a self-check."""
    items: list[tuple[Record, str, Outcome, str | None]] = []
    for i, record in enumerate(records):
        items.append((record, reference_answer(record), Outcome.PASSED, None))
        if record.task.failure is None:
            items.append((record, WRONG_ANSWER, Outcome.FAILED, None))
        else:
            items.append((record, UNTOUCHED_ANSWER, Outcome.FAILED, untouched_feedback(record.task.failure)))
        if i < hang:
            items.append((record, hanging_answer(record), Outcome.TIMED_OUT, None))
    return items


def selfcheck(path: Path, limit: int | None, hang: int, workers: int) -> int:
    records = read_jsonl(path)[:limit]
    items = _selfcheck_items(records, hang)
    started = time.perf_counter()
    with Grader() as grader:
        verdicts = grade_many(grader, ((r, a) for r, a, _, _ in items), workers)
    mismatches = 0
    for (record, _, outcome, feedback), verdict in zip(items, verdicts, strict=True):
        # The wrong decompile answer only has to not pass; how it fails depends on the function.
        wrong_ok = outcome is Outcome.FAILED and feedback is None and verdict.outcome is not Outcome.PASSED
        if not wrong_ok and (verdict.outcome is not outcome or (feedback and verdict.feedback != feedback)):
            mismatches += 1
            print(f"MISMATCH {record.task.id}: expected {outcome}, got {verdict.outcome}: {verdict.feedback}")
    counts = Counter(v.outcome.value for v in verdicts)
    print(
        f"{len(records)} records, {len(items)} probes in {time.perf_counter() - started:.1f} s: {dict(sorted(counts.items()))}"
    )
    print(f"mismatches: {mismatches}")
    return int(mismatches > 0)


def _baseline(record: Record, cwd: Path) -> None:
    source = record.secret.source
    if record.task.kind == "decompile":
        (cwd / "all.c").write_text(source.prelude + source.function + source.tests)
        toolchain.tool(["gcc", f"-{record.task.opt}", *toolchain.FLAGS, "-pie", "all.c", "-o", "all", "-lm"], cwd)
    else:
        # The reference, not the buggy listing: some mutants hang, and the baseline must time passing work.
        toolchain.assemble(cwd, "listing", record.secret.reference)
        (cwd / "tests.c").write_text(f"{source.prelude}{record.secret.signature}\n{source.tests}")
        toolchain.tool(["gcc", "-O0", *toolchain.FLAGS, "-pie", "tests.c", "listing.o", "-o", "all", "-lm"], cwd)
    toolchain.run(cwd / "all", RUN_TIMEOUT)


def _timed(work: Callable[..., object], *args: object) -> float:
    started = time.perf_counter()
    work(*args)
    return time.perf_counter() - started


def _quantiles(samples: list[float]) -> tuple[float, float]:
    cuts = statistics.quantiles(samples, n=20, method="inclusive")
    return statistics.median(samples), cuts[18]


def bench(path: Path, limit: int | None) -> int:
    baseline, cold, warm = [], [], []
    for record in read_jsonl(path)[:limit]:
        answer = reference_answer(record)
        with tempfile.TemporaryDirectory(prefix="hx-bench-") as tmp:
            baseline.append(_timed(_baseline, record, Path(tmp)))
        with Grader() as grader:
            cold.append(_timed(grader.grade, record, answer))
            warm.append(_timed(grader.grade, record, answer))
    rows = {"baseline": _quantiles(baseline), "grader cold": _quantiles(cold), "grader warm": _quantiles(warm)}
    for name, (p50, p95) in rows.items():
        print(f"{name:12} p50 {p50 * 1000:7.1f} ms  p95 {p95 * 1000:7.1f} ms")
    ratio = rows["grader cold"][1] / rows["baseline"][1]
    print(f"{len(baseline)} records; cold p95 / baseline p95 = {ratio:.2f} (limit 2.00)")
    return int(ratio > 2)  # noqa: PLR2004


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hexorcist.grader")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("selfcheck", help="every reference passes, every broken answer does not")
    check.add_argument("data", type=Path)
    check.add_argument("--limit", type=int)
    check.add_argument("--hang", type=int, default=0)
    check.add_argument("--workers", type=int, default=8)
    timing = commands.add_parser("bench", help="grader latency against a plain gcc build and run")
    timing.add_argument("data", type=Path)
    timing.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.command == "selfcheck":
        return selfcheck(args.data, args.limit, args.hang, args.workers)
    return bench(args.data, args.limit)


if __name__ == "__main__":
    sys.exit(main())
