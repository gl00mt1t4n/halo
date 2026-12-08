"""Task data shapes, their JSONL form, prompts, and gold answers."""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from hexorcist.asm import Mutation

Kind = Literal["decompile", "patch"]
Split = Literal["train", "dev", "release"]
Opt = Literal["O0", "O1", "O2", "O3"]

SYSTEM_PROMPT = (
    "You are an x86-64 C decompiler. Output only the complete, compilable C source of func0 "
    "(with any required #include lines, macros, or helper functions) inside one ```c block, with no explanation."
)
_STRING_OR_COMMENT = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/', re.DOTALL)
_ASSERT_INCLUDE = re.compile(r"^\s*#\s*include\s*<assert\.h>\s*$")
_ASSERT_CALL = re.compile(r"\bassert\s*\(")


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    origin: str
    license: str
    prelude: str
    function: str
    tests: str


@dataclass(frozen=True, slots=True)
class Task:
    id: str
    kind: Kind
    split: Split
    opt: Opt
    asm: str
    failure: str | None


@dataclass(frozen=True, slots=True)
class Secret:
    source: Source
    signature: str
    checks: int
    visible_through: int
    reference: str
    mutation: Mutation | None
    toolchain: str


@dataclass(frozen=True, slots=True)
class Record:
    task: Task
    secret: Secret


def _parse(line: str) -> Record:
    raw = json.loads(line)
    task = Task(**raw["task"])
    secret: dict[str, Any] = raw["secret"]
    mutation = secret.pop("mutation")
    record = Record(
        task=task,
        secret=Secret(
            source=Source(**secret.pop("source")),
            mutation=None if mutation is None else Mutation(**mutation),
            **secret,
        ),
    )
    for value, domain in ((task.kind, Kind), (task.split, Split), (task.opt, Opt)):
        if value not in get_args(domain):
            raise ValueError(f"{task.id}: {value!r} is not one of {get_args(domain)}")
    patch = task.kind == "patch"
    flags = (task.failure is not None, record.secret.mutation is not None, "/patch/" in task.id)
    if any(flag != patch for flag in flags):
        raise ValueError(f"{task.id}: kind {task.kind!r} disagrees with its failure, mutation or id")
    if not patch and (record.secret.visible_through or task.asm != record.secret.reference):
        raise ValueError(f"{task.id}: a decompile task shows no checks and its listing is the reference")
    return record


def read_jsonl(path: Path) -> list[Record]:
    return [_parse(line) for line in path.read_text().splitlines()]


def write_jsonl(path: Path, records: list[Record]) -> None:
    lines = (json.dumps(asdict(r), sort_keys=True) + "\n" for r in sorted(records, key=lambda r: r.task.id))
    path.write_text("".join(lines))


def prompt(task: Task) -> str:
    origin = f"gcc -{task.opt} compiled a C function, func0, to this x86-64 assembly"
    if task.kind == "decompile":
        return (
            f"{origin}:\n\n```asm\n{task.asm}```\n\n"
            "Decompile it into compilable C for func0 (including any needed #include lines, macros, or helper "
            "functions) in one ```c block. Output only the code block."
        )
    listing = "".join(f"{n:>4}\t{line}\n" for n, line in enumerate(task.asm.splitlines(), 1))
    return (
        f"{origin}, and then a bug was introduced into the assembly. The last check in this test excerpt fails:\n\n"
        f"```c\n{task.failure}```\n\nListing:\n\n```asm\n{listing}```\n\n"
        "Fix it with the smallest edit, as a patch in one ```diff block. "
        "Each hunk starts with `@@ N` (N = the listing line it starts at), followed by `-line` to remove, "
        "` line` to keep and `+line` to insert before the next listing line."
    )


def strip_c_comments(code: str) -> str:
    """Remove C line and block comments outside string/char literals."""
    return _STRING_OR_COMMENT.sub(lambda m: m.group() if m.group()[0] in "\"'" else "", code)


def clean_c_target(prelude: str, function: str) -> str:
    """Clean reference C for SFT: strip comments and unused `#include <assert.h>` test-harness artifacts."""
    body = strip_c_comments(function)
    uses_assert = bool(_ASSERT_CALL.search(body))
    prelude_lines = [
        line
        for line in strip_c_comments(prelude).splitlines()
        if line.strip() and (uses_assert or not _ASSERT_INCLUDE.match(line))
    ]
    body_lines = [line.rstrip() for line in body.splitlines() if line.strip()]
    return "".join(line.rstrip() + "\n" for line in [*prelude_lines, *body_lines])


def reference_answer(record: Record) -> str:
    mutation = record.secret.mutation
    if mutation is None:
        source = record.secret.source
        return f"```c\n{source.prelude}{source.function}```\n"
    remove = "" if mutation.after is None else f"-{mutation.after}\n"
    return f"```diff\n@@ {mutation.line}\n{remove}+{mutation.before}\n```\n"


def sft_answer(record: Record) -> str:
    """Clean C answer for SFT training (no comments or unused assert.h)."""
    source = record.secret.source
    return f"```c\n{clean_c_target(source.prelude, source.function)}```\n"
