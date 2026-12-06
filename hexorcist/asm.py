"""Assembly text: cleaning gcc listings, canonical lines, mutations, the patch answer format, and similarity."""

import difflib
import re
from collections.abc import Iterable
from dataclasses import dataclass

STRING = re.compile(r'"(?:\\.|[^"\\])*"')
LABEL_DEF = re.compile(r"^\s*([^\s:#\"]+):")
LOCAL = re.compile(r"\.L\w+")
DROPPED = re.compile(r"\s*\.(file|ident|type|size|cfi_\w+)\b")
GNU_STACK = re.compile(r"\s*\.section\s+\.note\.GNU-stack\b")
IMMEDIATE = re.compile(r"\$(-?\d+)\b(?!\()")
SCALED = re.compile(r"(-?\d*)\((%\w+)?,\s*(%\w+),\s*([248])\)")
NUMBER = re.compile(r"\d+")
LINE_NUMBER = re.compile(r"^\s*\d+(?:\t|\s+)(?=\S)")

CC_INVERSE = {"e": "ne", "l": "ge", "le": "g", "b": "ae", "be": "a", "s": "ns", "p": "np"}
CC_INVERSE |= {v: k for k, v in CC_INVERSE.items()}
CC_BOUNDARY = {"l": "le", "g": "ge", "b": "be", "a": "ae"}
CC_BOUNDARY |= {v: k for k, v in CC_BOUNDARY.items()}
CC_SIGNEDNESS = {"l": "b", "le": "be", "g": "a", "ge": "ae"}
CC_SIGNEDNESS |= {v: k for k, v in CC_SIGNEDNESS.items()}
CC_TABLES = (("negate", CC_INVERSE), ("boundary", CC_BOUNDARY), ("signedness", CC_SIGNEDNESS))
CC_HEAD = re.compile(r"^(j|set|cmov)")
ARITH = {
    "add": ("sub",),
    "sub": ("add",),
    "inc": ("dec",),
    "dec": ("inc",),
    "and": ("or",),
    "or": ("and",),
    "shl": ("shr",),
    "sal": ("shr",),
    "shr": ("shl", "sar"),
    "sar": ("shr",),
}
SUFFIXES = ("b", "w", "l", "q")
DROPPABLE = {"add", "sub", "inc", "dec", "imul", "neg", "and", "or", "xor", "shl", "sal", "shr", "sar"}
FRAME = {"%rsp", "%rbp", "%esp", "%ebp", "%sp", "%bp"}
FRAME_MNEMONIC = re.compile(r"^(push|pop|call|ret|leave|enter)[a-z]?$")


@dataclass(frozen=True, slots=True)
class Mutation:
    operator: str
    line: int
    before: str
    after: str | None


class PatchError(ValueError):
    pass


def canon(line: str) -> str:
    """Strip `#` comments outside strings, collapse whitespace, and drop spaces around commas."""
    out = []
    pos = 0
    for match in [*STRING.finditer(line), None]:
        end = match.start() if match else len(line)
        code, hashed, _ = line[pos:end].partition("#")
        out.append(re.sub(r"\s*,\s*", ",", re.sub(r"\s+", " ", code)))
        if hashed or match is None:
            break
        out.append(match.group())
        pos = match.end()
    return "".join(out).strip()


def _strip_strings(line: str) -> str:
    return STRING.sub('""', line)


def clean(gcc_s: str) -> str:
    lines = [
        line.rstrip()
        for line in gcc_s.splitlines()
        if canon(line) and not DROPPED.match(line) and not GNU_STACK.match(line)
    ]
    used = set()
    for line in lines:
        code = _strip_strings(canon(line))
        definition = LABEL_DEF.match(code)
        used.update(LOCAL.findall(code[definition.end() :] if definition else code))
    return "".join(
        line + "\n"
        for line in lines
        if not ((d := LABEL_DEF.match(line)) and d.group(1).startswith(".L") and d.group(1) not in used)
    )


def _split(code: str) -> tuple[str, list[str]]:
    mnemonic, _, rest = code.partition(" ")
    operands, depth, start = [], 0, 0
    for i, ch in enumerate(rest):
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            operands.append(rest[start:i])
            start = i + 1
    if rest:
        operands.append(rest[start:])
    return mnemonic, operands


def _render(mnemonic: str, operands: list[str]) -> str:
    return f"\t{mnemonic}\t{', '.join(operands)}" if operands else f"\t{mnemonic}"


def is_instruction(code: str) -> bool:
    return bool(code) and not code.startswith(".") and not code.endswith(":")


def _mutable(code: str) -> bool:
    if not is_instruction(code):
        return False
    mnemonic, operands = _split(code)
    return not FRAME_MNEMONIC.match(mnemonic) and not (operands and operands[-1] in FRAME)


def _sized(mnemonic: str, known: Iterable[str]) -> tuple[str, str] | None:
    """Split an AT&T mnemonic into a known base and its optional size suffix."""
    if mnemonic in known:
        return mnemonic, ""
    if mnemonic[-1:] in SUFFIXES and mnemonic[:-1] in known:
        return mnemonic[:-1], mnemonic[-1]
    return None


def _condition(mnemonic: str, operands: list[str]) -> list[tuple[str, str | None]]:
    head = CC_HEAD.match(mnemonic)
    parts = _sized(mnemonic[head.end() :], CC_INVERSE) if head else None
    if not head or not parts:
        return []
    cc, size = parts
    return [(op, _render(head.group() + table[cc] + size, operands)) for op, table in CC_TABLES if cc in table]


def _immediate(mnemonic: str, operands: list[str]) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    for i, operand in enumerate(operands):
        match = IMMEDIATE.fullmatch(operand)
        if match:
            value = int(match.group(1))
            out += [
                ("immediate", _render(mnemonic, [*operands[:i], f"${v}", *operands[i + 1 :]]))
                for v in (value + 1, value - 1)
            ]
    return out


def _arith(mnemonic: str, operands: list[str]) -> list[tuple[str, str | None]]:
    parts = _sized(mnemonic, ARITH)
    if not parts:
        return []
    base, size = parts
    return [("arith", _render(other + size, operands)) for other in ARITH[base]]


def _swap(mnemonic: str, operands: list[str]) -> list[tuple[str, str | None]]:
    if not _sized(mnemonic, {"cmp"}) or len(operands) != 2 or any(o.startswith("$") for o in operands):  # noqa: PLR2004
        return []
    return [("swap", _render(mnemonic, operands[::-1]))]


def _offset(mnemonic: str, operands: list[str]) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    for i, operand in enumerate(operands):
        match = SCALED.fullmatch(operand)
        if match:
            disp, base, index, scale = match.groups()
            for delta in (int(scale), -int(scale)):
                moved = f"{int(disp or 0) + delta}({base or ''},{index},{scale})"
                out.append(("offset", _render(mnemonic, [*operands[:i], moved, *operands[i + 1 :]])))
    return out


def _drop(mnemonic: str, operands: list[str]) -> list[tuple[str, str | None]]:
    parts = _sized(mnemonic, DROPPABLE)
    if not parts or (parts[0] == "xor" and len(set(operands)) == 1):
        return []
    return [("drop", None)]


OPERATORS = (_condition, _immediate, _arith, _swap, _offset, _drop)


def mutations(listing: str) -> list[Mutation]:
    out = []
    for number, line in enumerate(listing.splitlines(), 1):
        code = canon(line)
        if not _mutable(code):
            continue
        mnemonic, operands = _split(code)
        out += [
            Mutation(operator=op, line=number, before=line, after=after)
            for operator in OPERATORS
            for op, after in operator(mnemonic, operands)
        ]
    return out


def mutate(listing: str, mutation: Mutation) -> str:
    lines = listing.splitlines()
    lines[mutation.line - 1 : mutation.line] = [] if mutation.after is None else [mutation.after]
    return "".join(line + "\n" for line in lines)


def _added(text: str) -> str:
    code = _strip_strings(canon(text))
    if ";" in code:
        raise PatchError(f"added line {text.strip()!r} holds more than one statement")
    while definition := LABEL_DEF.match(code):
        if not definition.group(1).startswith(".L"):
            raise PatchError(f"added label {definition.group(1)!r} is not local; only .L labels may be added")
        code = code[definition.end() :].strip()
    if code.startswith("."):
        raise PatchError(f"added line {text.strip()!r} is a directive; only instructions and .L labels may be added")
    return text


def _hunk_start(header: str, cursor: int, size: int) -> int:
    start = NUMBER.search(header)
    if not start:
        raise PatchError(f"hunk header {header!r} has no line number")
    line = int(start.group())
    if line < cursor:
        raise PatchError(f"hunk at line {line} overlaps or precedes the previous hunk (it ended before line {cursor})")
    if not 1 <= line <= size + 1:
        raise PatchError(f"hunk at line {line} is out of range; the listing has {size} lines")
    return line


def _consume(raw: str, lines: list[str], cursor: int) -> str:
    """Check a removed or kept patch line against the listing line at the cursor and return the listing line."""
    if raw[0] not in "- \t":
        raise PatchError(f"line {raw!r} must start with '-', '+', ' ' or '@@'")
    if cursor > len(lines):
        raise PatchError(f"{raw!r} reaches past the end of the listing ({len(lines)} lines)")
    # A line starting with a tab is context copied without its leading space.
    text = raw if raw[0] == "\t" else LINE_NUMBER.sub("\t", raw[1:], count=1)
    if canon(text) != canon(lines[cursor - 1]):
        raise PatchError(f"line {cursor} is {lines[cursor - 1].strip()!r}, not {text.strip()!r}")
    return lines[cursor - 1]


def apply_patch(listing: str, patch: str) -> str:
    """Apply hunks to a listing; every removed or kept line must match the listing under `canon`."""
    lines = listing.splitlines()
    out: list[str] = []
    cursor = 0  # next listing line not yet copied; 0 until the first hunk
    for raw in patch.splitlines():
        if raw.startswith("@@"):
            line = _hunk_start(raw, max(cursor, 1), len(lines))
            out += lines[max(cursor, 1) - 1 : line - 1]
            cursor = line
        elif not raw.strip() or raw.startswith(("---", "+++")):
            continue
        elif not cursor:
            raise PatchError(f"line {raw!r} comes before the first @@ hunk header")
        elif raw[0] == "+":
            out.append(_added(LINE_NUMBER.sub("\t", raw[1:], count=1)))
        else:
            kept = _consume(raw, lines, cursor)
            if raw[0] != "-":
                out.append(kept)
            cursor += 1
    if not cursor:
        raise PatchError("no hunks: a patch needs at least one line starting with @@ and a line number")
    out += lines[cursor - 1 :]
    return "".join(line + "\n" for line in out)


def changed_lines(before: str, after: str) -> int:
    a = [canon(line) for line in before.splitlines()]
    b = [canon(line) for line in after.splitlines()]
    total = 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            total += max(i2 - i1, j2 - j1)
    return total


def instructions(listing: str) -> list[str]:
    names: dict[str, str] = {}

    def rename(match: re.Match[str]) -> str:
        return names.setdefault(match.group(), f".L{len(names)}")

    return [LOCAL.sub(rename, code) for line in listing.splitlines() if is_instruction(code := canon(line))]


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, instructions(a), instructions(b), autojunk=False).ratio()
