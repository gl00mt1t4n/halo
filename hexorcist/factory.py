"""The data factory: pinned sources, leak-free splits, validated references, and patch tasks from mutants."""

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any, TypedDict, get_args

import pyarrow as pa

from hexorcist import toolchain
from hexorcist.asm import Mutation, clean, instructions, mutate, mutations
from hexorcist.grader import (
    UNTOUCHED_ANSWER,
    Grader,
    HarnessError,
    Outcome,
    Run,
    candidate_c,
    grade_many,
    untouched_feedback,
)
from hexorcist.tasks import (
    SYSTEM_PROMPT,
    Opt,
    Record,
    Secret,
    Source,
    Split,
    Task,
    prompt,
    read_jsonl,
    sft_answer,
    write_jsonl,
)

DATASET = "LLM4Binary/decompile-eval"
REVISION = "b9271fae3c556e46948559f4176ffa6f8b4f9491"
LICENSE = "CC0-1.0"
RAW = Path("data/hexorcist/raw")
SHA256 = {
    "humaneval": "9134d4b6f83d251bac6d1175fe0d1ae5c797b568a13ebd5deb6ac11e607f102c",
    "mbpp": "e31d66e22da45ac441b17a2447e91962c13ebad3991ee3efebb2d38a246ebb92",
}
UPSTREAMS = {"humaneval": "openai/human-eval (MIT)", "mbpp": "google-research/mbpp (CC-BY-4.0)"}
# All of HumanEval stays held out, so HumanEval-Decompile scores stay comparable with LLM4Decompile.
FRACTIONS: dict[str, dict[Split, float]] = {
    "humaneval": {"dev": 0.5, "release": 0.5},
    "mbpp": {"train": 0.8, "dev": 0.1, "release": 0.1},
}
OPTS: tuple[Opt, ...] = get_args(Opt)
JACCARD_LIMIT = 0.8
NGRAM = 5
COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
TOKEN = re.compile(r"\w+|[^\w\s]")
SIGNATURE = re.compile(r"^/\* answer\.c:\d+:NF \*/ (.*\bfunc0 \(.*?\);)", re.MULTILINE)
MAIN = re.compile(r"\bmain\s*\(")
# Out-of-bounds and garbage reads make some mutants flip between runs with ASLR, often near 50%; a mutant must
# repeat its results this many times. Only candidates reach the repeats, so they cost runs, not builds.
MUTANT_RUNS = 16
# The final pass grades each patch task's untouched answer this many times, at the grader's timeout, as grading will.
UNTOUCHED_RUNS = 2
# References finish in milliseconds; mutants that loop forever would each burn the grading limit.
TIMEOUT = 0.1


@dataclass(frozen=True, slots=True)
class Valid:
    source: Source
    signature: str
    checks: int
    listings: dict[Opt, str]


def normalize(text: str) -> str:
    # MBPP fields are double-spaced; dropping blank lines makes excerpt, harness and secret line numbers agree.
    return "".join(line.rstrip() + "\n" for line in text.splitlines() if line.strip())


def fetch(name: str, raw: Path) -> Path:
    path = raw / f"{name}.arrow"
    if not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}/data-00000-of-00001.arrow"
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256[name]:
        raise ValueError(f"{path}: sha256 {digest} is not the pinned {SHA256[name]}")
    return path


def sources(name: str, rows: list[dict[str, Any]]) -> list[Source]:
    """One source per problem: C rows repeat each problem once per opt level with identical text."""
    first: dict[tuple[str, str, str], int] = {}
    for row in rows:
        if row["language"] == "c":
            key = (row["func_dep"], row["func"], row["test"])
            first[key] = min(first.get(key, row["index"]), row["index"])
    return [
        Source(
            id=f"{name}/{index:04d}",
            origin=f"hf:{DATASET}@{REVISION}/{name}#index={index}",
            license=LICENSE,
            prelude=normalize(prelude),
            function=normalize(function),
            tests=normalize(tests),
        )
        for (prelude, function, tests), index in sorted(first.items(), key=lambda item: item[1])
    ]


def load(name: str, raw: Path) -> list[Source]:
    with pa.ipc.open_stream(fetch(name, raw)) as stream:
        # Only the C text columns: the decompiler outputs would bloat the process every sandbox fork copies.
        return sources(name, stream.read_all().select(["index", "language", "func_dep", "func", "test"]).to_pylist())


def split_of(seed: int, source_id: str) -> Split:
    point = int(hashlib.sha256(f"{seed}:{source_id}".encode()).hexdigest()[:16], 16) / 2**64
    fractions = FRACTIONS[source_id.partition("/")[0]]
    for split, fraction in fractions.items():
        point -= fraction
        if point < 0:
            return split
    return list(fractions)[-1]


def tokens(function: str) -> list[str]:
    return TOKEN.findall(COMMENT.sub(" ", function))


def ngrams(function: str) -> set[tuple[str, ...]]:
    words = tokens(function)
    return {tuple(words[i : i + NGRAM]) for i in range(max(len(words) - NGRAM + 1, 1))}


def contamination(train: list[Source], held_out: list[Source]) -> list[dict[str, Any]]:
    """Train sources whose function is a near-copy of a held-out one, by token 5-gram Jaccard."""
    held = [(s.id, ngrams(s.function)) for s in held_out]
    drops = []
    for source in train:
        grams = ngrams(source.function)
        best = max(((len(grams & g) / len(grams | g), i) for i, g in held), default=(0.0, ""))
        if best[0] >= JACCARD_LIMIT:
            drops.append({"id": source.id, "near": best[1], "jaccard": round(best[0], 4)})
    return drops


def passes(run: Run) -> bool:
    return run.build_error is None and run.completed and not run.timed_out and all(ok for _, ok in run.results)


class Rejected(Exception):  # noqa: N818 - a reason, not an error
    """A source fails validation; the message is the reason counted in the manifest."""


def _signature(cwd: Path) -> str:
    found = SIGNATURE.search((cwd / "answer.aux").read_text())
    if not found:
        raise Rejected("no func0 prototype")
    return found.group(1)


def _checked(grader: Grader, source: Source, signature: str, cwd: Path, *, sanitize: bool = False) -> Run:
    if not toolchain.localize(cwd, "answer.o").ok:
        raise Rejected("localize fails")
    try:
        run = grader.run_checks(source, signature, cwd / "answer.o", sanitize=sanitize)
    except HarnessError as error:
        raise Rejected("test harness does not build") from error
    if run.build_error is not None:
        raise Rejected("link fails")
    if not passes(run):
        raise Rejected("undefined behavior or memory error" if sanitize else "reference fails its tests")
    return run


def _compiled(cwd: Path, text: str, opt: str, extra: tuple[str, ...], reason: str) -> None:
    cwd.mkdir()
    (cwd / "answer.c").write_text(text)
    if not toolchain.compile_c(cwd, "answer", opt, extra).ok:
        raise Rejected(reason)


def validate(grader: Grader, source: Source, root: Path) -> Valid:
    """Prove the reference at every opt level, its cleaned listings, and a sanitizer build; else raise Rejected."""
    text = candidate_c(source.prelude, source.prelude + source.function)
    _compiled(root / "aux", text, "O0", ("-fsyntax-only", "-aux-info", "answer.aux"), "does not compile")
    signature = _signature(root / "aux")
    runs: list[Run] = []
    listings: dict[Opt, str] = {}
    for opt in OPTS:
        cwd, asm_cwd = root / opt, root / f"{opt}-listing"
        _compiled(cwd, text, opt, (), "does not compile")
        listings[opt] = clean((cwd / "answer.s").read_text())
        asm_cwd.mkdir()
        if not toolchain.assemble(asm_cwd, "answer", listings[opt]).ok:
            raise Rejected("cleaned listing does not assemble")
        runs += [_checked(grader, source, signature, cwd), _checked(grader, source, signature, asm_cwd)]
    _compiled(root / "asan", text, "O1", toolchain.SANITIZE, "sanitizer build fails")
    runs.append(_checked(grader, source, signature, root / "asan", sanitize=True))
    if len({len(run.results) for run in runs}) != 1:
        raise Rejected("check counts differ")
    if not runs[0].results:
        raise Rejected("no checks")
    stub = root / "stub"
    stub.mkdir()
    toolchain.assemble(stub, "answer", STUB)
    # A stub leaves output arrays unwritten, so some tests read garbage and pass it on some runs: one pass rejects.
    if grader.link_checks(source, signature, stub / "answer.o") is None and any(
        passes(grader.run_linked(stub / "test")) for _ in range(MUTANT_RUNS)
    ):
        raise Rejected("tests pass a stub returning 0")
    return Valid(source, signature, len(runs[0].results), listings)


# Zero in every return register: a C stub returning long would leave a float result as garbage in %xmm0,
# which passed some tests on some runs.
STUB = "\t.text\n\t.globl\tfunc0\nfunc0:\n\txorl\t%eax, %eax\n\txorl\t%edx, %edx\n\tpxor\t%xmm0, %xmm0\n\tpxor\t%xmm1, %xmm1\n\tret\n"


def main_lines(tests: str) -> range:
    """Test lines (1-based) of the body of `main`, found by brace depth outside strings."""
    lines = [re.sub(r'"(?:\\.|[^"\\])*"' + r"|'(?:\\.|[^'\\])*'", '""', line) for line in tests.splitlines()]
    start = next(i for i, line in enumerate(lines) if MAIN.search(line))
    depth, opened = 0, False
    for i in range(start, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        opened = opened or "{" in lines[i]
        if opened and depth <= 0:
            return range(start + 1, i + 2)
    return range(start + 1, len(lines) + 1)


def interleave(candidates: list[Mutation], rng: random.Random) -> list[Mutation]:
    rng.shuffle(candidates)
    by_operator: dict[str, list[Mutation]] = defaultdict(list)
    for mutation in candidates:
        by_operator[mutation.operator].append(mutation)
    rounds = zip_longest(*(by_operator[op] for op in sorted(by_operator)))
    return [m for round_ in rounds for m in round_ if m is not None]


def mutant_failure(grader: Grader, valid: Valid, buggy: str, cwd: Path, *, memcheck: bool) -> int | None:
    """Return the first failing test line of a deterministic, completing mutant that fails inside `main`.

    With `memcheck`, a mutant Valgrind sees reading bad memory is rejected too.
    """
    cwd.mkdir()
    if not toolchain.assemble(cwd, "answer", buggy).ok or not toolchain.localize(cwd, "answer.o").ok:
        return None
    if grader.link_checks(valid.source, valid.signature, cwd / "answer.o") is not None:
        return None
    first = grader.run_linked(cwd / "test")
    failed = [line for line, ok in first.results if not ok]
    if not first.completed or first.timed_out or not failed or failed[0] not in main_lines(valid.source.tests):
        return None
    again = (grader.run_linked(cwd / "test") for _ in range(MUTANT_RUNS - 1))
    if not all(run.completed and run.results == first.results for run in again):
        return None
    if memcheck and grader.reads_bad_memory(valid.source, valid.signature, cwd / "answer.o"):
        return None
    return failed[0]


def memcheck_usable(grader: Grader, valid: Valid, listing: str, cwd: Path) -> bool:
    """Whether Valgrind passes the correct listing: on a static binary it misreads glibc's vectorized string code.

    Where it flags the reference too, its reports on mutants carry no signal, and the repeat runs stay the filter.
    """
    cwd.mkdir()
    toolchain.assemble(cwd, "answer", listing)
    toolchain.localize(cwd, "answer.o")
    return not grader.reads_bad_memory(valid.source, valid.signature, cwd / "answer.o")


@dataclass(frozen=True, slots=True)
class Plan:
    seed: int
    patches: int
    split: Split


def records_for(grader: Grader, valid: Valid, plan: Plan, root: Path) -> list[Record]:
    source, identity = valid.source, toolchain.identity()
    out = []
    for opt, listing in valid.listings.items():
        base = f"{source.id}/{opt}"
        task = Task(f"{base}/decompile", "decompile", plan.split, opt, listing, None)
        out.append(Record(task, Secret(source, valid.signature, valid.checks, 0, listing, None, identity)))
        if not plan.patches:
            continue
        kept: set[str] = set()
        memcheck = memcheck_usable(grader, valid, listing, root / f"{opt}-ref")
        for n, mutation in enumerate(interleave(mutations(listing), random.Random(f"{plan.seed}:{base}"))):
            if len(kept) == plan.patches:
                break
            buggy = mutate(listing, mutation)
            digest = hashlib.sha256(buggy.encode()).hexdigest()[:8]
            line = (
                None
                if digest in kept
                else mutant_failure(grader, valid, buggy, root / f"{opt}-m{n}", memcheck=memcheck)
            )
            if line is None:
                continue
            kept.add(digest)
            failure = "".join(t + "\n" for t in source.tests.splitlines()[:line])
            task = Task(f"{base}/patch/{digest}", "patch", plan.split, opt, buggy, failure)
            out.append(Record(task, Secret(source, valid.signature, valid.checks, line, listing, mutation, identity)))
    return out


def process(grader: Grader, source: Source, plan: Plan) -> list[Record] | str:
    with tempfile.TemporaryDirectory(prefix="hx-factory-") as tmp:
        try:
            valid = validate(grader, source, Path(tmp))
        except Rejected as reason:
            return str(reason)
        return records_for(grader, valid, plan, Path(tmp))


def unstable(records: list[Record], workers: int) -> set[str]:
    """Patch task ids whose untouched answer does not fail exactly as recorded, every time, under grading."""
    patches = [(r, untouched_feedback(r.task.failure)) for r in records if r.task.failure is not None]
    probes = [item for item in patches for _ in range(UNTOUCHED_RUNS)]
    with Grader() as grader:
        verdicts = grade_many(grader, ((r, UNTOUCHED_ANSWER) for r, _ in probes), workers)
    return {
        r.task.id
        for (r, feedback), v in zip(probes, verdicts, strict=True)
        if v.outcome is not Outcome.FAILED or v.feedback != feedback
    }


def _function_key(function: str) -> str:
    return " ".join(tokens(function))


def dedupe(loaded: list[Source]) -> tuple[list[Source], int]:
    seen: set[str] = set()
    kept = []
    for source in loaded:
        key = _function_key(source.function)
        if key not in seen:
            seen.add(key)
            kept.append(source)
    return kept, len(loaded) - len(kept)


@dataclass(frozen=True, slots=True)
class Built:
    records: list[Record]
    manifest: dict[str, Any]


class SftMessage(TypedDict):
    role: str
    content: str


class SftRow(TypedDict):
    id: str
    source_id: str
    opt: Opt
    messages: list[SftMessage]


def asm_signature(listing: str) -> tuple[str, ...]:
    """Return the normalized instruction sequence with canonicalized local labels."""
    return tuple(instructions(listing))


def filter_asm_leaks(
    records: list[Record], held_out_records: list[Record]
) -> tuple[list[Record], list[dict[str, str]]]:
    """Drop any train source whose normalized assembly matches any held-out decompile record."""
    held_sigs: dict[tuple[str, ...], str] = {
        asm_signature(r.task.asm): r.task.id for r in held_out_records if r.task.kind == "decompile"
    }
    leaked_sources: dict[str, dict[str, str]] = {}
    for r in records:
        if r.task.split != "train" or r.task.kind != "decompile":
            continue
        match = held_sigs.get(asm_signature(r.task.asm))
        if match is not None and r.secret.source.id not in leaked_sources:
            leaked_sources[r.secret.source.id] = {
                "source_id": r.secret.source.id,
                "train_task": r.task.id,
                "held_out_task": match,
            }
    kept = [r for r in records if r.secret.source.id not in leaked_sources]
    drops = sorted(leaked_sources.values(), key=lambda d: d["source_id"])
    return kept, drops


def build(  # noqa: PLR0913 - the build's settings, passed through
    loaded: list[Source],
    seed: int,
    patches: int,
    workers: int,
    *,
    timeout: float = TIMEOUT,
    splits: tuple[Split, ...] = get_args(Split),
    held_out_records: list[Record] = (),  # type: ignore[assignment]
) -> Built:
    """Split and decontaminate all of `loaded`, then build only the sources whose split is in `splits`."""
    if patches and not shutil.which("valgrind"):
        raise RuntimeError("the factory needs valgrind to reject mutants that read bad memory")
    unique, duplicates = dedupe(loaded)
    split = {s.id: split_of(seed, s.id) for s in unique}
    train = [s for s in unique if split[s.id] == "train"]
    drops = contamination(train, [s for s in unique if split[s.id] != "train"])
    dropped = {d["id"] for d in drops}
    kept_sources = [s for s in unique if s.id not in dropped and split[s.id] in splits]
    with Grader(timeout) as grader, ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda s: process(grader, s, Plan(seed, patches, split[s.id])), kept_sources))
    rejected = Counter(r for r in results if isinstance(r, str))
    rejected["duplicate function"] += duplicates
    records = sorted((r for rs in results if not isinstance(rs, str) for r in rs), key=lambda r: r.task.id)
    held_pool = [*held_out_records, *(r for r in records if r.task.split != "train")]
    records, asm_drops = filter_asm_leaks(records, held_pool) if held_pool else (records, [])
    flaky = unstable(records, workers) if patches else set()
    records = [r for r in records if r.task.id not in flaky]
    manifest = {
        "loaded": len(loaded),
        "kept": len({r.secret.source.id for r in records}),
        "rejected": dict(sorted((k, v) for k, v in rejected.items() if v)),
        "contamination_drops": drops,
        "asm_contamination_drops": asm_drops,
        "unstable_patches": len(flaky),
        "counts": dict(sorted(Counter(f"{r.task.split}/{r.task.kind}" for r in records).items())),
        "rejected_ids": sorted(s.id for s, r in zip(kept_sources, results, strict=True) if isinstance(r, str)),
    }
    return Built(records, manifest)


def write(out: Path, built: Built, settings: dict[str, Any]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for split in settings["splits"]:
        path = out / f"{split}.jsonl"
        write_jsonl(path, [r for r in built.records if r.task.split == split])
        files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    datasets = settings["datasets"]
    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "license": LICENSE,
        "upstreams": {name: UPSTREAMS[name] for name in datasets},
        "raw_sha256": {name: SHA256[name] for name in datasets},
        "files": files,
        "toolchain": toolchain.identity(),
        "flags": list(toolchain.FLAGS),
        "fractions": {name: FRACTIONS[name] for name in datasets},
        **settings,
        **built.manifest,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def sft_rows(records: list[Record], *, dedupe_asm: bool = True) -> list[SftRow]:
    """Halo SFT rows for train decompile records: system + eval prompt, answered with cleaned original C."""
    held_out = sorted({r.secret.source.id for r in records if r.task.split != "train"})
    if held_out:
        raise ValueError(f"held-out sources cannot become training rows: {', '.join(held_out[:5])}")
    seen: set[tuple[str, ...]] = set()
    rows: list[SftRow] = []
    for r in records:
        if r.task.kind != "decompile":
            continue
        sig = asm_signature(r.task.asm)
        if dedupe_asm and sig in seen:
            continue
        seen.add(sig)
        rows.append(
            {
                "id": r.task.id,
                "source_id": r.secret.source.id,
                "opt": r.task.opt,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt(r.task)},
                    {"role": "assistant", "content": sft_answer(r)},
                ],
            }
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hexorcist.factory")
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build", help="build train/dev/release JSONL and a manifest")
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--seed", type=int, default=0)
    make.add_argument("--patches", type=int, default=3)
    make.add_argument("--limit", type=int, help="first N sources per dataset")
    make.add_argument("--datasets", nargs="+", choices=sorted(FRACTIONS), default=sorted(FRACTIONS))
    make.add_argument("--timeout", type=float, default=TIMEOUT, help="run limit for references and mutants (s)")
    make.add_argument("--splits", nargs="+", choices=get_args(Split), default=list(get_args(Split)))
    make.add_argument(
        "--exclude-asm", nargs="*", type=Path, default=[], help="held-out JSONLs to decontaminate against"
    )
    make.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    export = commands.add_parser("sft", help="export train decompile records as Halo SFT rows")
    export.add_argument("data", type=Path)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument(
        "--no-dedupe-asm", action="store_true", help="keep duplicate assemblies across opt levels/sources"
    )
    export.add_argument("--rl-holdout", type=Path, help="optional JSONL for held-out RL train records")
    export.add_argument("--rl-fraction", type=float, default=0.0, help="fraction of train sources to reserve for RL")
    args = parser.parse_args(argv)
    if args.command == "sft":
        records = read_jsonl(args.data)
        if args.rl_holdout and args.rl_fraction > 0:
            sources_sorted = sorted({r.secret.source.id for r in records if r.task.kind == "decompile"})
            rl_count = max(1, int(len(sources_sorted) * args.rl_fraction))
            rl_ids = set(sources_sorted[-rl_count:])
            sft_recs = [r for r in records if r.secret.source.id not in rl_ids]
            rl_recs = [r for r in records if r.secret.source.id in rl_ids and r.task.kind == "decompile"]
            args.rl_holdout.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(args.rl_holdout, rl_recs)
            print(f"{len(rl_recs)} RL holdout records ({len(rl_ids)} sources) -> {args.rl_holdout}")
            records = sft_recs
        rows = sft_rows(records, dedupe_asm=not args.no_dedupe_asm)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        print(f"{len(rows)} rows -> {args.out}")
        return 0
    started = time.perf_counter()
    loaded = [s for name in args.datasets for s in load(name, RAW)[: args.limit]]
    held_out = [r for p in args.exclude_asm for r in read_jsonl(p)]
    built = build(
        loaded,
        args.seed,
        args.patches,
        args.workers,
        timeout=args.timeout,
        splits=tuple(args.splits),
        held_out_records=held_out,
    )
    settings = {
        "seed": args.seed,
        "patches": args.patches,
        "timeout": args.timeout,
        "limit": args.limit,
        "datasets": args.datasets,
        "splits": args.splits,
    }
    write(args.out, built, settings)
    summary = {
        k: v
        for k, v in built.manifest.items()
        if k not in {"rejected_ids", "contamination_drops", "asm_contamination_drops"}
    }
    print(
        json.dumps(
            summary
            | {
                "contamination_drops": len(built.manifest["contamination_drops"]),
                "asm_contamination_drops": len(built.manifest["asm_contamination_drops"]),
            },
            indent=2,
        )
    )
    print(f"wall time {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
