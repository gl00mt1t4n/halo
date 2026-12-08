import json
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest

from hexorcist import factory
from hexorcist.grader import UNTOUCHED_ANSWER, Grader, Outcome, grade_many
from hexorcist.tasks import SYSTEM_PROMPT, Source, prompt, read_jsonl, reference_answer, sft_answer, write_jsonl

FIXTURE = Path(__file__).parent / "fixtures" / "sources.json"


def fixture_sources() -> list[Source]:
    rows = json.loads(FIXTURE.read_text())
    return [
        s for name in ("humaneval", "mbpp") for s in factory.sources(name, [r for r in rows if r["dataset"] == name])
    ]


@pytest.fixture(scope="module")
def built():
    return factory.build(fixture_sources(), seed=0, patches=1, workers=8)


def test_fixture_rows_load_normalized():
    he, mbpp = fixture_sources()
    assert (he.id, mbpp.id) == ("humaneval/0824", "mbpp/4712")
    assert "issame" in he.tests
    assert "\n\n" not in mbpp.function + mbpp.tests + mbpp.prelude


def test_split_is_a_pure_function_of_seed_and_id():
    ids = [f"mbpp/{i:04d}" for i in range(400)]
    assert [factory.split_of(0, i) for i in ids] == [factory.split_of(0, i) for i in ids]
    assert {factory.split_of(0, i) for i in ids} == {"train", "dev", "release"}
    assert [factory.split_of(0, i) for i in ids] != [factory.split_of(1, i) for i in ids]
    assert {factory.split_of(0, f"humaneval/{i:04d}") for i in range(200)} == {"dev", "release"}


def test_every_task_of_a_source_shares_its_split(built):
    splits: dict[str, set[str]] = {}
    for record in built.records:
        splits.setdefault(record.secret.source.id, set()).add(record.task.split)
    assert splits == {sid: {factory.split_of(0, sid)} for sid in splits}
    assert built.manifest["kept"] == 2


def test_splits_build_only_the_listed_splits(built):
    only = factory.build(fixture_sources(), seed=0, patches=1, workers=8, splits=("release",))
    assert {r.task.split for r in only.records} == {"release"}
    assert only.records == [r for r in built.records if r.task.split == "release"]
    assert only.manifest["kept"] == 1


def test_contamination_guard_drops_near_duplicates():
    def src(sid: str, function: str) -> Source:
        return Source(sid, "inline", "CC0-1.0", "", function, "")

    held = src(
        "mbpp/0001", "int func0(int *a, int n) { int s = 0; for (int i = 0; i < n; i++) s += a[i]; return s; }\n"
    )
    copy = src("mbpp/0002", held.function.replace("s = 0", "s = 0 /* sum */").replace("{ int", "{\n  int"))
    other = src("mbpp/0003", "int func0(const char *s) { return s[0] == 'a'; }\n")
    assert factory.contamination([copy, other], [held]) == [{"id": "mbpp/0002", "near": "mbpp/0001", "jaccard": 1.0}]


@pytest.mark.parametrize(
    ("function", "tests"),
    [
        ("int func0(int x) {\n    return x + 1;\n}\n", "int main() {\n    assert(func0(2147483647) < 0);\n}\n"),
        (
            "int func0(int *a) {\n    return a[4];\n}\n",
            "int main() {\n    int a[4] = {1, 2, 3, 4};\n    assert(func0(a) == func0(a));\n}\n",
        ),
    ],
)
def test_undefined_behavior_is_rejected(function, tests):
    source = Source("mbpp/0009", "inline", "CC0-1.0", "#include <assert.h>\n", function, tests)
    with Grader() as grader, tempfile.TemporaryDirectory() as tmp, pytest.raises(factory.Rejected, match="undefined"):
        factory.validate(grader, source, Path(tmp))


def test_building_twice_is_byte_identical(built, tmp_path):
    again = factory.build(fixture_sources(), seed=0, patches=1, workers=8)
    write_jsonl(tmp_path / "a.jsonl", built.records)
    write_jsonl(tmp_path / "b.jsonl", again.records)
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert read_jsonl(tmp_path / "a.jsonl") == sorted(built.records, key=lambda r: r.task.id)


def test_built_patch_tasks_fail_visibly_and_their_gold_answers_pass(built):
    patches = [r for r in built.records if r.task.kind == "patch"]
    assert patches
    with Grader() as grader:
        gold = grade_many(grader, [(r, reference_answer(r)) for r in built.records], workers=8)
        untouched = grade_many(grader, [(r, UNTOUCHED_ANSWER) for r in patches], workers=8)
    assert {v.outcome for v in gold} == {Outcome.PASSED}
    for record, verdict in zip(patches, untouched, strict=True):
        assert record.task.failure is not None
        assert verdict.feedback == "This check fails:\n" + record.task.failure.splitlines()[-1].strip()
        assert record.secret.visible_through == len(record.task.failure.splitlines())


def test_zero_patches_builds_decompile_tasks_without_valgrind(built, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None if name == "valgrind" else name)
    only = factory.build(fixture_sources(), seed=0, patches=0, workers=8)
    assert only.records == [r for r in built.records if r.task.kind == "decompile"]
    assert only.manifest["kept"] == built.manifest["kept"]


def test_sft_rows_answer_the_eval_prompt_and_refuse_held_out_sources(built):
    decompile = [r for r in built.records if r.task.kind == "decompile"]
    train = [replace(r, task=replace(r.task, split="train")) for r in decompile]
    rows = factory.sft_rows(train, dedupe_asm=False)
    assert [row["id"] for row in rows] == [r.task.id for r in train]
    assert rows[0]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt(train[0].task)},
        {"role": "assistant", "content": sft_answer(train[0])},
    ]
    with pytest.raises(ValueError, match="held-out"):
        factory.sft_rows(decompile)
