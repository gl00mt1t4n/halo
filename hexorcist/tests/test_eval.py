import pytest

from hexorcist.eval import Reply, decompile_records, evaluate, summarize
from hexorcist.grader import Grader
from hexorcist.tasks import reference_answer
from hexorcist.tests.test_grader import GREATER, GREATER_TESTS, decompile, patch_record, source


@pytest.fixture(scope="module")
def greater():
    return decompile(source(GREATER, GREATER_TESTS), "extern int func0 (int x);", 3)


def test_patch_records_are_never_prompted(greater):
    assert decompile_records([patch_record(), greater, patch_record()]) == [greater]


def test_empty_and_truncated_replies_stay_in_the_denominator(greater):
    replies = [
        Reply(reference_answer(greater), 40, truncated=False),
        Reply("", 0, truncated=False),
        Reply("```c\nint func0(int x) {\n    return", 2048, truncated=True),
    ]
    with Grader() as grader:
        rows = evaluate(grader, [greater] * 3, replies, workers=3)
    summary = summarize(rows)
    assert (summary["passed"], summary["total"], summary["empty"], summary["truncated"]) == (1, 3, 1, 1)
    assert summary["by_opt"] == {"O1": {"passed": 1, "total": 3, "pass_rate": 0.3333}}
    assert [row["outcome"] for row in rows] == ["passed", "build_failed", "build_failed"]


def test_a_missing_reply_is_an_error_not_a_borrowed_score(greater):
    with Grader() as grader, pytest.raises(ValueError, match="2 records but 1 replies"):
        evaluate(grader, [greater, greater], [Reply(reference_answer(greater), 40, truncated=False)], workers=2)
