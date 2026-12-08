"""Tests for Offline GRPO shaped rewards, group filtering, and Halo JSONL row shape."""

from hexorcist.eval import Reply
from hexorcist.grader import Outcome, Verdict
from hexorcist.rl import build_group_row, is_informative, shaped_reward
from hexorcist.tasks import SYSTEM_PROMPT, prompt
from hexorcist.tests.test_grader import GREATER, GREATER_TESTS, decompile, source


def _verdict(outcome: Outcome, passed: int = 0, total: int = 4) -> Verdict:
    return Verdict(outcome, passed, total, "", None, None, None)


def test_shaped_reward_orders_passed_above_partial_above_broken():
    assert shaped_reward(_verdict(Outcome.PASSED, 4, 4)) == 1.0
    assert shaped_reward(_verdict(Outcome.FAILED, 2, 4)) == 0.3
    assert shaped_reward(_verdict(Outcome.FAILED, 0, 4)) == 0.1
    assert shaped_reward(_verdict(Outcome.FAILED, 3, 4), mode="sharp") == 0.05
    assert shaped_reward(_verdict(Outcome.PASSED, 4, 4), mode="sharp") == 1.0
    assert shaped_reward(_verdict(Outcome.BUILD_FAILED, 0, 4)) == 0.0
    assert shaped_reward(_verdict(Outcome.CRASHED, 0, 4)) == 0.0
    assert shaped_reward(_verdict(Outcome.TIMED_OUT, 0, 4)) == 0.0
    assert shaped_reward(_verdict(Outcome.REJECTED, 0, 4)) == 0.0


def test_is_informative_requires_reward_spread():
    assert is_informative([0.0, 0.3, 1.0]) is True
    assert is_informative([0.0, 0.0, 0.0]) is False
    assert is_informative([1.0, 1.0]) is False
    assert is_informative([1.0]) is False


def test_build_group_row_matches_halo_offline_grpo_schema():
    rec = decompile(source(GREATER, GREATER_TESTS), "extern int func0 (int x);", 3)
    replies = [
        Reply("```c\nint func0(int x){return x>10;}\n```", 20, truncated=False),
        Reply("bad", 5, truncated=False),
    ]
    verdicts = [_verdict(Outcome.PASSED, 3, 3), _verdict(Outcome.BUILD_FAILED, 0, 3)]
    row = build_group_row(rec, replies, verdicts)
    assert row["prompt"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt(rec.task)},
    ]
    assert row["completions"] == [
        [{"role": "assistant", "content": replies[0].text}],
        [{"role": "assistant", "content": replies[1].text}],
    ]
    assert row["rewards"] == [1.0, 0.0]
