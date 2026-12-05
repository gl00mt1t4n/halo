import pytest

from mathtrace import judge
from mathtrace.config import LANG

FISH = "ellipse 200 192 110 60\ny 50 260 90 192\ny 50 124 90 192"


@pytest.fixture
def offline(monkeypatch, tmp_path):
    """Judge calls counted and answered with a fixed score; the cache lives in tmp."""
    calls = []

    def chat(model, messages, max_tokens, temperature=0.0):
        calls.append(model)
        return {"choices": [{"message": {"content": 'Looks fine. {"score": 7}'}}], "usage": {"total_tokens": 1}}

    monkeypatch.setattr(judge, "chat", chat)
    monkeypatch.setattr(judge, "CACHE", tmp_path / "judge.jsonl")
    monkeypatch.setattr(judge, "_cache", None)
    return calls


@pytest.mark.parametrize(
    ("text", "finished"),
    [
        (FISH, False),  # cut off by the token cap
        (FISH + "\ny 10 10 5 5", True),  # one malformed line
        ("\n".join(["ellipse 100 100 5 5"] * (LANG.k_max + 1)), True),  # over budget
        ("", True),  # nothing drawn
    ],
)
def test_invalid_outputs_score_zero_without_a_call(offline, text, finished):
    assert judge.reward("fish", text, finished) == 0.0
    assert offline == []


def test_valid_output_earns_the_judge_score_once_per_drawing(offline):
    assert judge.reward("fish", FISH, True) == 0.7
    assert judge.reward("fish", FISH, True) == 0.7
    assert len(offline) == 1
    judge._cache = None  # a new process reads the cache file
    assert judge.score("fish", FISH) == 7
    assert len(offline) == 1


@pytest.mark.parametrize("reply", ["", "I think 7", '{"score": 11}', '{"score": "7"}'])
def test_a_reply_without_a_score_raises(reply):
    with pytest.raises(ValueError, match="no score"):
        judge.parse(reply)


def test_the_last_score_in_a_reasoning_reply_counts():
    assert judge.parse('Maybe {"score": 3}? On reflection: {"score": 6}') == 6
