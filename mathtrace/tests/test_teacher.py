from mathtrace import judge, teacher
from mathtrace.config import TEACHER

GOOD = "ellipse 200 192 110 60\ny 50 260 90 192"


def test_clean_keeps_only_drawing_lines():
    reply = f"Here is a fish:\n```\n{GOOD}\n```\nEnjoy!"
    assert teacher.clean(reply) == GOOD


def test_only_drawings_the_judge_keeps_become_rows(monkeypatch):
    scores = {"fish": TEACHER.keep, "cat": TEACHER.keep - 1}
    usage = {"prompt_tokens": 1, "completion_tokens": 1}
    monkeypatch.setattr(
        teacher,
        "draw",
        lambda subjects: [
            {"subject": s, "model": m, "content": GOOD, "finished": True, "usage": usage}
            for s in subjects
            for m in TEACHER.models
        ],
    )
    monkeypatch.setattr(judge, "judged", lambda subject, text: {"score": scores[subject], "usage": usage})
    rows, report = teacher.build([("fish", "fish"), ("cat", "cat")])
    assert [r["subject"] for r in rows] == ["fish"]
    assert rows[0]["messages"][-1] == {"role": "assistant", "content": GOOD}
    assert report["kept_share"] == 0.5
