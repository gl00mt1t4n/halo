import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from mathtrace.evaluate import Clip, ci, score  # noqa: E402

FIXTURES = json.loads((Path(__file__).parent / "fixtures/drawings.json").read_text())


@pytest.fixture(scope="module")
def scored():
    rows = [r for r in FIXTURES if "category" in r]
    score(rows, Clip())
    return {src: [r["p"] for r in rows if r["source"] == src] for src in ("teacher", "base", "word")}


def test_good_drawings_score_high_and_scribbles_low(scored):
    # Dec 4 prototype: one-shot teacher drawings rank first of 351 labels; base Qwen3-4B scribbles rank 73rd or worse.
    assert min(scored["teacher"]) > 0.5
    assert max(scored["base"]) < 0.05


def test_words_drawn_as_lines_score_zero(scored):
    # Unguarded, CLIP gives the word FISH drawn in strokes p 0.97 for fish.
    assert scored["word"] == [0.0, 0.0, 0.0]


def test_ci_brackets_the_mean_and_shrinks_with_more_data():
    rng = np.random.default_rng(1)
    small, big = rng.random(10), rng.random(1000)
    for v in (small, big):
        lo, hi = ci(v)
        assert lo < v.mean() < hi
    assert np.diff(ci(big)) < np.diff(ci(small))
