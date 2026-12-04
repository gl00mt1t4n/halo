from timeit import repeat

import cv2
import numpy as np
import pytest
from conftest import COMPLETE, INK, H, W

from mathtrace.config import LANG, SCORE
from mathtrace.lang import Program
from mathtrace.reward import Target, near, pool, reward, score


@pytest.mark.parametrize("density", [0.001, 0.02, 0.3])
def test_near_is_the_exact_distance_up_to_far(density):
    ink = np.random.default_rng(0).random((61, 97)) < density
    exact = cv2.distanceTransform((~ink).view(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    assert np.allclose(near(ink, np.arange(ink.size)), np.minimum(exact.ravel(), SCORE.far), atol=1e-5)


def test_pool_is_the_block_mean():
    mask = np.random.default_rng(1).random((3 * SCORE.cell, 5 * SCORE.cell)) < 0.4
    area = cv2.resize(mask.astype(np.float32), (5, 3), interpolation=cv2.INTER_AREA)
    assert np.allclose(pool(mask), area.ravel())
    assert (pool(np.ones((SCORE.cell + 3, 2 * SCORE.cell + 1), bool)) == 1).all()  # edge cells average what they hold


def drawn(lines: list[str], t: Target) -> tuple[float, ...]:
    return score(Program.parse("\n".join(lines), t.canvas).inks(), t)


def shift(lines: list[str], d: int) -> list[str]:
    """Every point and centre moved by up to d px in x and y, clipped to the canvas."""
    rng = np.random.default_rng(0)
    out = []
    for line in lines:
        kind, *nums = line.split()
        v = np.array(nums, int)
        xy = slice(0, 2) if kind == "ellipse" else slice(None)
        v[xy] = np.clip(v[xy] + rng.integers(-d, d + 1, len(v[xy])), 0, np.resize([W, H], len(v[xy])))
        out.append(" ".join([kind, *map(str, v)]))
    return out


def test_a_complete_drawing_scores_high_and_an_empty_one_low(face):
    assert drawn(COMPLETE, face)[0] >= 0.9
    # No ink earns no outline or detail, and tone only on the light areas.
    assert drawn([], face)[0] <= SCORE.weights[0] * (1 - face.dark.mean()) + 0.01


def test_jitter_costs_more_the_further_lines_move(face):
    assert drawn(COMPLETE, face)[0] > drawn(shift(COMPLETE, 1), face)[0] > drawn(shift(COMPLETE, 3), face)[0]


def test_junk_curves_on_light_areas_lower_the_score(face):
    rng = np.random.default_rng(0)
    rows, cols = np.nonzero(~face.dark[: H - 8, : W - 40])  # room for a 40 x 6 px vee
    pick = rng.choice(len(rows), 15)
    junk = [
        f"y {c} {H - 1 - r} {c + 20} {H - 7 - r} {c + 40} {H - 1 - r}"
        for r, c in zip(rows[pick], cols[pick], strict=True)
    ]
    assert drawn(COMPLETE + junk, face)[0] < drawn(COMPLETE, face)[0]


def test_cut_off_or_over_budget_output_scores_zero(face):
    text, k = "\n".join(INK), len(INK)
    assert reward(text, face, k, finished=True) > 0
    assert reward(text, face, k, finished=False) == 0
    assert reward(text, face, k - 1, finished=True) == 0
    assert reward(text + "\nnot a line", face, k, finished=True) == 0  # malformed lines count toward k


def test_reward_fits_the_grpo_budget(face):
    # PLAN section 7: 4096 rewards per round in 30 s on one core.
    text = "\n".join((COMPLETE * 2)[: LANG.k_max])
    assert min(repeat(lambda: reward(text, face, LANG.k_max, finished=True), number=1, repeat=20)) <= 30 / 4096
