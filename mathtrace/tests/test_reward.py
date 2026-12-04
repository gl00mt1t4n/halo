from timeit import repeat

import numpy as np
from conftest import CANVAS

from mathtrace.lang import Canvas, Program
from mathtrace.reward import mean_iou, reward

SCENE = "ellipse 100 60 50 30 0 white\nsuper 180 70 30 30 2 4 white"


def target() -> np.ndarray:
    return Program.parse(SCENE, CANVAS).render()


def test_the_exact_program_scores_one():
    assert reward(SCENE, target(), CANVAS, 2, finished=True) == 1.0


def test_cut_off_or_over_budget_output_scores_zero():
    assert reward(SCENE, target(), CANVAS, 2, finished=False) == 0.0
    assert reward(SCENE, target(), CANVAS, 1, finished=True) == 0.0
    assert reward(SCENE + "\nnot a shape", target(), CANVAS, 2, finished=True) == 0.0


def test_lazy_outputs_score_at_most_half():
    assert reward("", target(), CANVAS, 2, finished=True) <= 0.5
    assert reward("poly 0 0 256 0 256 138 0 138 white", target(), CANVAS, 2, finished=True) <= 0.5


def test_a_tone_absent_from_both_rasters_is_ignored():
    blank = Canvas(256, 138, 0).blank()
    assert mean_iou(blank, blank) == 1.0


def test_render_and_reward_fit_the_grpo_budget(random_program):
    # PLAN section 7: 128 shapes render in 5 ms; 4096 rewards per round in 30 s on one core.
    program = random_program(0, 128)
    text, truth = program.text(), program.render()
    assert min(repeat(program.render, number=1, repeat=20)) <= 0.005
    assert min(repeat(lambda: reward(text, truth, CANVAS, 128, finished=True), number=1, repeat=20)) <= 0.0073
