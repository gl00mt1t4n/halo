from math import ceil, sqrt
from timeit import repeat

import cv2
import numpy as np
import pytest

from mathtrace.config import EVAL, LANG, TRACE
from mathtrace.image import Outlines, stencil, tokens
from mathtrace.lang import TONE, Canvas, Poly, Program
from mathtrace.reward import mean_iou

FRAME = (1280, 692)  # a 1.85:1 film frame, about 5x the canvas


def frame(tones: np.ndarray) -> np.ndarray:
    """A soft-edged BGR frame of a tone raster, as a film would show it."""
    big = cv2.resize(tones * np.uint8(255), FRAME, interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(cv2.GaussianBlur(big, (9, 9), 0), cv2.COLOR_GRAY2BGR)


def redraw(outlines: Outlines) -> np.ndarray:
    shapes = tuple(Poly(tuple(map(tuple, p.tolist())), t) for t, p in outlines.regions)
    return Program(outlines.canvas, shapes).render()


def redraw_prompt(prompt: str) -> np.ndarray:
    head, *lines = prompt.splitlines()
    _, w, h, _, background, _, _ = head.split()
    shapes = []
    for line in lines:
        tone, *nums = line.split()
        xy = list(map(int, nums))
        shapes.append(Poly(tuple(zip(xy[0::2], xy[1::2], strict=True)), TONE[tone]))
    return Program(Canvas(int(w), int(h), TONE[background]), tuple(shapes)).render()


def test_stencil_is_deterministic_canvas_sized_and_dark_is_black():
    rng = np.random.default_rng(0)
    bgr = rng.integers(0, 64, (*FRAME[::-1], 3), np.uint8)
    bgr[:, FRAME[0] // 2 :] += 160
    tones = stencil(bgr)
    assert np.array_equal(tones, stencil(bgr))
    assert tones.shape == (round(FRAME[1] * LANG.canvas_long / FRAME[0]), LANG.canvas_long)
    assert (tones[:, : LANG.canvas_long // 2 - 2] == TONE["black"]).all()
    assert (tones[:, LANG.canvas_long // 2 + 2 :] == TONE["white"]).all()
    assert stencil(bgr.transpose(1, 0, 2)).shape == tones.shape[::-1]


def test_outlines_follow_pixel_edges_through_pinches_and_nesting():
    i, j = np.indices((12, 12))
    checker = (i + j) % 2  # every corner is a diagonal pinch
    rings = np.maximum(abs(i - 6), abs(j - 6)) % 2  # each square ring sits inside the last
    side = ceil(sqrt(TRACE.min_region_px))
    tones = np.hstack([checker, rings]).astype(np.uint8).repeat(side, 0).repeat(side, 1)
    assert np.array_equal(redraw(Outlines.of(tones)), tones)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("k", [32, 128])
def test_unsimplified_outlines_redraw_a_program(random_program, seed, k):
    # Not exactly 1: regions under min_region_px are dropped and take the tone around them.
    truth = random_program(seed, k).render()
    assert mean_iou(redraw(Outlines.of(truth)), truth) >= 0.99


@pytest.mark.parametrize("seed", range(3))
def test_the_prompt_redraws_the_stencil_within_budget(random_program, seed):
    tones = stencil(frame(random_program(seed, 128).render()))
    prompt = Outlines.of(tones).prompt(16)
    head, body = prompt.split("\n", 1)
    h, w = tones.shape
    assert head in {f"canvas {w} {h} background {tone} budget 16" for tone in LANG.tones}
    assert tokens(body) <= TRACE.input_tokens
    assert mean_iou(redraw_prompt(prompt), tones) >= 0.97


def test_a_noise_frame_still_fits_the_input_budget():
    noise = np.random.default_rng(0).integers(0, 256, (*FRAME[::-1], 3), np.uint8)
    body = Outlines.of(stencil(noise)).prompt(16).split("\n", 1)[1]
    assert 0 < tokens(body) <= TRACE.input_tokens


def test_tokens_agree_with_the_longest_line_lang_budgets_for():
    corner = (LANG.canvas_long, LANG.canvas_long)
    assert tokens(Poly((corner,) * LANG.poly_corners[1], TONE["white"]).text() + "\n") == LANG.max_line_tokens


@pytest.mark.parametrize("seed", range(3))
def test_topk_is_a_valid_program_that_improves_with_k(random_program, seed):
    tones = stencil(frame(random_program(seed, 128).render()))
    outlines = Outlines.of(tones)
    scores = []
    for k in EVAL.k_grid:
        program = Program.parse(outlines.topk(k).text(), outlines.canvas)
        assert program.invalid == 0
        assert program.lines <= k
        scores.append(mean_iou(program.render(), tones))
    assert scores == sorted(scores)


def test_a_frame_is_stencilled_and_prompted_within_budget(random_program):
    # PLAN section 7: <= 20 ms per frame.
    bgr = frame(random_program(0, 128).render())
    assert min(repeat(lambda: Outlines.of(stencil(bgr)).prompt(128), number=1, repeat=20)) <= 0.020
