from collections.abc import Callable

import numpy as np
import pytest

from mathtrace.config import LANG, SYNTH
from mathtrace.lang import Canvas, Ellipse, Poly, Program, Shape, Super

CANVAS = Canvas(256, 138, 0)


def random_shape(rng: np.random.Generator, canvas: Canvas) -> Shape:
    tone = int(rng.integers(len(LANG.tones)))
    x, y = int(rng.integers(canvas.width + 1)), int(rng.integers(canvas.height + 1))
    rx, ry = (int(r) for r in np.exp(rng.uniform(*np.log(SYNTH.half_extent), 2)))
    angle = int(rng.integers(LANG.angle_steps))
    match LANG.shapes[rng.integers(len(LANG.shapes))]:
        case "poly":
            corners = int(rng.integers(LANG.poly_corners[0], LANG.poly_corners[1] + 1))
            xs = np.clip(x + rng.integers(-rx, rx + 1, corners), 0, canvas.width)
            ys = np.clip(y + rng.integers(-ry, ry + 1, corners), 0, canvas.height)
            return Poly(tuple(zip(xs.tolist(), ys.tolist(), strict=True)), tone)
        case "ellipse":
            return Ellipse(x, y, rx, ry, angle, tone)
        case _:
            return Super(x, y, rx, ry, angle, int(rng.integers(len(LANG.super_n))), tone)


@pytest.fixture
def random_program() -> Callable[[int, int], Program]:
    def make(seed: int, k: int) -> Program:
        rng = np.random.default_rng(seed)
        return Program(CANVAS, tuple(random_shape(rng, CANVAS) for _ in range(k)))

    return make
