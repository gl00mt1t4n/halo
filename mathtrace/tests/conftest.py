from collections.abc import Callable

import numpy as np
import pytest

from mathtrace.config import LANG
from mathtrace.lang import Canvas, Program, Shape, sample_shape

CANVAS = Canvas(256, 138, 0)


def random_shape(rng: np.random.Generator, canvas: Canvas) -> Shape:
    kind = LANG.shapes[rng.integers(len(LANG.shapes))]
    x, y = int(rng.integers(canvas.width + 1)), int(rng.integers(canvas.height + 1))
    return sample_shape(rng, canvas, kind, x, y, int(rng.integers(len(LANG.tones))))


@pytest.fixture
def random_program() -> Callable[[int, int], Program]:
    def make(seed: int, k: int) -> Program:
        rng = np.random.default_rng(seed)
        return Program(CANVAS, tuple(random_shape(rng, CANVAS) for _ in range(k)))

    return make
