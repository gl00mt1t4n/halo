from collections.abc import Callable

import cv2
import numpy as np
import pytest

from mathtrace.config import LANG
from mathtrace.lang import KINDS, Canvas, Program, Shape, sample_shape

CANVAS = Canvas(256, 138, 0)
FRAME = (1280, 692)  # a 1.85:1 film frame, about 5x the canvas


def frame(tones: np.ndarray) -> np.ndarray:
    """A soft-edged BGR frame of a tone raster, as a film would show it."""
    big = cv2.resize(tones * np.uint8(255), FRAME, interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(cv2.GaussianBlur(big, (9, 9), 0), cv2.COLOR_GRAY2BGR)


def random_shape(rng: np.random.Generator, canvas: Canvas) -> Shape:
    kind = tuple(KINDS)[rng.integers(len(KINDS))]
    x, y = int(rng.integers(canvas.width + 1)), int(rng.integers(canvas.height + 1))
    return sample_shape(rng, canvas, kind, x, y, int(rng.integers(len(LANG.tones))))


@pytest.fixture
def random_program() -> Callable[[int, int], Program]:
    def make(seed: int, k: int) -> Program:
        rng = np.random.default_rng(seed)
        return Program(CANVAS, tuple(random_shape(rng, CANVAS) for _ in range(k)))

    return make
