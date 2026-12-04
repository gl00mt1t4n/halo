"""Greedy primitive fitting: the search baseline the model has to beat at every budget."""

import numpy as np

from mathtrace.config import SEARCH
from mathtrace.lang import KINDS, Canvas, Program, Shape, parse_line, sample_shape
from mathtrace.reward import mean_iou


def _score(raster: np.ndarray, shape: Shape, target: np.ndarray) -> float:
    # ponytail: rescores the full raster per candidate; bbox-local confusion deltas if Modal CPU cost matters.
    painted = raster.copy()
    shape.paint(painted)
    return mean_iou(painted, target)


def _mutate(rng: np.random.Generator, shape: Shape, canvas: Canvas) -> Shape | None:
    """Shift one numeric field of the line; the parser rejects whatever leaves the language."""
    tokens = shape.text().split()
    i = rng.integers(1, len(tokens) - 1)
    tokens[i] = str(int(tokens[i]) + rng.integers(-SEARCH.step, SEARCH.step + 1))
    return parse_line(" ".join(tokens), canvas)


def greedy(target: np.ndarray, canvas: Canvas, k: int, seed: int) -> Program:
    """Add up to k shapes, each the best of random candidates on the error, then hill-climbed.

    Every shape raises the score, so each prefix shapes[:j] is the greedy answer at budget j.
    """
    rng = np.random.default_rng(seed)
    kinds = tuple(KINDS)
    raster = canvas.blank()
    score = mean_iou(raster, target)
    shapes: list[Shape] = []
    for _ in range(k):
        wrong = np.flatnonzero(raster != target)
        if not wrong.size:
            break
        best, best_score = None, -1.0
        for pixel in rng.choice(wrong, SEARCH.candidates):
            row, col = divmod(int(pixel), canvas.width)
            kind = kinds[rng.integers(len(kinds))]
            shape = sample_shape(rng, canvas, kind, col, canvas.height - 1 - row, int(target[row, col]))
            if (s := _score(raster, shape, target)) > best_score:
                best, best_score = shape, s
        for _ in range(SEARCH.refine):
            mutant = _mutate(rng, best, canvas)
            if mutant is not None and (s := _score(raster, mutant, target)) > best_score:
                best, best_score = mutant, s
        if best_score > score:
            best.paint(raster)
            score = best_score
            shapes.append(best)
    return Program(canvas, tuple(shapes))
