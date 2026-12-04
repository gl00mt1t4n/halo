"""Judged eval core: score over the k grid and AUC with a bootstrap CI over images."""

import numpy as np

from mathtrace.config import EVAL
from mathtrace.lang import Program
from mathtrace.reward import Target, score


def curve(program: Program, target: Target) -> np.ndarray:
    """Score of the program's first k lines for each k in the grid."""
    inks = program.inks()
    return np.array([score(inks[:k], target)[0] for k in EVAL.k_grid])


def auc(scores: np.ndarray) -> tuple[float, float, float]:
    """Mean of per-image curve means over an (images, k grid) matrix, with its seeded 95% bootstrap CI.

    A paired gain between two conditions is auc(a - b).
    """
    per_image = scores.mean(1)
    rng = np.random.default_rng(0)
    means = per_image[rng.integers(len(per_image), size=(EVAL.bootstrap, len(per_image)))].mean(1)
    lo, hi = np.percentile(means, (2.5, 97.5))
    return float(per_image.mean()), float(lo), float(hi)
