"""Judged eval core: AUC with a bootstrap CI over images."""

import numpy as np

from mathtrace.config import EVAL


def auc(scores: np.ndarray) -> tuple[float, float, float]:
    """Mean of per-image curve means over an (images, k grid) matrix, with its seeded 95% bootstrap CI.

    A paired gain between two conditions is auc(a - b).
    """
    per_image = scores.mean(1)
    rng = np.random.default_rng(0)
    means = per_image[rng.integers(len(per_image), size=(EVAL.bootstrap, len(per_image)))].mean(1)
    lo, hi = np.percentile(means, (2.5, 97.5))
    return float(per_image.mean()), float(lo), float(hi)
