"""GRPO reward and eval score: mean IoU between a program's raster and the target."""

import numpy as np

from mathtrace.config import LANG
from mathtrace.lang import Canvas, Program


def mean_iou(pred: np.ndarray, target: np.ndarray) -> float:
    """IoU per tone, averaged over the tones present in either raster."""
    n = len(LANG.tones)
    counts = np.bincount((pred.astype(np.intp) * n + target).ravel(), minlength=n * n).reshape(n, n)
    hit = counts.diagonal()
    union = counts.sum(0) + counts.sum(1) - hit
    seen = union > 0
    return float((hit[seen] / union[seen]).mean())


def reward(text: str, target: np.ndarray, canvas: Canvas, k: int, *, finished: bool) -> float:
    """Mean IoU of the drawn program; 0 when the output was cut off or uses more than k lines."""
    program = Program.parse(text, canvas)
    if not finished or program.lines > k:
        return 0.0
    return mean_iou(program.render(), target)
