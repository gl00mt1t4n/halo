"""What a frame asks to be drawn, and the GRPO reward and eval score of a drawing against it.

Numpy only: the judged eval image has no cv2.
"""

from dataclasses import dataclass
from functools import cache

import numpy as np

from mathtrace.config import SCORE
from mathtrace.lang import Canvas, Program


@dataclass(frozen=True, slots=True)
class Target:
    """A frame's drawing target as plain arrays: np.savez(path, **asdict(t)) saves it, Target(**np.load(path)) loads it."""

    dark: np.ndarray  # (h, w) bool: dark areas, which hatching shades
    outline: np.ndarray  # (h, w) bool: 1 px lines on the light side of dark-area edges
    detail: np.ndarray  # (h, w) bool: 1 px ink lines inside light areas
    near_line: np.ndarray  # (h, w) float: credit an ink pixel here earns by its distance to the nearest target line
    shade: np.ndarray  # (cells,) float: how dark each tone cell should read
    recall: np.ndarray  # (2, line pixels) float: weight of each line pixel in outline and detail recall
    paths: np.ndarray  # (points, 2) int: traced target lines in canvas coordinates, concatenated
    bounds: np.ndarray  # (paths + 1,) int: path i is paths[bounds[i] : bounds[i + 1]]

    @property
    def canvas(self) -> Canvas:
        return Canvas(self.dark.shape[1], self.dark.shape[0])

    @property
    def lines(self) -> np.ndarray:
        """Flat indices of the target line pixels, in the order `recall` weighs them."""
        return np.flatnonzero(self.outline | self.detail)


def near(ink: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Euclidean distance from each pixel `at` (flat index) to the nearest ink pixel, exact up to SCORE.far and
    capped there."""
    h, w = ink.shape
    r = int(SCORE.far)
    col = np.arange(w)
    # Distance along the row to the nearest ink, from the last ink column at or left of each pixel and the first at
    # or right of it; capped past r, where it can no longer bring a pixel within SCORE.far.
    left = np.maximum.accumulate(np.where(ink, col, -2 * w), 1)
    right = np.minimum.accumulate(np.where(ink, col, 3 * w)[:, ::-1], 1)[:, ::-1]
    across = np.minimum(np.minimum(col - left, right - col), r + 1) ** 2
    across = np.pad(across, ((r, r), (0, 0)), constant_values=(r + 1) ** 2)  # rows off the canvas hold no ink
    y, x = np.divmod(at, w)
    dy = np.arange(-r, r + 1)[:, None]
    return np.minimum(np.sqrt((across[y + r + dy, x] + dy**2).min(0)), SCORE.far)


def credit(d: np.ndarray) -> np.ndarray:
    """Full credit within SCORE.near px of a line, none beyond SCORE.far, linear between."""
    return np.clip((SCORE.far - d) / (SCORE.far - SCORE.near), 0, 1)


@cache
def cells(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Tone cell of every pixel (flat) and pixels per cell: SCORE.cell px squares, partial at the far edges."""
    row, col = np.divmod(np.arange(h * w), w)
    cell = row // SCORE.cell * -(-w // SCORE.cell) + col // SCORE.cell
    return cell, np.bincount(cell)


def pool(mask: np.ndarray) -> np.ndarray:
    """Share of each tone cell the mask covers."""
    cell, area = cells(*mask.shape)
    return np.bincount(cell, mask.ravel(), len(area)) / area


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def combine(
    darkness: np.ndarray, precision: float, recall: np.ndarray, t: Target
) -> tuple[float, float, float, float]:
    """(total, tone, outline, detail) from the ink's share of each tone cell, mean line precision and both recalls."""
    tone = 1 - np.abs(np.minimum(1, SCORE.spacing * darkness) - t.shade).mean()
    parts = (tone, f1(precision, recall[0]), f1(precision, recall[1]))
    return float(np.dot(SCORE.weights, parts)), *map(float, parts)


def score(inks: list[np.ndarray], t: Target) -> tuple[float, float, float, float]:
    """(total, tone, outline, detail) of a drawing given as the pixels each line inks (Program.inks).

    tone: 1 - mean darkness error on SCORE.cell blocks; hatching every SCORE.spacing px reads as fully dark.
    outline, detail: soft F-scores of the ink on light areas against the edge lines and the interior ink lines.
    Recall credits a target line pixel by its distance to that ink (credit), and detail recall is averaged per
    feature (connected ink line), so an eye counts as much as its size, capped at SCORE.feature_px.
    Precision is per line: a line is justified where it runs inside dark areas or near a target line.
    """
    inks = [i for i in inks if len(i)]
    drawn = np.zeros(t.dark.size, bool)
    precision = 0.0
    if inks:
        px = np.concatenate(inks)
        drawn[px] = True
        n = np.array([len(i) for i in inks])
        justified = np.maximum(t.near_line.ravel()[px], t.dark.ravel()[px])
        precision = (np.add.reduceat(justified, np.cumsum(n) - n) / n).mean()
    recall = t.recall @ credit(near((drawn & ~t.dark.ravel()).reshape(t.dark.shape), t.lines))
    return combine(pool(drawn.reshape(t.dark.shape)), precision, recall, t)


def reward(text: str, target: Target, k: int, *, finished: bool) -> float:
    """Score of the drawn program; 0 when the output was cut off or uses more than k lines."""
    program = Program.parse(text, target.canvas)
    if not finished or program.lines > k:
        return 0.0
    return score(program.inks(), target)[0]
