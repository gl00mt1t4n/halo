"""What a frame asks to be drawn, and how a drawing scores against it. Numpy only: the judged eval image has no cv2."""

from dataclasses import dataclass
from functools import cache

import numpy as np

from mathtrace.config import SCORE
from mathtrace.lang import Canvas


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
