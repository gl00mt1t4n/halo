"""Contour-only teacher: trace the frame and simplify whole paths under a hard equation budget."""

from dataclasses import replace
from itertools import pairwise

import cv2
import numpy as np

from mathtrace import image, search
from mathtrace.config import SCORE, SEARCH
from mathtrace.lang import Curve, Program
from mathtrace.reward import Target, credit, near, pool

DEFAULT_BUDGET = 384
_TOLS = (8.0, 4.0, 2.25, 1.15, 0.65)
Fit = tuple[float, tuple[Curve, ...]]


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    return cv2.dilate(mask.view(np.uint8), np.ones((2 * radius + 1,) * 2, np.uint8)).astype(bool)


def target(bgr: np.ndarray) -> Target:
    """Keep the base stencil and recover coherent contours even within dark areas."""
    t = image.targets(bgr)
    lum = cv2.cvtColor(cv2.resize(bgr, t.dark.shape[::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)[:, :, 0]
    fine = cv2.Canny(cv2.GaussianBlur(lum, (3, 3), 0.65), 26, 66).astype(bool)
    coarse = cv2.Canny(cv2.GaussianBlur(lum, (5, 5), 1.2), 24, 58).astype(bool)
    supported = _dilate(coarse, 2)
    detail = t.detail.copy()
    for path in image.trace(fine & ~_dilate(t.outline | t.detail, 1)):
        x, y = path.T
        r = fine.shape[0] - 1 - y
        if len(path) >= 16 or (len(path) >= 8 and supported[r, x].mean() >= 0.35):
            detail[r, x] = True

    lines = t.outline | detail
    at = np.flatnonzero(lines)
    _, feature, stats, _ = cv2.connectedComponentsWithStats(detail.view(np.uint8), connectivity=8)
    size = stats[:, cv2.CC_STAT_AREA]
    weight = np.sqrt(np.minimum(size, 40))
    weight[0] = 0
    recall = np.stack(
        [
            t.outline.ravel()[at] / max(t.outline.sum(), 1),
            (weight / np.maximum(size, 1))[feature.ravel()[at]] / max(weight.sum(), 1),
        ]
    )
    paths = image.trace(lines)
    return replace(
        t,
        detail=detail,
        near_line=credit(near(lines, np.arange(lines.size))).reshape(lines.shape),
        shade=np.minimum(1, pool(t.dark) + SCORE.spacing * pool(lines)),
        recall=recall,
        paths=np.concatenate([np.empty((0, 2), int), *paths]),
        bounds=np.cumsum([0, *map(len, paths)]),
    )


def reference(t: Target) -> Program:
    """Uncapped comparison: fit each traced path at the baseline's tightest tolerance."""
    tol = min(SEARCH.tols)
    lines = dict.fromkeys(line for a, b in pairwise(t.bounds) for line in search.fit(t.paths[a:b], tol))
    return Program.parse("\n".join(lines), t.canvas)


def _frontier(t: Target, path: np.ndarray, k: int) -> list[Fit]:
    canvas = t.canvas
    x, y = path.T
    r = canvas.height - 1 - y
    weight = (0.7 + 1.6 * t.outline[r, x].mean()) * len(path) ** 0.92
    closed = len(path) >= 6 and np.linalg.norm(path[0] - path[-1]) <= 1.5
    points = path.astype(np.int32)[:, None, :]
    variants = []
    for tol in _TOLS:
        simple = cv2.approxPolyDP(points, tol, closed)[:, 0, :]
        if closed and len(simple) >= 3:
            simple = np.vstack((simple, simple[0]))
        if len(simple) < 2:
            simple = path[[0, len(path) // 2]]
        variants.append(
            tuple(line for a, b in pairwise(simple) if (a != b).any() for line in search.fit(np.array([a, b]), tol))
        )
        variants.append(tuple(search.fit(path, tol)))
    if closed and (ellipse := search.ellipse(path)):
        variants.append((ellipse,))

    choices: dict[int, Fit] = {}
    for text in dict.fromkeys(variants):
        if not 0 < len(text) <= k:
            continue
        program = Program.parse("\n".join(text), canvas)
        if program.invalid:
            continue
        ink = np.unique(np.concatenate(program.inks()))
        if not len(ink):
            continue
        iy, ix = np.divmod(ink, canvas.width)
        # Compare the rasterized fit and source path in their joint bounding box.
        top, left = min(r.min(), iy.min()), min(x.min(), ix.min())
        shape = max(r.max(), iy.max()) - top + 1, max(x.max(), ix.max()) - left + 1
        source, drawn = (r - top, x - left), (iy - top, ix - left)
        mask = np.ones(shape, np.uint8)
        mask[drawn] = 0
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[source]
        recall = np.maximum(0, 1 - dist / 3).mean()
        mask.fill(1)
        mask[source] = 0
        off = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[drawn]
        precision = np.maximum(0, 1 - off / 3).mean()
        value = weight * precision * recall
        if value > choices.get(program.lines, (0.0, ()))[0]:
            choices[program.lines] = value, program.curves

    frontier: list[Fit] = [(0.0, ())]
    for _, choice in sorted(choices.items()):
        if choice[0] > frontier[-1][0]:
            frontier.append(choice)
    return frontier


def draw(t: Target, k: int = DEFAULT_BUDGET) -> Program:
    """Give each path a cheap fit when possible, then spend remaining equations on fidelity."""
    if k <= 0:
        return Program(t.canvas, ())
    tight = reference(t)
    if tight.lines <= k:
        return tight
    options = [frontier for a, b in pairwise(t.bounds) if len(frontier := _frontier(t, t.paths[a:b], k)) > 1]
    picked = [0] * len(options)
    room = k
    for i in sorted(range(len(options)), key=lambda i: options[i][1][0] / len(options[i][1][1]), reverse=True):
        cost = len(options[i][1][1])
        if cost <= room:
            picked[i] = 1
            room -= cost

    while room:
        best = (0.0, -1, 0, 0)
        for i, fits in enumerate(options):
            value, curves = fits[picked[i]]
            for j in range(picked[i] + 1, len(fits)):
                improved, candidate = fits[j]
                cost = len(candidate) - len(curves)
                if cost > room:
                    break
                best = max(best, ((improved - value) / cost, i, j, cost))
        _, i, j, cost = best
        if i == -1:
            break
        picked[i] = j
        room -= cost
    return Program(t.canvas, tuple(c for fits, i in zip(options, picked, strict=True) for c in fits[i][1]))
