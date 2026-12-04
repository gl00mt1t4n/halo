"""Search baseline: fit candidate lines to the target, then pick them greedily. Every prefix is the answer at that budget."""

import heapq
from itertools import pairwise

import numpy as np

from mathtrace.config import LANG, SCORE, SEARCH
from mathtrace.lang import Curve, Program, parse_line
from mathtrace.reward import Target, cells, combine, credit, near, score


def fit(path: np.ndarray, tol: float) -> list[str]:
    """Polynomial lines through 2-4 points of the path, split until each stays within tol px of it."""
    for kind, a in (("y", 0), ("x", 1)):
        p = path if path[-1, a] >= path[0, a] else path[::-1]
        if not (np.diff(p[:, a]) >= 0).all():
            continue
        for k in range(LANG.curve_points[0], LANG.curve_points[1] + 1):
            pts = p[np.linspace(0, len(p) - 1, k).round().astype(int)]
            if (np.diff(pts[:, a]) > 0).all():
                c = np.polyfit(pts[:, a], pts[:, 1 - a], k - 1)
                if np.abs(np.polyval(c, p[:, a]) - p[:, 1 - a]).max() <= tol:
                    return [f"{kind} " + " ".join(map(str, pts.ravel().tolist()))]
    m = len(path) // 2
    return fit(path[: m + 1], tol) + fit(path[m:], tol)


def ellipse(path: np.ndarray) -> str | None:
    """The ellipse fitted to the path, if it is within SEARCH.ellipse_tilt_deg of upright and the path keeps within
    SEARCH.ellipse_fit_px of it on average."""
    mid = path.mean(0)
    x, y = (path - mid).T
    a, b, c, d, e = np.linalg.lstsq(np.c_[x * x, x * y, y * y, x, y], np.ones(len(x)), rcond=None)[0]
    m = np.array([[a, b / 2], [b / 2, c]])  # the conic is p.m.p + (d, e).p = 1
    lam, vec = np.linalg.eigh(m)
    if lam[0] <= 0:
        return None
    centre = -np.linalg.solve(m, (d, e)) / 2
    g = 1 + centre @ m @ centre  # (p - centre).m.(p - centre) = g
    tilt = np.degrees(np.arctan2(abs(vec[1, 0]), abs(vec[0, 0])))  # of the first axis from the x axis
    if min(tilt, 90 - tilt) >= SEARCH.ellipse_tilt_deg:
        return None
    (x, y), (rx, ry) = mid + centre, np.sqrt(g / lam)[:: 1 if tilt < 45 else -1]
    off = np.abs(np.hypot((path[:, 0] - x) / rx, (path[:, 1] - y) / ry) - 1) * min(rx, ry)
    return (
        f"ellipse {round(x)} {round(y)} {max(1, round(rx))} {max(1, round(ry))}"
        if off.mean() < SEARCH.ellipse_fit_px
        else None
    )


def propose(t: Target) -> list[Curve]:
    """Candidate lines: curves fitted to every traced target line at each tolerance, ellipses that lie on target
    lines, and hatching rows across dark areas."""
    canvas, h = t.canvas, t.dark.shape[0]
    lines = []
    for a, b in pairwise(t.bounds):
        path = t.paths[a:b]
        lines += [line for tol in SEARCH.tols for line in fit(path, tol)]
        if len(path) >= SEARCH.ellipse_min_px and (e := ellipse(path)) and (curve := parse_line(e, canvas)):
            on = t.near_line.ravel()[Program(canvas, (curve,)).inks()[0]]
            lines += [e] if on.mean() >= SEARCH.ellipse_on_lines else []
    for r in range(SCORE.spacing // 2, h, SCORE.spacing):
        edges = np.flatnonzero(np.diff(np.r_[0, t.dark[r], 0]))
        y = h - 1 - r
        lines += [
            f"y {a} {y} {b - 1} {y}" for a, b in zip(edges[::2], edges[1::2], strict=True) if b - a >= SCORE.spacing
        ]
    return [curve for line in dict.fromkeys(lines) if (curve := parse_line(line, canvas))]


def draw(t: Target, k: int) -> Program:
    """Up to k lines in importance order: lazy greedy, each line the candidate that raises the score most."""
    canvas, (h, w) = t.canvas, t.dark.shape
    cands = propose(t)
    inks = Program(canvas, tuple(cands)).inks()
    dark = t.dark.ravel()
    cell, area = cells(h, w)
    lines = np.full((h, w), -1)
    lines.ravel()[t.lines] = np.arange(len(t.lines))  # each target line pixel's place in t.recall
    r = int(SCORE.far)

    def cover(ink: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Target line pixels within SCORE.far of a line's light-area ink, and the credit it gives each."""
        y, x = np.divmod(ink[~dark[ink]], w)
        if not len(y):
            return np.empty(0, int), np.empty(0)
        y0, x0 = max(y.min() - r, 0), max(x.min() - r, 0)
        window = lines[y0 : y.max() + r + 1, x0 : x.max() + r + 1]
        mask = np.zeros(window.shape, bool)
        mask[y - y0, x - x0] = True
        at = np.flatnonzero(window >= 0)
        return window.ravel()[at], credit(near(mask, at))

    precision = [np.maximum(t.near_line.ravel()[ink], dark[ink]).mean() for ink in inks]
    covers = [cover(ink) for ink in inks]
    # The drawing so far, as the running sums its score is made of.
    drawn, count, got = np.zeros(dark.size, bool), np.zeros(len(area)), np.zeros(len(t.lines))
    recall, total, n, best = np.zeros(2), 0.0, 0, score([], t)[0]

    def rise(i: int) -> np.ndarray:
        idx, c = covers[i]
        return t.recall[:, idx] @ np.maximum(c - got[idx], 0)

    def gain(i: int) -> float:
        new = inks[i][~drawn[inks[i]]]
        darkness = (count + np.bincount(cell[new], minlength=len(area))) / area
        return combine(darkness, (total + precision[i]) / (n + 1), recall + rise(i), t)[0] - best

    heap = [(-gain(i), i) for i in range(len(cands))]
    heapq.heapify(heap)
    chosen = []
    while heap and len(chosen) < k:
        _, i = heapq.heappop(heap)
        g = gain(i)
        if heap and g < -heap[0][0]:  # a stale bound: requeue at its current gain
            heapq.heappush(heap, (-g, i))
        elif g > 0:
            new = inks[i][~drawn[inks[i]]]
            drawn[new] = True
            count += np.bincount(cell[new], minlength=len(area))
            recall += rise(i)
            idx, c = covers[i]
            got[idx] = np.maximum(got[idx], c)
            total, n, best = total + precision[i], n + 1, best + g
            chosen.append(cands[i])
    return Program(canvas, tuple(chosen))
