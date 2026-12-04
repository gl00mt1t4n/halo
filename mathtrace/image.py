"""Film frame -> drawing target: dark areas to hatch, target lines to trace, and what the score and search need."""

import re

import cv2
import numpy as np

from mathtrace.config import FRAMES, LANG, SCORE, STENCIL
from mathtrace.reward import Target, credit, near, pool

_TOKEN = re.compile(r"\d| ?[^\W\d_]+|\s")  # Qwen's pretokenizer splits digits and lets a word absorb one leading space
STEPS = (
    (0, 1),
    (1, 0),
    (0, -1),
    (-1, 0),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)  # 4-neighbours first, so walks hug lines


def tokens(text: str) -> int:
    """Qwen3 token count upper bound: one per digit, word and other whitespace char, as Lang.max_line_tokens assumes."""
    return len(_TOKEN.findall(text))


def crop_bars(bgr: np.ndarray) -> np.ndarray:
    """A frame, or a stack of frames, cut to the box outside the letterbox and pillarbox bars they all share."""
    lit = (bgr.max(-1) > FRAMES.bars).reshape(-1, *bgr.shape[-3:-1]).any(0)
    rows, cols = np.flatnonzero(lit.any(1)), np.flatnonzero(lit.any(0))
    return bgr[..., rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1, :]


def ring(img: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """The 8 neighbours of every pixel clockwise from north, and the number of separate branches leaving it."""
    p = np.pad(img.astype(np.uint8), 1)
    n = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
    return n, sum((n[i] == 0) & (n[(i + 1) % 8] == 1) for i in range(8))


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning to 1 px centre lines."""
    img = mask.astype(np.uint8)
    while True:
        changed = False
        for first in (True, False):
            n, a = ring(img)
            side = (n[0] * n[2] * n[4], n[2] * n[4] * n[6]) if first else (n[0] * n[2] * n[6], n[0] * n[4] * n[6])
            kill = (img == 1) & (sum(n) >= 2) & (sum(n) <= 6) & (a == 1) & (side[0] == 0) & (side[1] == 0)
            if kill.any():
                img[kill], changed = 0, True
        if not changed:
            return img.astype(bool)


def _next(p: tuple[int, int], left: set[tuple[int, int]]) -> list[tuple[int, int]]:
    return [q for q in ((p[0] + dr, p[1] + dc) for dr, dc in STEPS) if q in left]


def trace(skel: np.ndarray) -> list[np.ndarray]:
    """Ordered pixel paths (x, y up) of a 1 px skeleton, cut at junctions; shorter than STENCIL.min_detail_px dropped."""
    h = skel.shape[0]
    core = skel & (ring(skel)[1] <= 2)
    _, lab = cv2.connectedComponents(core.view(np.uint8), connectivity=8)
    rc, ids = np.argwhere(core), lab[core]
    order = np.argsort(ids, kind="stable")
    out = []
    for comp in np.split(rc[order], np.flatnonzero(np.diff(ids[order])) + 1):
        left = set(map(tuple, comp.tolist()))
        while left:  # one walk per branch, from an end when there is one, until every pixel is used
            path = [min([p for p in left if len(_next(p, left)) <= 1] or left)]
            left.discard(path[0])
            while nxt := _next(path[-1], left):
                path.append(nxt[0])
                left.discard(nxt[0])
            if len(path) >= STENCIL.min_detail_px:
                out.append(np.array([(c, h - 1 - r) for r, c in path]))
    return out


def targets(bgr: np.ndarray) -> Target:
    """Dark areas to hatch and target lines to trace: thinned ink, and the light side of dark-area edges."""
    h, w = bgr.shape[:2]
    scale = LANG.canvas_long / max(h, w)
    size = (round(w * scale), round(h * scale))
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
    _, light = cv2.threshold(cv2.GaussianBlur(gray, (STENCIL.blur,) * 2, 0), 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    clean = np.ones((STENCIL.clean,) * 2, np.uint8)
    dark = cv2.morphologyEx(cv2.morphologyEx(light, cv2.MORPH_OPEN, clean), cv2.MORPH_CLOSE, clean) == 0
    ink = cv2.adaptiveThreshold(
        gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, STENCIL.ink_block, STENCIL.ink_offset
    )
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((STENCIL.ink_open,) * 2, np.uint8)).astype(bool)
    outline = ~dark & cv2.dilate(dark.view(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    detail = thin(ink & ~dark) & ~outline
    _, feature, stats, _ = cv2.connectedComponentsWithStats(detail.view(np.uint8), connectivity=8)
    px = stats[:, cv2.CC_STAT_AREA]
    weight = np.where(px >= STENCIL.min_detail_px, np.minimum(px, SCORE.feature_px), 0)
    weight[0] = 0  # the background
    detail &= (weight > 0)[feature]
    outline = thin(outline)
    lines = outline | detail
    at = np.flatnonzero(lines)
    paths = trace(lines)
    return Target(
        dark=dark,
        outline=outline,
        detail=detail,
        near_line=credit(near(lines, np.arange(lines.size))).reshape(lines.shape),
        shade=np.minimum(1, pool(dark) + SCORE.spacing * pool(lines)),
        recall=np.stack(
            [outline.ravel()[at] / max(outline.sum(), 1), (weight / px)[feature.ravel()[at]] / max(weight.sum(), 1)]
        ),
        paths=np.concatenate([np.empty((0, 2), int), *paths]),
        bounds=np.cumsum([0, *map(len, paths)]),
    )
