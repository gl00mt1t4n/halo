"""Film frame -> tone raster (stencil) -> region outlines: the model's prompt and the tracer baseline."""

import re
from dataclasses import dataclass
from typing import Self

import cv2
import numpy as np

from mathtrace.config import LANG, STENCIL, TRACE
from mathtrace.lang import TONE, Canvas, Poly, Program

_TOKEN = re.compile(r"\d| ?[^\W\d_]+|\s")  # Qwen's pretokenizer splits digits and lets a word absorb one leading space


def tokens(text: str) -> int:
    """Qwen3 token count upper bound: one per digit, word and other whitespace char, as Lang.max_line_tokens assumes."""
    return len(_TOKEN.findall(text))


def stencil(bgr: np.ndarray) -> np.ndarray:
    """Tone raster of a BGR frame: long side LANG.canvas_long, one global Otsu threshold, specks cleaned."""
    h, w = bgr.shape[:2]
    scale = LANG.canvas_long / max(h, w)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(gray, (STENCIL.blur, STENCIL.blur), 0)
    _, tones = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY | cv2.THRESH_OTSU)  # dark -> 0 black, bright -> 1 white
    kernel = np.ones((STENCIL.clean, STENCIL.clean), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(tones, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)


def _simplify(points: np.ndarray, eps: float) -> np.ndarray:
    return cv2.approxPolyDP(points, eps, closed=True)[:, 0]


def _borders(mask: np.ndarray, *, holes: bool, offset: tuple[int, int] = (0, 0)) -> list[np.ndarray]:
    """Outer borders of the mask's 8-connected components, or with holes=True of the 4-connected holes inside them."""
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE, offset=offset)
    return [c for c, (*_, parent) in zip(contours, tree[0] if contours else (), strict=True) if (parent >= 0) == holes]


@dataclass(frozen=True, slots=True)
class Outlines:
    """Outer boundary of every connected tone region, largest first; painting them in order redraws the raster."""

    canvas: Canvas
    regions: tuple[tuple[int, np.ndarray], ...]  # (tone, int32 corners in canvas coordinates)

    @classmethod
    def of(cls, tones: np.ndarray) -> Self:
        h, w = tones.shape
        # On the 2x mask, contour point (u, v) of pixel block (c, r) is a corner of the unit square: (u+1)//2 maps
        # the left/top sub-pixel to c and the right/bottom one to c+1, so outlines run along pixel edges.
        black = cv2.resize((tones == TONE["black"]).view(np.uint8), (2 * w, 2 * h), interpolation=cv2.INTER_NEAREST)
        # Black regions are 8-connected and white ones 4-connected, so outlines nest and never cross at a diagonal.
        # White regions are exactly the holes of black once the canvas is framed in black.
        # ponytail: two tones only; v2's gray needs labelled components per tone.
        framed = cv2.copyMakeBorder(black, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=1)
        contours = [(TONE["black"], c) for c in _borders(black, holes=False)]
        contours += [(TONE["white"], c) for c in _borders(framed, holes=True, offset=(-2, -2))]
        found = []
        for tone, contour in contours:
            points = (contour[:, 0] + 1) // 2
            points[:, 1] = h - points[:, 1]
            if (area := cv2.contourArea(points)) >= TRACE.min_region_px:
                found.append((area, tone, points))
        found.sort(key=lambda region: -region[0])
        return cls(Canvas(w, h, found[0][1]), tuple((tone, points) for _, tone, points in found[1:]))

    def _body(self, eps: float) -> str | None:
        """Region lines simplified at eps, or None as soon as they overflow the input budget."""
        lines, used = [], -1  # n lines are joined by n-1 newlines
        for tone, points in self.regions:
            corners = _simplify(points, eps)
            if len(corners) >= LANG.poly_corners[0]:
                lines.append(" ".join([LANG.tones[tone], *map(str, corners.ravel().tolist())]))
                used += tokens(lines[-1]) + 1
                if used > TRACE.input_tokens:
                    return None
        return "\n".join(lines)

    def prompt(self, k: int) -> str:
        """Header, then one `TONE X Y X Y ...` line per region, outer first, simplified until it fits the input budget."""
        eps = TRACE.eps
        while (body := self._body(eps)) is None:
            eps *= TRACE.eps_growth
        c = self.canvas
        return f"canvas {c.width} {c.height} background {LANG.tones[c.background]} budget {k}\n{body}"

    def topk(self, k: int) -> Program:
        """Tracer baseline: the k largest regions, each simplified to a valid poly."""
        shapes = []
        for tone, points in self.regions:
            if len(shapes) == k:
                break
            eps = TRACE.eps
            while len(corners := _simplify(points, eps)) > LANG.poly_corners[1]:
                eps *= TRACE.eps_growth
            if len(corners) >= LANG.poly_corners[0]:
                shapes.append(Poly(tuple(map(tuple, corners.tolist())), tone))
        return Program(self.canvas, tuple(shapes))
