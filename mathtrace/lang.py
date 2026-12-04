"""MathTrace curve language: parse, print, rasterize and export programs.

Black ink on white paper, one Desmos equation per line. The drawing is the union of its lines, so order is free:

    y X0 Y0 X1 Y1 [X2 Y2 [X3 Y3]]   y = the polynomial through the points (X strictly increasing), X0 <= x <= Xn
    x X0 Y0 X1 Y1 [X2 Y2 [X3 Y3]]   x = the polynomial through the points (Y strictly increasing), Y0 <= y <= Yn
    ellipse X Y RX RY               (x-X)^2/RX^2 + (y-Y)^2/RY^2 = 1, 1 <= RX, RY <= LANG.canvas_long

Integers only; every point and centre lies on the canvas [0, W] x [0, H], y up. Pixel (i, j) is the unit square
[i, i+1] x [j, j+1] and is inked when a densely sampled point of a line falls in it. Malformed lines draw nothing
but still count toward the line budget.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from typing import Self

import numpy as np

from mathtrace.config import LANG

Curve = tuple[str, tuple[int, ...]]  # keyword and numbers of a valid line
NODES = LANG.curve_points[1]


@dataclass(frozen=True, slots=True)
class Canvas:
    width: int
    height: int

    def holds(self, x: int, y: int) -> bool:
        return x <= self.width and y <= self.height


def parse_line(line: str, canvas: Canvas) -> Curve | None:
    """The curve a line describes, or None when it is malformed."""
    kind, *fields = line.split() or [""]
    if not all(f.isascii() and f.isdigit() for f in fields):
        return None
    v = tuple(map(int, fields))
    if kind == "ellipse":
        ok = len(v) == 4 and canvas.holds(*v[:2]) and all(1 <= r <= LANG.canvas_long for r in v[2:])
    else:
        ok = (
            kind in ("x", "y")
            and len(v) % 2 == 0
            and LANG.curve_points[0] <= len(v) // 2 <= NODES
            and all(canvas.holds(x, y) for x, y in zip(v[::2], v[1::2], strict=True))
            and all(a < b for a, b in pairwise(v[1::2] if kind == "x" else v[::2]))
        )
    return (kind, v) if ok else None


def _spread(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Owner and index of n[i] samples of each curve i, flattened."""
    owner = np.repeat(np.arange(len(n)), n)
    return owner, np.arange(len(owner)) - (np.cumsum(n) - n)[owner]


def _horner(a: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Polynomial with ascending coefficients a (last axis) at r."""
    p = a[..., -1]
    for j in range(NODES - 2, -1, -1):
        p = p * r + a[..., j]
    return p


def _samples(curves: tuple[Curve, ...]) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Dense samples along the ellipses, then along the polynomial curves: owner index, x, y."""
    if len(ell := np.array([i for i, (kind, _) in enumerate(curves) if kind == "ellipse"], int)):
        x, y, rx, ry = np.array([curves[i][1] for i in ell], float).T
        n = (LANG.density * 4 * (rx + ry)).astype(int) + 2  # 4 (rx + ry) is its L1 length
        owner, i = _spread(n)
        t = (2 * np.pi / (n - 1))[owner] * i
        yield ell[owner], x[owner] + rx[owner] * np.cos(t), y[owner] + ry[owner] * np.sin(t)
    if len(pol := np.array([i for i, (kind, _) in enumerate(curves) if kind != "ellipse"], int)):
        n = np.array([len(curves[i][1]) // 2 for i in pol])
        uf = np.zeros((len(pol), NODES, 2))
        for row, i in enumerate(pol):
            kind, v = curves[i]
            uf[row, : n[row]] = np.reshape(v, (-1, 2))[:, ::-1] if kind == "x" else np.reshape(v, (-1, 2))
        u, c = uf[..., 0], uf[..., 1]
        u0 = u[:, 0].copy()
        u -= u0[:, None]  # local nodes: each curve starts at r = 0 and spans du
        du = u[np.arange(len(pol)), n - 1]
        pad = np.arange(NODES) >= n[:, None]
        u[pad] = (du[:, None] + np.arange(1, NODES + 1))[pad]  # distinct nodes past the domain; their terms are 0
        for j in range(1, NODES):  # divided differences
            c[:, j:] = (c[:, j:] - c[:, j - 1 : -1]) / (u[:, j:] - u[:, :-j])
        c[pad] = 0
        a = c[:, -1:]
        for j in range(NODES - 2, -1, -1):  # Newton form to ascending powers of r
            a = np.pad(a, ((0, 0), (1, 0))) - u[:, j : j + 1] * np.pad(a, ((0, 0), (0, 1)))
            a[:, 0] += c[:, j]
        probe = _horner(a[:, None], du[:, None] * np.linspace(0, 1, LANG.probe))
        n = (LANG.density * (du + np.abs(np.diff(probe)).sum(1))).astype(int) + 2
        owner, i = _spread(n)
        r = (du / (n - 1))[owner] * i
        s, f = u0[owner] + r, _horner(a[owner], r)
        swap = np.array([curves[i][0] == "x" for i in pol])[owner]
        yield pol[owner], np.where(swap, f, s), np.where(swap, s, f)


def _number(a: float) -> str:
    return np.format_float_positional(a, precision=6, unique=False, fractional=False, trim="-")


def desmos(line: str) -> str:
    """The line as a Desmos equation (LaTeX)."""
    kind, *nums = line.split()
    v = [int(n) for n in nums]
    if kind == "ellipse":
        x, y, rx, ry = v
        return rf"\frac{{(x-{x})^{{2}}}}{{{rx}^{{2}}}}+\frac{{(y-{y})^{{2}}}}{{{ry}^{{2}}}}=1"
    pts = np.array(v, float).reshape(-1, 2)
    u, f = (pts[:, 0], pts[:, 1]) if kind == "y" else (pts[:, 1], pts[:, 0])
    var = "x" if kind == "y" else "y"
    c = np.polyfit(u, f, len(u) - 1)
    degree = len(c) - 1
    terms = [
        _number(a) + (f"{var}^{{{degree - i}}}" if degree - i > 1 else var if degree - i else "")
        for i, a in enumerate(c)
        if abs(a) > 1e-9
    ]
    poly = "+".join(terms).replace("+-", "-") or "0"
    return rf"{kind}={poly}\left\{{{int(u[0])}\le {var}\le {int(u[-1])}\right\}}"


def _collapse(keys: np.ndarray) -> np.ndarray:
    """Keys without repeats in a row."""
    return keys[np.diff(keys, prepend=-1) != 0]


@dataclass(frozen=True, slots=True)
class Program:
    canvas: Canvas
    curves: tuple[Curve, ...]
    invalid: int = 0  # malformed lines: they draw nothing but count toward the budget

    @property
    def lines(self) -> int:
        return len(self.curves) + self.invalid

    @classmethod
    def parse(cls, text: str, canvas: Canvas) -> Self:
        parsed = [parse_line(line, canvas) for line in text.splitlines() if line.strip()]
        curves = tuple(c for c in parsed if c is not None)
        return cls(canvas, curves, len(parsed) - len(curves))

    def text(self) -> str:
        return "\n".join(" ".join((kind, *map(str, v))) for kind, v in self.curves)

    def _keys(self) -> np.ndarray:
        """owner * pixels + flat raster index (row 0 at the top) of every sample on the canvas, runs collapsed."""
        w, h = self.canvas.width, self.canvas.height
        keys = [np.empty(0)]
        for owner, x, y in _samples(self.curves):
            keep = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            keys.append((owner[keep] * h + h - 1 - np.floor(y[keep])) * w + np.floor(x[keep]))
        return _collapse(np.concatenate(keys).astype(int))

    def inks(self) -> list[np.ndarray]:
        """Flat raster indices each curve inks, once each, in curve order."""
        owner, pixel = np.divmod(_collapse(np.sort(self._keys())), self.canvas.width * self.canvas.height)
        return np.split(pixel, np.searchsorted(owner, np.arange(1, len(self.curves))))[: len(self.curves)]

    def render(self) -> np.ndarray:
        """Ink raster, row 0 at the top."""
        drawn = np.zeros(self.canvas.height * self.canvas.width, bool)
        drawn[self._keys() % drawn.size] = True
        return drawn.reshape(self.canvas.height, self.canvas.width)
