"""MathTrace shape language: parse, print and rasterize programs.

A program is one shape per line, painted in order over the canvas background:

    poly X Y X Y X Y ... TONE      3 to 8 corners, even-odd fill
    ellipse X Y RX RY A TONE
    super X Y RX RY A N TONE       |u/RX|^n + |v/RY|^n <= 1 with n = LANG.super_n[N]

Integers only. The canvas is the rectangle [0, W] x [0, H] with y up; pixel (i, j) is the unit square
[i, i+1] x [j, j+1] and is painted when its centre lies inside the shape, the rule Desmos draws by.
A turns the shape counterclockwise in LANG.angle_step_deg steps. Malformed lines draw nothing but still
count toward the line budget.
"""

from dataclasses import dataclass
from math import ceil, cos, floor, hypot, radians, sin
from typing import ClassVar, Self

import numpy as np

from mathtrace.config import LANG, SYNTH

TONE = {name: i for i, name in enumerate(LANG.tones)}
R_MAX = LANG.canvas_long


@dataclass(frozen=True, slots=True)
class Canvas:
    width: int
    height: int
    background: int  # tone index

    def blank(self) -> np.ndarray:
        """Background raster, row 0 at the top."""
        return np.full((self.height, self.width), self.background, np.uint8)

    def holds(self, x: int, y: int) -> bool:
        return x <= self.width and y <= self.height


def _span(lo: float, hi: float, size: int) -> tuple[int, int]:
    """First and last pixel whose centre can fall in [lo, hi], clipped to the raster."""
    return max(ceil(lo - 0.5), 0), min(floor(hi - 0.5), size - 1)


def _paint(raster: np.ndarray, col: int, row: int, mask: np.ndarray, tone: int) -> None:
    """Paint a bottom-up mask whose corner pixel is (col, row) onto the top-down raster."""
    top = raster.shape[0] - row
    np.copyto(raster[top - mask.shape[0] : top, col : col + mask.shape[1]], tone, where=mask[::-1])


def _power(a: np.ndarray, n: float) -> np.ndarray:
    """|a| ** n for half-integer n, reusing a: squarings and one square root beat np.power several times over."""
    whole = int(n)
    if whole % 2 or whole != n:
        np.abs(a, out=a)  # even integer powers do not need it
    out = np.sqrt(a) if whole != n else None
    while whole:
        if whole & 1:
            if out is None:
                out = a if whole == 1 else a.copy()  # the last factor can be a itself
            else:
                out *= a
        whole >>= 1
        if whole:
            a *= a
    return out


def _paint_conic(raster: np.ndarray, shape: "Ellipse | Super", exponent: float) -> None:
    t = radians(shape.angle * LANG.angle_step_deg)
    c, s = cos(t), sin(t)
    if exponent <= 2:  # inside the ellipse with the same radii
        ex, ey = hypot(shape.rx * c, shape.ry * s), hypot(shape.rx * s, shape.ry * c)
    else:  # inside its rotated bounding rectangle
        ex, ey = abs(shape.rx * c) + abs(shape.ry * s), abs(shape.rx * s) + abs(shape.ry * c)
    h, w = raster.shape
    c0, c1 = _span(shape.x - ex, shape.x + ex, w)
    r0, r1 = _span(shape.y - ey, shape.y + ey, h)
    if c0 > c1 or r0 > r1:
        return
    dx = np.arange(c0, c1 + 1, dtype=np.float32) + (0.5 - shape.x)
    dy = np.arange(r0, r1 + 1, dtype=np.float32) + (0.5 - shape.y)
    # Coordinates along the shape's own axes, already divided by its radii.
    u = _power(np.add.outer(dy * (s / shape.rx), dx * (c / shape.rx)), exponent)
    u += _power(np.subtract.outer(dy * (c / shape.ry), dx * (s / shape.ry)), exponent)
    _paint(raster, c0, r0, u <= 1 + 1e-6, shape.tone)


@dataclass(frozen=True, slots=True)
class Poly:
    keyword: ClassVar[str] = "poly"
    points: tuple[tuple[int, int], ...]
    tone: int

    @classmethod
    def build(cls, nums: list[int], tone: int, canvas: Canvas) -> Self | None:
        corners = len(nums) // 2
        if len(nums) % 2 or not LANG.poly_corners[0] <= corners <= LANG.poly_corners[1]:
            return None
        points = tuple(zip(nums[0::2], nums[1::2], strict=True))
        return cls(points, tone) if all(canvas.holds(x, y) for x, y in points) else None

    def text(self) -> str:
        return " ".join(["poly", *(f"{x} {y}" for x, y in self.points), LANG.tones[self.tone]])

    def paint(self, raster: np.ndarray) -> None:
        h, w = raster.shape
        pts = self.points
        c0, c1 = _span(min(x for x, _ in pts), max(x for x, _ in pts), w)
        r0, r1 = _span(min(y for _, y in pts), max(y for _, y in pts), h)
        if c0 > c1 or r0 > r1:
            return
        # Even-odd fill: each edge crossing a row centre flips every pixel centre to its right.
        # Vertices are integers and centres half-integers, so no centre row ever passes through a vertex.
        ring = np.array((*pts, pts[0]), float)
        x1, y1, x2, y2 = ring[:-1, 0], ring[:-1, 1], ring[1:, 0], ring[1:, 1]
        yc = np.arange(r0 + 0.5, r1 + 1)
        row, edge = np.nonzero((y1 > yc[:, None]) != (y2 > yc[:, None]))
        x_cross = x1[edge] + (yc[row] - y1[edge]) * (x2[edge] - x1[edge]) / (y2[edge] - y1[edge])
        cols = c1 - c0 + 1
        col = np.ceil(x_cross - (c0 + 0.5)).astype(np.intp)  # first centre right of it; in 0..cols on the canvas
        flips = np.bincount(row * (cols + 1) + col, minlength=len(yc) * (cols + 1)).reshape(len(yc), cols + 1)
        parity = np.cumsum(flips[:, :cols], axis=1, dtype=np.uint8)  # wraps at 256, parity survives
        parity &= 1
        _paint(raster, c0, r0, parity.view(bool), self.tone)


@dataclass(frozen=True, slots=True)
class Ellipse:
    keyword: ClassVar[str] = "ellipse"
    x: int
    y: int
    rx: int
    ry: int
    angle: int
    tone: int

    @classmethod
    def build(cls, nums: list[int], tone: int, canvas: Canvas) -> Self | None:
        if len(nums) != 5:
            return None
        x, y, rx, ry, angle = nums
        ok = canvas.holds(x, y) and 0 < rx <= R_MAX and 0 < ry <= R_MAX and angle < LANG.angle_steps
        return cls(x, y, rx, ry, angle, tone) if ok else None

    def text(self) -> str:
        return f"ellipse {self.x} {self.y} {self.rx} {self.ry} {self.angle} {LANG.tones[self.tone]}"

    def paint(self, raster: np.ndarray) -> None:
        _paint_conic(raster, self, 2)


@dataclass(frozen=True, slots=True)
class Super:
    keyword: ClassVar[str] = "super"
    x: int
    y: int
    rx: int
    ry: int
    angle: int
    n: int  # index into LANG.super_n
    tone: int

    @classmethod
    def build(cls, nums: list[int], tone: int, canvas: Canvas) -> Self | None:
        if len(nums) != 6:
            return None
        x, y, rx, ry, angle, n = nums
        ok = canvas.holds(x, y) and 0 < rx <= R_MAX and 0 < ry <= R_MAX
        ok = ok and angle < LANG.angle_steps and n < len(LANG.super_n)
        return cls(x, y, rx, ry, angle, n, tone) if ok else None

    def text(self) -> str:
        return f"super {self.x} {self.y} {self.rx} {self.ry} {self.angle} {self.n} {LANG.tones[self.tone]}"

    def paint(self, raster: np.ndarray) -> None:
        _paint_conic(raster, self, LANG.super_n[self.n])


Shape = Poly | Ellipse | Super
KINDS: dict[str, type[Shape]] = {k.keyword: k for k in (Poly, Ellipse, Super) if k.keyword in LANG.shapes}


def sample_shape(rng: np.random.Generator, canvas: Canvas, kind: str, x: int, y: int, tone: int) -> Shape:
    """A random shape of this kind around (x, y) on the canvas: log-uniform half extents, uniform corners, angle, n."""
    rx, ry = np.exp(rng.uniform(*np.log(SYNTH.half_extent), 2)).astype(int).tolist()
    if kind == "poly":
        corners = rng.integers(LANG.poly_corners[0], LANG.poly_corners[1] + 1)
        xs = np.clip(x + rng.integers(-rx, rx + 1, corners), 0, canvas.width)
        ys = np.clip(y + rng.integers(-ry, ry + 1, corners), 0, canvas.height)
        order = np.argsort(np.arctan2(ys - y, xs - x))  # corners sorted around (x, y): a simple, star-shaped outline
        return Poly(tuple(zip(xs[order].tolist(), ys[order].tolist(), strict=True)), tone)
    angle = int(rng.integers(LANG.angle_steps))
    if kind == "ellipse":
        return Ellipse(x, y, rx, ry, angle, tone)
    return Super(x, y, rx, ry, angle, int(rng.integers(len(LANG.super_n))), tone)


def parse_line(line: str, canvas: Canvas) -> Shape | None:
    """The shape a line describes, or None when it is malformed."""
    tokens = line.split()
    kind = KINDS.get(tokens[0]) if tokens else None
    if kind is None or tokens[-1] not in TONE:
        return None
    fields = tokens[1:-1]
    if not all(f.isascii() and f.isdigit() for f in fields):
        return None
    return kind.build([int(f) for f in fields], TONE[tokens[-1]], canvas)


@dataclass(frozen=True, slots=True)
class Program:
    canvas: Canvas
    shapes: tuple[Shape, ...]
    invalid: int = 0  # malformed lines: they draw nothing but count toward the budget

    @property
    def lines(self) -> int:
        return len(self.shapes) + self.invalid

    @classmethod
    def parse(cls, text: str, canvas: Canvas) -> Self:
        shapes: list[Shape] = []
        invalid = 0
        for line in text.splitlines():
            if not line.strip():
                continue
            shape = parse_line(line, canvas)
            if shape is None:
                invalid += 1
            else:
                shapes.append(shape)
        return cls(canvas, tuple(shapes), invalid)

    def text(self) -> str:
        return "\n".join(shape.text() for shape in self.shapes)

    def render(self) -> np.ndarray:
        """Tone raster (row 0 at the top): the background, then every shape in order."""
        raster = self.canvas.blank()
        for shape in self.shapes:
            shape.paint(raster)
        return raster
