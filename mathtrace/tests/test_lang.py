import re

import numpy as np
import pytest

from mathtrace.lang import Canvas, Program, desmos

CANVAS = Canvas(384, 218)
LINES = [
    "y 0 0 384 218",  # corner to corner
    "x 10 0 30 100 5 218",
    "y 100 50 120 80 140 60 160 90",
    "y 300 10 330 200 360 20 383 150",  # a steep cubic far from the origin
    "x 380 3 200 100 300 150 383 217",
    "ellipse 192 109 60 40",
    "ellipse 0 218 384 1",  # centre on the corner, radius at the cap
]


def render(text: str):
    return Program.parse(text, CANVAS).render()


def test_text_round_trips():
    program = Program.parse("\n".join(LINES), CANVAS)
    assert program.invalid == 0
    assert program.text() == "\n".join(LINES)
    assert Program.parse(program.text(), CANVAS) == program
    assert Program.parse("  y  0 0   384 218 ", CANVAS).text() == "y 0 0 384 218"


@pytest.mark.parametrize(
    "line",
    [
        "y 10 10 10 20",  # X not strictly increasing
        "y 20 10 10 20",
        "x 10 20 30 20",  # Y not strictly increasing
        "y 10 10",  # one point
        "y 1 1 2 2 3 3 4 4 5 5",  # five points
        "y 1 1 2 2 3",  # odd coordinate count
        "y 380 10 385 20",  # X past the canvas
        "x 10 210 20 219",  # Y past the canvas
        "y -1 10 20 20",  # sign
        "y 1.5 10 20 20",  # decimal
        "y ١ 10 20 20",  # non-ASCII digit
        "ellipse 385 10 5 5",  # centre off the canvas
        "ellipse 10 219 5 5",
        "ellipse 10 10 0 5",  # zero radius
        "ellipse 10 10 5 385",  # radius past the cap
        "ellipse 10 10 5",  # missing field
        "ellipse 10 10 5 5 5",  # extra field
        "circle 10 10 5",  # unknown keyword
        "10 10 20 20",
        "y",
    ],
)
def test_malformed_lines_draw_nothing_but_count(line):
    program = Program.parse(line, CANVAS)
    assert program.curves == ()
    assert program.lines == 1
    assert not program.render().any()


def test_blank_lines_do_not_count():
    assert Program.parse("\n  \ny 0 0 10 10\n\n", CANVAS).lines == 1


def test_a_line_inks_every_pixel_it_passes_through_with_y_up():
    # y = 5 for 10 <= x <= 20 runs through pixels 10..20 of row 5 counted from the bottom; x = 20 is pixel 20.
    rows, cols = np.nonzero(render("y 10 5 20 5"))
    assert set(rows) == {CANVAS.height - 1 - 5}
    assert list(cols) == list(range(10, 21))


def test_an_ellipse_is_an_outline():
    raster = render("ellipse 100 100 20 10")
    assert raster[CANVAS.height - 1 - 100, [80, 120]].all()
    assert not raster[CANVAS.height - 1 - 100, 85:115].any()


def curve(latex: str):
    """(x, y) points along a Desmos equation, read back from its LaTeX."""
    if m := re.fullmatch(
        r"\\frac\{\(x-(\d+)\)\^\{2\}\}\{(\d+)\^\{2\}\}\+\\frac\{\(y-(\d+)\)\^\{2\}\}\{(\d+)\^\{2\}\}=1", latex
    ):
        x, rx, y, ry = map(int, m.groups())
        t = np.linspace(0, 2 * np.pi, 400)
        return x + rx * np.cos(t), y + ry * np.sin(t)
    kind, poly, lo, var, hi = re.fullmatch(
        r"([xy])=(.+)\\left\\\{(\d+)\\le ([xy])\\le (\d+)\\right\\\}", latex
    ).groups()
    python = re.sub(r"(\d)([xy])", r"\1*\2", re.sub(r"\^\{(\d)\}", r"**\1", poly))
    s = np.linspace(int(lo), int(hi), 400)
    f = eval(python, {var: s}) * np.ones_like(s)
    return (s, f) if kind == "y" else (f, s)


@pytest.mark.parametrize("line", LINES)
def test_desmos_export_draws_what_the_render_inks(line):
    # Desmos strokes are wider than a pixel, so a probe one pixel off the render still lands on it.
    raster = np.pad(render(line), 1)
    near = raster[1:-1, 1:-1] | raster[:-2, 1:-1] | raster[2:, 1:-1] | raster[1:-1, :-2] | raster[1:-1, 2:]
    x, y = curve(desmos(line))
    col, row = np.floor(x).astype(int), CANVAS.height - 1 - np.floor(y).astype(int)
    on = (col >= 0) & (col < CANVAS.width) & (row >= 0) & (row < CANVAS.height)
    assert on.any()
    assert near[row[on], col[on]].all()
