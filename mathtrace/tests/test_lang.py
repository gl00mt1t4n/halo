from math import cos, gamma, pi, radians, sin

import pytest
from conftest import CANVAS

from mathtrace.config import LANG
from mathtrace.lang import Canvas, Program

WHITE = LANG.tones.index("white")


def render(text: str, canvas: Canvas = CANVAS):
    return Program.parse(text, canvas).render()


def white_at(raster, x: float, y: float) -> bool:
    """Tone of the pixel holding math point (x, y), y up."""
    return raster[raster.shape[0] - 1 - int(y), int(x)] == WHITE


def test_text_round_trips(random_program):
    for seed in range(20):
        program = random_program(seed, 32)
        assert Program.parse(program.text(), CANVAS) == program


@pytest.mark.parametrize(
    "line",
    [
        "ellipse 257 10 5 5 0 white",  # x past the canvas
        "ellipse 10 139 5 5 0 white",  # y past the canvas
        "ellipse 10 10 0 5 0 white",  # zero radius
        "ellipse 10 10 257 5 0 white",  # radius past the cap
        "ellipse 10 10 5 5 26 white",  # angle step past the half turn
        "ellipse -1 10 5 5 0 white",  # sign
        "ellipse 1.5 10 5 5 0 white",  # decimal
        "ellipse ١ 10 5 5 0 white",  # non-ASCII digit
        "ellipse 10 10 5 5 white",  # missing field
        "ellipse 10 10 5 5 0 0 white",  # extra field
        "ellipse 10 10 5 5 0 gray",  # tone not in the language
        "super 10 10 5 5 0 6 white",  # exponent index past the list
        "poly 1 1 2 2 white",  # two corners
        "poly 1 1 2 2 3 3 4 4 5 5 6 6 7 7 8 8 9 9 white",  # nine corners
        "poly 1 1 2 2 3 white",  # odd coordinate count
        "circle 10 10 5 white",  # unknown keyword
        "white",
    ],
)
def test_malformed_lines_draw_nothing_but_count(line):
    program = Program.parse(line, CANVAS)
    assert program.shapes == ()
    assert program.lines == 1


def test_blank_lines_do_not_count():
    assert Program.parse("\n  \nellipse 10 10 5 5 0 white\n\n", CANVAS).lines == 1


def test_later_shapes_paint_over_earlier():
    first, second = "ellipse 100 60 30 30 0 white", "ellipse 120 60 30 30 0 black"
    assert not white_at(render(f"{first}\n{second}"), 110, 60)
    assert white_at(render(f"{second}\n{first}"), 110, 60)


def test_y_points_up():
    raster = render("ellipse 128 5 20 3 0 white")
    assert raster[-8:].any()
    assert not raster[:-8].any()


def test_rotation_is_counterclockwise():
    raster = render("ellipse 128 69 40 4 6 white")  # long axis turned 42 degrees
    t = radians(6 * LANG.angle_step_deg)
    assert white_at(raster, 128 + 30 * cos(t), 69 + 30 * sin(t))
    assert not white_at(raster, 128 + 30 * cos(t), 69 - 30 * sin(t))


def test_full_canvas_polygon_covers_every_pixel_exactly():
    assert render("poly 0 0 256 0 256 138 0 138 white").all()
    assert render("poly 10 10 20 10 20 20 10 20 white").sum() == 100


def test_degenerate_polygon_draws_nothing():
    assert not render("poly 10 10 20 20 30 30 white").any()


@pytest.mark.parametrize("angle", [0, 3])
def test_conic_areas_match_the_math(angle):
    rx, ry = 60, 40
    assert render(f"ellipse 128 69 {rx} {ry} {angle} white").sum() == pytest.approx(pi * rx * ry, rel=0.01)
    for i, n in enumerate(LANG.super_n):
        area = 4 * rx * ry * gamma(1 + 1 / n) ** 2 / gamma(1 + 2 / n)
        assert render(f"super 128 69 {rx} {ry} {angle} {i} white").sum() == pytest.approx(area, rel=0.01)


def test_shapes_clip_at_the_canvas_edge():
    raster = render("ellipse 0 0 20 20 0 white")
    assert raster.sum() == pytest.approx(pi * 400 / 4, rel=0.03)
    assert not raster[:, -20:].any()
    assert not raster[:20].any()
