from dataclasses import asdict, fields

import numpy as np
from conftest import HEAD, INK, face_frame

from mathtrace.config import LANG
from mathtrace.image import targets, tokens
from mathtrace.lang import Canvas, Program
from mathtrace.reward import Target, near


def test_tokens_agree_with_the_longest_line_lang_budgets_for():
    side = LANG.canvas_long
    xs = range(side - LANG.curve_points[1] + 1, side + 1)
    line = "y " + " ".join(f"{x} {side}" for x in xs)
    assert Program.parse(line, Canvas(side, side)).invalid == 0
    assert tokens(line + "\n") == LANG.max_line_tokens


def test_targets_are_deterministic_and_reload_from_npz(face, tmp_path):
    np.savez(tmp_path / "face.npz", **asdict(face))
    for other in (targets(face_frame()), Target(**np.load(tmp_path / "face.npz"))):
        assert all(np.array_equal(getattr(face, f.name), getattr(other, f.name)) for f in fields(Target))


def test_the_head_edge_becomes_outline_and_every_stroke_detail(face):
    # Within 3 px of where they were drawn: the ink ring and the blur before thresholding shift edges by about that.
    def raster(lines: list[str]) -> np.ndarray:
        return Program.parse("\n".join(lines), face.canvas).render()

    head, strokes = raster(INK[:1]), raster(INK[1:])
    assert (near(head, np.flatnonzero(face.outline)) <= 3).all()
    assert (near(strokes, np.flatnonzero(face.detail)) <= 3).all()
    assert all(near(face.detail, ink).min() <= 3 for ink in Program.parse("\n".join(INK[1:]), face.canvas).inks())
    # Dark is the background outside the head, plus its ink ring.
    assert abs(face.dark.mean() - (1 - np.pi * HEAD[2] * HEAD[3] / face.dark.size)) < 0.02
