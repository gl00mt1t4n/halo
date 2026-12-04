from timeit import timeit

import numpy as np

from mathtrace.config import LANG
from mathtrace.image import targets
from mathtrace.lang import Program
from mathtrace.reward import score
from mathtrace.search import draw


def test_every_prefix_is_a_valid_drawing_that_scores_no_lower(face):
    program = draw(face, LANG.k_max)
    inks = program.inks()
    scores = []
    for j in range(len(program.curves) + 1):
        prefix = Program(face.canvas, program.curves[:j])
        assert Program.parse(prefix.text(), face.canvas) == prefix
        scores.append(score(inks[:j], face)[0])
    assert (np.diff(scores) > -1e-12).all()  # the search adds gains in a different order than score sums them
    assert scores[-1] >= 0.9  # as high as the face's complete drawing scores


def test_128_lines_at_384_wide_fit_the_per_image_budget():
    # PLAN section 7: 3 s per image, here on noise, the busiest frame there is.
    noise = targets(np.random.default_rng(0).integers(0, 256, (432, 768, 3), np.uint8))
    assert noise.canvas.width == LANG.canvas_long
    assert timeit(lambda: draw(noise, LANG.k_max), number=1) <= 3
