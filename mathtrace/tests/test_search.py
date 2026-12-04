from timeit import repeat

from conftest import CANVAS

from mathtrace.config import LANG
from mathtrace.lang import Program
from mathtrace.reward import mean_iou
from mathtrace.search import greedy


def test_output_round_trips_within_budget_and_reproduces(random_program):
    target = random_program(0, 32).render()
    text = greedy(target, CANVAS, 16, LANG.shapes, 0).text()
    program = Program.parse(text, CANVAS)
    assert program.invalid == 0
    assert program.lines <= 16
    assert greedy(target, CANVAS, 16, LANG.shapes, 0).text() == text


def test_prefix_scores_never_fall(random_program):
    target = random_program(1, 32).render()
    shapes = greedy(target, CANVAS, 16, LANG.shapes, 0).shapes
    scores = [mean_iou(Program(CANVAS, shapes[:j]).render(), target) for j in range(len(shapes) + 1)]
    assert scores == sorted(scores)


def test_sixteen_shapes_redraw_an_eight_shape_scene(random_program):
    # Worst of 20 seeded scenes measured 0.887 at k=16 (mean 0.946); 0.85 leaves room for sampler changes.
    for seed in range(3):
        target = random_program(seed, 8).render()
        assert mean_iou(greedy(target, CANVAS, 16, LANG.shapes, 0).render(), target) >= 0.85


def test_excluded_kinds_never_appear(random_program):
    target = random_program(2, 32).render()
    assert "super" not in greedy(target, CANVAS, 16, ("poly", "ellipse"), 0).text()


def test_k128_fits_the_per_image_budget(random_program):
    # PLAN section 7: k=128 in 60 s per image.
    target = random_program(0, 128).render()
    assert min(repeat(lambda: greedy(target, CANVAS, 128, LANG.shapes, 0), number=1, repeat=2)) <= 60
