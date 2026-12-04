from timeit import timeit

from conftest import CANVAS, frame

from mathtrace.config import LANG
from mathtrace.image import Outlines, stencil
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
    # Worst of 20 seeded scenes measured 0.918 at k=16 (mean 0.968); 0.85 leaves room for sampler changes.
    for seed in range(3):
        target = random_program(seed, 8).render()
        assert mean_iou(greedy(target, CANVAS, 16, LANG.shapes, 0).render(), target) >= 0.85


def test_excluded_kinds_never_appear(random_program):
    target = random_program(2, 32).render()
    assert "super" not in greedy(target, CANVAS, 16, ("poly", "ellipse"), 0).text()


def test_search_beats_the_tracer_from_k32(random_program):
    # PLAN section 7. Tracer top-k copies the largest regions outright and still wins at k <= 16 on 2 of 6 seeds.
    for seed in range(2):
        tones = stencil(frame(random_program(seed, 128).render()))
        outlines = Outlines.of(tones)
        program = greedy(tones, outlines.canvas, 32, LANG.shapes, 0)
        assert mean_iou(program.render(), tones) > mean_iou(outlines.topk(32).render(), tones)


def test_k128_fits_the_per_image_budget(random_program):
    # PLAN section 7: k=128 in 60 s per image; measured 14.7 s on the powersave governor.
    target = random_program(0, 128).render()
    assert timeit(lambda: greedy(target, CANVAS, 128, LANG.shapes, 0), number=1) <= 60
