from conftest import face_frame

from mathtrace import contour, contour_eval


def test_saved_teacher_beats_blank_and_dark_area_hatching(tmp_path):
    target = contour.target(face_frame())
    budget = contour.DEFAULT_BUDGET
    teacher = contour.draw(target, budget).text()
    saved = tmp_path / "completion.txt"
    saved.write_text(teacher, encoding="utf-8")
    clean = contour_eval.score_file(saved, target, budget)
    assert clean.valid and not clean.over_budget
    assert min(clean.precision, clean.outline_recall, clean.detail_recall, clean.fidelity) > 0.7

    blank = contour_eval.score(" \n", target, budget)
    assert blank == contour_eval.ContourScore(valid=False, over_budget=False)

    hatch = "y 10 100 100 100"  # deep in the dark background, away from any contour
    hatch_only = contour_eval.score(hatch, target, budget)
    assert hatch_only == contour_eval.ContourScore(valid=True, over_budget=False)
    dirty = contour_eval.score(f"{teacher}\n{hatch}", target, budget)
    assert dirty.precision < clean.precision
    assert dirty.fidelity < clean.fidelity
    assert dirty.outline_recall == clean.outline_recall
    assert dirty.detail_recall == clean.detail_recall


def test_malformed_and_oversized_completions_earn_no_quality(face):
    line = "ellipse 192 100 68 83"
    assert contour_eval.score(line, face, 1).fidelity > 0
    assert contour_eval.score(f"{line}\nnot an equation", face, 2) == contour_eval.ContourScore(False, False)
    assert contour_eval.score(f"{line}\nnot an equation", face, 1) == contour_eval.ContourScore(False, True)
    assert contour_eval.score(f"{line}\ny 0 0 {'9' * 5000} 0", face, 2) == contour_eval.ContourScore(False, False)
    budget = contour.DEFAULT_BUDGET
    assert contour_eval.score((line + "\n") * (budget + 1), face, budget) == contour_eval.ContourScore(True, True)


def test_valid_equation_that_draws_no_pixels_earns_no_quality(face):
    text = f"y 0 {face.canvas.height} {face.canvas.width} {face.canvas.height}"
    assert contour_eval.score(text, face, 1) == contour_eval.ContourScore(True, False)
