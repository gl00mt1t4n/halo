from mathtrace.config import LANG
from mathtrace.image import tokens
from mathtrace.lang import Canvas, Program


def test_tokens_agree_with_the_longest_line_lang_budgets_for():
    side = LANG.canvas_long
    xs = range(side - LANG.curve_points[1] + 1, side + 1)
    line = "y " + " ".join(f"{x} {side}" for x in xs)
    assert Program.parse(line, Canvas(side, side)).invalid == 0
    assert tokens(line + "\n") == LANG.max_line_tokens
