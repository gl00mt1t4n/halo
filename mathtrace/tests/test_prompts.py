from mathtrace.config import LANG, PROMPTS
from mathtrace.lang import Canvas, Program
from mathtrace.prompts import EXAMPLE, SPLITS, categories, subjects


def test_splits_hold_every_category_once():
    split = categories()
    names = [c for s in SPLITS for c in split[s]]
    assert len(names) == len(set(names)) == 345
    assert (len(split["test"]), len(split["val"])) == (PROMPTS.test, PROMPTS.val)


def test_held_out_prompts_never_name_a_train_category():
    train = set(categories()["train"])
    assert all(c not in train for s in ("val", "test") for c, _ in subjects(s))
    assert len(subjects("train")) == len(categories()["train"]) * len(PROMPTS.styles)


def test_the_spec_example_is_a_valid_drawing():
    program = Program.parse(EXAMPLE, Canvas(LANG.canvas_long, LANG.canvas_long))
    assert program.invalid == 0
    assert program.render().any()
