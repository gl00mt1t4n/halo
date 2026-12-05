"""Prompts: subjects from QuickDraw's categories, split by whole category, and the chat rows the model sees.

python -m mathtrace.prompts prints the split sizes, the system spec and sample prompts.
"""

import random
from functools import cache
from pathlib import Path

from mathtrace.config import LANG, PROMPTS

SPLITS = ("train", "val", "test")
EXAMPLE = """ellipse 192 192 150 150
ellipse 140 240 15 20
ellipse 244 240 15 20
y 110 140 192 90 274 140"""
SYSTEM = f"""You draw pictures with Desmos equations. The canvas spans x 0..{LANG.canvas_long} and y \
0..{LANG.canvas_long}, y up; black ink on white.
Answer with drawing lines only, one per line, at most {LANG.k_max} lines, nothing else:
y X0 Y0 X1 Y1 [X2 Y2 [X3 Y3]]   the curve y = polynomial through these 2 to 4 points, for X0 <= x <= Xn; X strictly \
increasing
x X0 Y0 X1 Y1 [X2 Y2 [X3 Y3]]   the curve x = polynomial through these 2 to 4 points, for Y0 <= y <= Yn; Y strictly \
increasing (vertical strokes)
ellipse X Y RX RY               ellipse centred at (X, Y) with radii RX, RY >= 1
Integers only; every point and centre inside the canvas.
Example, a smiley face:
{EXAMPLE}"""


@cache
def categories() -> dict[str, tuple[str, ...]]:
    """Each split's categories; one seeded shuffle of the file decides them all."""
    names = (Path(__file__).parent / "categories.txt").read_text().split("\n")[:-1]
    random.Random(PROMPTS.seed).shuffle(names)
    test, val = PROMPTS.test, PROMPTS.val
    return {"test": tuple(names[:test]), "val": tuple(names[test : test + val]), "train": tuple(names[test + val :])}


def subjects(split: str) -> list[tuple[str, str]]:
    """(category, subject) pairs; train adds the style variants, val and test ask for the category plainly."""
    styles = PROMPTS.styles if split == "train" else PROMPTS.styles[:1]
    return [(c, s.format(c)) for c in categories()[split] for s in styles]


def messages(subject: str) -> list[dict[str, str]]:
    """The chat the model answers."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Draw: {subject}"}]


if __name__ == "__main__":
    for split in SPLITS:
        print(f"{split}: {len(categories()[split])} categories, {len(subjects(split))} prompts")  # noqa: T201
    print(SYSTEM)  # noqa: T201
    for _, subject in random.Random(1).sample(subjects("train"), 5):
        print(messages(subject)[1]["content"])  # noqa: T201
