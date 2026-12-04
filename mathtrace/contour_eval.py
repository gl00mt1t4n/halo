"""Score saved MathTrace completions against a contour target, without running a model."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mathtrace.lang import Program
from mathtrace.reward import Target, credit, f1, near


@dataclass(frozen=True, slots=True)
class ContourScore:
    valid: bool  # at least one equation and no malformed lines; independent of the budget
    over_budget: bool
    precision: float = 0.0
    outline_recall: float = 0.0
    detail_recall: float = 0.0
    fidelity: float = 0.0


def score(text: str, target: Target, budget: int) -> ContourScore:
    """Score the union of drawn pixels against outline and detail, including contours in dark areas."""
    if budget < 0:
        raise ValueError("equation budget must be nonnegative")
    try:
        program = Program.parse(text, target.canvas)
    except ValueError:
        # An overlong integer can exceed Python's conversion limit before the parser can reject it.
        return ContourScore(False, sum(bool(line.strip()) for line in text.splitlines()) > budget)
    valid = program.lines > 0 and not program.invalid
    over_budget = program.lines > budget
    if not valid or over_budget:
        return ContourScore(valid, over_budget)

    drawn = program.render()
    ink = np.flatnonzero(drawn)
    if not ink.size:
        return ContourScore(valid, over_budget)

    precision = float(target.near_line.ravel()[ink].mean())
    outline, detail = map(float, np.minimum(1, target.recall @ credit(near(drawn, target.lines))))
    # Average only over contour classes present in the target.
    parts = [
        f1(precision, recall)
        for recall, weights in zip((outline, detail), target.recall, strict=True)
        if weights.any()
    ]
    fidelity = sum(parts) / len(parts) if parts else 0.0
    return ContourScore(valid, over_budget, precision, outline, detail, fidelity)


def score_file(path: str | Path, target: Target, budget: int) -> ContourScore:
    """Read a UTF-8 equations-only completion and score it against a precomputed contour target."""
    return score(Path(path).read_text(encoding="utf-8"), target, budget)
