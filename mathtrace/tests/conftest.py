import cv2
import numpy as np
import pytest

from mathtrace.config import SCORE
from mathtrace.image import targets
from mathtrace.reward import Target

W, H = 384, 216  # the face's canvas; its frame is drawn at twice the size
HEAD = (192, 100, 70, 85)  # ellipse X Y RX RY, canvas coordinates
EYES = ((165, 120, 12, 7), (219, 120, 12, 7))
STROKES = ((150, 138, 180, 142), (204, 142, 234, 138), (170, 62, 214, 62), *((140, y, 160, y) for y in (80, 85, 90)))
INK = [f"ellipse {x} {y} {rx} {ry}" for x, y, rx, ry in (HEAD, *EYES)] + [
    f"y {a} {b} {c} {d}" for a, b, c, d in STROKES
]


def hatching() -> list[str]:
    """Rows every SCORE.spacing px across the dark background, stopping at the head."""
    x, y, rx, ry = HEAD
    lines = []
    for row in range(SCORE.spacing // 2, H, SCORE.spacing):
        half = rx * np.sqrt(max(0, 1 - ((row - y) / ry) ** 2))
        spans = ((0, int(x - half) - 1), (int(x + half) + 2, W)) if half else ((0, W),)
        lines += [f"y {a} {row} {b} {row}" for a, b in spans]
    return lines


# Everything the frame shows, as the language draws it. The head is traced on its light side, 2 px inside the ink
# ring, where outline targets lie.
COMPLETE = [f"ellipse {HEAD[0]} {HEAD[1]} {HEAD[2] - 2} {HEAD[3] - 2}", *INK[1:], *hatching()]


def at(x: int, y: int) -> tuple[int, int]:
    """Frame pixel of a canvas point."""
    return 2 * x, 2 * (H - y)


def face_frame() -> np.ndarray:
    """A dark frame with a light head outlined in ink: two eye loops, brows, a mouth line and a few hatch strokes."""
    img = np.full((2 * H, 2 * W), 40, np.uint8)
    x, y, rx, ry = HEAD
    cv2.ellipse(img, at(x, y), (2 * rx, 2 * ry), 0, 0, 360, 225, -1)
    for (x, y, rx, ry), thick in ((HEAD, 3), *((eye, 2) for eye in EYES)):
        cv2.ellipse(img, at(x, y), (2 * rx, 2 * ry), 0, 0, 360, 0, thick)
    for x0, y0, x1, y1 in STROKES:
        cv2.line(img, at(x0, y0), at(x1, y1), 0, 2)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


@pytest.fixture(scope="session")
def face() -> Target:
    return targets(face_frame())
