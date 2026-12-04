import cv2
import numpy as np

from mathtrace import contour
from mathtrace.lang import Program
from mathtrace.reward import reward


def test_dark_interior_edges_draw_without_hatching():
    frame = np.full((384, 384, 3), 255, np.uint8)
    frame[40:344, 40:344] = 0
    frame[100:105, 110:270] = 75
    t = contour.target(frame)
    assert (t.dark & t.detail)[96:109, 110:270].any()

    for program in (contour.draw(t), contour.reference(t)):
        ink = program.render()
        assert ink[96:109, 110:270].any()
        assert not ink[150:300, 100:280].any()


def test_dense_contours_obey_tiny_and_default_caps():
    frame = np.full((384, 384, 3), 255, np.uint8)
    for r in range(14, 375, 18):
        for c in range(14, 375, 18):
            cv2.circle(frame, (c, r), 5, (0, 0, 0), -1)
    t = contour.target(frame)
    assert contour.reference(t).lines > 384
    assert contour.draw(t, 0).text() == ""

    for cap, program in ((3, contour.draw(t, 3)), (384, contour.draw(t))):
        assert program.lines == cap
        assert Program.parse(program.text(), t.canvas) == program
        assert reward(program.text(), t, cap, finished=True) > 0
        assert reward(program.text(), t, cap - 1, finished=True) == 0
