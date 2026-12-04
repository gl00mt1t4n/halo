import subprocess
import sys
from pathlib import Path

import numpy as np
from conftest import CANVAS

from mathtrace.config import EVAL
from mathtrace.evaluate import auc, curve
from mathtrace.lang import Program


def test_curve_scores_each_prefix_on_the_k_grid():
    # Eight disjoint 16 px white squares on black; the budget-k prefix draws m = min(k, 8) of them, so
    # white IoU is m/8 and black IoU is the black pixels over themselves plus the 16 (8 - m) still missing.
    squares = [f"poly {x} 0 {x + 4} 0 {x + 4} 4 {x} 4 white" for x in range(0, 32, 4)]
    program = Program.parse("\n".join(squares), CANVAS)
    black = CANVAS.width * CANVAS.height - 128
    expected = [(min(k, 8) / 8 + black / (black + 16 * (8 - min(k, 8)))) / 2 for k in EVAL.k_grid]
    assert np.allclose(curve(program, program.render()), expected)


def test_auc_is_the_mean_of_image_means_with_a_bootstrap_ci():
    # Image means 0.75 and 0.25: a resample of two images averages to 0.25, 0.5 or 0.75 with probability
    # 1/4, 1/2, 1/4, so the 2.5th and 97.5th percentiles are the extremes.
    assert auc(np.array([[1.0, 0.5], [0.0, 0.5]])) == (0.5, 0.25, 0.75)


def test_identical_images_have_a_zero_width_ci():
    assert auc(np.tile([0.5, 0.75, 1.0], (5, 1))) == (0.75, 0.75, 0.75)


def test_core_modules_import_without_opencv():
    code = "import sys; sys.modules['cv2'] = None; import mathtrace.lang, mathtrace.reward, mathtrace.evaluate, mathtrace.search"
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[2], check=True)
