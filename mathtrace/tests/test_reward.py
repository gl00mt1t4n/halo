import cv2
import numpy as np
import pytest

from mathtrace.config import SCORE
from mathtrace.reward import near, pool


@pytest.mark.parametrize("density", [0.001, 0.02, 0.3])
def test_near_is_the_exact_distance_up_to_far(density):
    ink = np.random.default_rng(0).random((61, 97)) < density
    exact = cv2.distanceTransform((~ink).view(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    assert np.allclose(near(ink, np.arange(ink.size)), np.minimum(exact.ravel(), SCORE.far), atol=1e-5)


def test_pool_is_the_block_mean():
    mask = np.random.default_rng(1).random((3 * SCORE.cell, 5 * SCORE.cell)) < 0.4
    area = cv2.resize(mask.astype(np.float32), (5, 3), interpolation=cv2.INTER_AREA)
    assert np.allclose(pool(mask), area.ravel())
    assert (pool(np.ones((SCORE.cell + 3, 2 * SCORE.cell + 1), bool)) == 1).all()  # edge cells average what they hold
