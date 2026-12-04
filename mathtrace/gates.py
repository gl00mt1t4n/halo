"""Pre-registered gates (PLAN section 5) run locally: python -m mathtrace.gates, from the repo root."""

from multiprocessing import Pool

import numpy as np

from mathtrace.config import EVAL, GATES, LANG
from mathtrace.data import stencils
from mathtrace.evaluate import auc, curve
from mathtrace.image import Outlines
from mathtrace.search import greedy


def _curve(tones: np.ndarray, kinds: tuple[str, ...], seed: int) -> np.ndarray:
    return curve(greedy(tones, Outlines.of(tones).canvas, EVAL.k_grid[-1], kinds, seed), tones)


def g0() -> bool:
    """Keep `super` if it lifts GreedySearch AUC on val_real by at least GATES.super_auc_gain."""
    frames = stencils("val")
    val = [frames[i] for i in np.random.default_rng(0).choice(len(frames), EVAL.val_real, replace=False)]
    kinds = LANG.shapes, tuple(s for s in LANG.shapes if s != "super")
    with Pool() as pool:
        both, without = (np.array(pool.starmap(_curve, [(t, k, i) for i, t in enumerate(val)])) for k in kinds)
    for name, scores in (("with super", both), ("without", without), ("gain", both - without)):
        mean, lo, hi = auc(scores)
        print(f"{name}: AUC {mean:.4f}, 95% CI [{lo:.4f}, {hi:.4f}]")
    print("gain per k:", dict(zip(EVAL.k_grid, (both - without).mean(0).round(4).tolist(), strict=True)))
    return float((both - without).mean()) >= GATES.super_auc_gain


if __name__ == "__main__":
    print("G0 keep super:", g0())
