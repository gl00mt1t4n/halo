from itertools import pairwise
from pathlib import Path

import yaml

from mathtrace.config import EVAL, LANG, LICENSES, SOURCES, SYNTH, TRACE

RECIPES = Path(__file__).parents[1] / "recipes"


def recipe(name: str) -> dict:
    return yaml.safe_load((RECIPES / name).read_text())


def test_grpo_trains_the_longest_valid_program_whole():
    # Halo trains a completion cut at max_completion_length without its stop token.
    grpo = recipe("grpo.yaml")
    assert grpo["max_completion_length"] >= LANG.max_new_tokens(LANG.k_max)
    assert grpo["max_prompt_length"] >= TRACE.prompt_tokens


def test_sft_keeps_the_longest_row():
    # Halo drops, not truncates, SFT rows longer than max_length.
    assert recipe("sft.yaml")["max_length"] >= TRACE.prompt_tokens + LANG.max_new_tokens(LANG.k_max)


def test_angle_steps_cover_a_half_turn_once():
    span = LANG.angle_step_deg * LANG.angle_steps
    assert span - LANG.angle_step_deg < 180 <= span


def test_superellipse_never_duplicates_ellipse():
    assert 2.0 not in LANG.super_n
    assert list(LANG.super_n) == sorted(set(LANG.super_n))


def test_superellipse_exponents_are_half_integers():
    # lang._power raises to these with squarings and one square root.
    assert all(n > 0 and (2 * n).is_integer() for n in LANG.super_n)
    assert list(LANG.super_n) == sorted(set(LANG.super_n))


def test_k_grid_is_log_spaced_within_budget():
    assert len({b / a for a, b in pairwise(EVAL.k_grid)}) == 1
    assert set(EVAL.judged_k) <= set(EVAL.k_grid)
    assert EVAL.k_grid[-1] <= LANG.k_max


def test_shape_mix_covers_every_shape():
    assert len(SYNTH.shape_mix) == len(LANG.shapes)
    assert abs(sum(SYNTH.shape_mix) - 1) < 1e-9


def test_films_are_licensed_and_never_shared_across_splits():
    assert {s.license for s in SOURCES} <= LICENSES
    assert len({s.title for s in SOURCES}) == len(SOURCES)
    assert {s.split for s in SOURCES} == {"train", "val", "test"}


def test_films_cite_their_license_page_and_a_direct_download():
    assert all(s.page.startswith("https://") and s.url.startswith("https://") for s in SOURCES)
