from pathlib import Path

import yaml

from mathtrace.config import LANG

RECIPES = Path(__file__).parents[1] / "recipes"


def recipe(name: str) -> dict:
    return yaml.safe_load((RECIPES / name).read_text())


def test_grpo_trains_the_longest_valid_program_whole():
    # Halo trains a completion cut at max_completion_length without its stop token.
    assert recipe("grpo.yaml")["max_completion_length"] >= LANG.max_new_tokens(LANG.k_max)
