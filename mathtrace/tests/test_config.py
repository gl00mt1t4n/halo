from pathlib import Path

import pytest
import yaml

from mathtrace.config import LANG, QWEN_SNAPSHOT
from mathtrace.prompts import SPLITS, messages, subjects
from mathtrace.tokens import counts

RECIPES = Path(__file__).parents[1] / "recipes"


def recipe(name: str) -> dict:
    return yaml.safe_load((RECIPES / name).read_text())


def longest_prompt() -> int:
    """Tokens of the longest chat up to the model's turn, measured with the pinned Qwen tokenizer."""
    if not QWEN_SNAPSHOT.exists():
        pytest.skip("Qwen tokenizer snapshot is not cached")
    rows = (messages(s) + [{"role": "assistant", "content": ""}] for split in SPLITS for _, s in subjects(split))
    return max(counts(row, QWEN_SNAPSHOT)[1] for row in rows)


def test_grpo_trains_the_longest_valid_program_whole():
    # Halo trains a completion cut at max_completion_length without its stop token.
    grpo = recipe("grpo.yaml")
    assert grpo["max_completion_length"] >= LANG.max_new_tokens(LANG.k_max)
    assert grpo["max_prompt_length"] >= longest_prompt()


def test_sft_keeps_the_longest_row():
    # Halo drops, not truncates, SFT rows longer than max_length.
    assert recipe("sft.yaml")["max_length"] >= longest_prompt() + LANG.max_new_tokens(LANG.k_max)
