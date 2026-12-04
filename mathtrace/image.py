"""Film frame -> drawing target."""

import re

_TOKEN = re.compile(r"\d| ?[^\W\d_]+|\s")  # Qwen's pretokenizer splits digits and lets a word absorb one leading space


def tokens(text: str) -> int:
    """Qwen3 token count upper bound: one per digit, word and other whitespace char, as Lang.max_line_tokens assumes."""
    return len(_TOKEN.findall(text))
