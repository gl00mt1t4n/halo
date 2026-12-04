"""Offline token counts for MathTrace's plain Qwen3-4B-Instruct-2507 SFT rows."""

from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer


@lru_cache(maxsize=1)
def _load(snapshot: Path) -> Tokenizer:
    return Tokenizer.from_file(str(snapshot / "tokenizer.json"))


def counts(messages: list[dict[str, str]], snapshot: Path) -> tuple[int, int]:
    """Return (final answer alone, full chat) counts without adding special tokens."""
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Expected a messages row ending with an assistant answer")
    if any(
        message["role"] not in {"system", "user", "assistant"} or message.get("tool_calls") for message in messages
    ):
        raise ValueError("Expected plain system, user, and assistant messages without tool calls")
    # The no-tools branch of Qwen3-4B-Instruct-2507, with add_generation_prompt=False.
    chat = "".join(f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n" for message in messages)
    tokenizer = _load(snapshot)
    answer = tokenizer.encode(messages[-1]["content"], add_special_tokens=False)
    return len(answer.ids), len(tokenizer.encode(chat, add_special_tokens=False).ids)
