"""Vision-judge reward: render a drawing, ask a Nebius vision model how recognizable its subject is.

python -m mathtrace.judge DRAWINGS.json [MODEL]  scores a JSON list of {"subject", "text", "source"} rows and writes a
contact sheet. Needs NEBIUS_API_KEY in the environment (set -a; . ./.env; set +a).
"""

import base64
import hashlib
import io
import json
import os
import re
import sys
import threading
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mathtrace.config import DATA, JUDGE, LANG
from mathtrace.lang import Canvas, Program

CANVAS = Canvas(LANG.canvas_long, LANG.canvas_long)
CACHE = DATA / "judge.jsonl"
RUBRIC = """This line drawing was made to show: {subject}.
Rate from 0 to 10 how clearly a person would recognize that subject from the drawing alone.
0: empty, scribbles, or unrelated shapes. 3: a vague hint of the subject. 6: recognizable but crude.
8: clearly recognizable with the subject's characteristic parts. 10: clear, well proportioned and detailed.
If the drawing contains any letters, words or digits, the score is 0.
Reply with JSON only: {{"score": <integer 0-10>}}"""
SCORE = re.compile(r'\{\s*"score"\s*:\s*(\d+)\s*\}')
_lock = threading.Lock()
_cache: dict[str, dict] | None = None


def image(text: str) -> Image.Image:
    """White paper, black ink grown by JUDGE.grow px."""
    ink = Program.parse(text, CANVAS).render()
    for _ in range(JUDGE.grow):
        grown = ink.copy()
        grown[1:] |= ink[:-1]
        grown[:-1] |= ink[1:]
        grown[:, 1:] |= ink[:, :-1]
        grown[:, :-1] |= ink[:, 1:]
        ink = grown
    return Image.fromarray(np.where(ink, 0, 255).astype(np.uint8))


def png(text: str) -> bytes:
    buf = io.BytesIO()
    image(text).save(buf, "PNG")
    return buf.getvalue()


def chat(model: str, messages: list[dict], max_tokens: int, temperature: float = 0.0, **extra: object) -> dict:
    """One Nebius chat completion: the parsed response, usage included. `extra` joins the request body."""
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature, **extra}
    request = urllib.request.Request(
        JUDGE.url,
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['NEBIUS_API_KEY']}"},
    )
    with urllib.request.urlopen(request, timeout=JUDGE.timeout_s) as response:
        return json.load(response)


def parse(content: str) -> int:
    """The judge's score; raises on anything but one JSON score from 0 to 10."""
    found = SCORE.findall(content)
    if not found or not 0 <= int(found[-1]) <= 10:
        raise ValueError(f"judge reply has no score: {content[-200:]!r}")
    return int(found[-1])


def _cached() -> dict[str, dict]:
    global _cache  # noqa: PLW0603
    if _cache is None:
        _cache = {}
        if CACHE.exists():
            for line in CACHE.read_text().splitlines():
                row = json.loads(line)
                _cache[row["key"]] = row
    return _cache


def judged(subject: str, text: str, model: str = JUDGE.model) -> dict:
    """The cached judge row (score 0 to 10, token usage) for this model, subject and drawing.

    A failed call raises: it never becomes a 0. A cache hit reports the usage of the call that made it.
    """
    key = hashlib.sha256(f"{model}\n{subject}\n{text}".encode()).hexdigest()
    if (hit := _cached().get(key)) is not None:
        return hit
    url = "data:image/png;base64," + base64.b64encode(png(text)).decode()
    content = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": RUBRIC.format(subject=subject)},
    ]
    out = chat(model, [{"role": "user", "content": content}], JUDGE.max_tokens)
    row = {
        "key": key,
        "model": model,
        "score": parse(out["choices"][0]["message"]["content"] or ""),
        "usage": out["usage"],
    }
    with _lock:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a") as f:
            f.write(json.dumps(row) + "\n")
        _cached()[key] = row
    return row


def score(subject: str, text: str, model: str = JUDGE.model) -> int:
    return judged(subject, text, model)["score"]


def scores(items: Iterable[tuple[str, str]], model: str = JUDGE.model) -> list[int]:
    """score() over (subject, text) pairs, JUDGE.concurrency at a time."""
    with ThreadPoolExecutor(JUDGE.concurrency) as pool:
        return list(pool.map(lambda item: score(*item, model=model), items))


def valid(text: str, finished: bool) -> bool:
    """Complete, within budget and every line well formed."""
    program = Program.parse(text, CANVAS)
    return finished and program.invalid == 0 and 0 < program.lines <= LANG.k_max


def reward(subject: str, text: str, finished: bool) -> float:
    """GRPO reward in [0, 1]: 0 for cut-off, over-budget or malformed output, else the judge's score / 10."""
    return score(subject, text) / 10 if valid(text, finished) else 0.0


def sheet(rows: list[tuple[str, str, int]], path: str) -> None:
    """Contact sheet of (subject, text, score), four across."""
    tile = LANG.canvas_long
    out = Image.new("L", (4 * (tile + 8), -(-len(rows) // 4) * (tile + 30)), 160)
    for i, (subject, text, s) in enumerate(rows):
        x, y = (i % 4) * (tile + 8), (i // 4) * (tile + 30)
        out.paste(image(text), (x, y + 22))
        ImageDraw.Draw(out).text((x + 2, y + 4), f"{s:2d}  {subject}", fill=0)
    out.save(path)


if __name__ == "__main__":
    drawings = json.loads(Path(sys.argv[1]).read_text())
    model = sys.argv[2] if len(sys.argv) > 2 else JUDGE.model
    got = scores(((d["subject"], d["text"]) for d in drawings), model)
    out = f"/tmp/judge_{model.replace('/', '_')}.png"
    sheet([(f"{d['source']}: {d['subject']}", d["text"], s) for d, s in zip(drawings, got, strict=True)], out)
    for d, s in zip(drawings, got, strict=True):
        print(f"{s:2d}  {d['source']:8} {d['subject']}")  # noqa: T201
    print(out)  # noqa: T201
