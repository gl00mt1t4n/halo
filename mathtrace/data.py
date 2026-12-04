"""Film frames: download the open films, sample at a fixed interval, dedup by dHash across splits, write PNGs."""

import re
import shutil
import subprocess
import tempfile
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from mathtrace.config import DATA, FRAMES, LANG, SOURCES, Source
from mathtrace.image import stencil

PRIORITY = ("test", "val", "train")  # a frame seen in several splits stays in the one scored hardest
USER_AGENT = "mathtrace-data/0.1 (https://huggingface.co/gl00mt1t4n)"  # Wikimedia throttles anonymous clients


def slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def download(source: Source) -> Path:
    """Fetch the film once into DATA/films; an interrupted download never takes the final name."""
    path = DATA / "films" / (slug(source.title) + Path(source.url).suffix)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        request = urllib.request.Request(source.url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
        part.rename(path)
    return path


def frames(video: Path) -> list[np.ndarray]:
    """BGR frames every FRAMES.every_s seconds, scaled to long side FRAMES.long_side in ffmpeg, evenly thinned to
    FRAMES.per_film, then cropped to the film-wide box outside letterbox or pillarbox bars."""
    side = FRAMES.long_side
    with tempfile.TemporaryDirectory() as tmp:
        vf = f"fps=1/{FRAMES.every_s},scale={side}:{side}:force_original_aspect_ratio=decrease"
        subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", vf, f"{tmp}/%06d.bmp"], check=True)
        paths = sorted(Path(tmp).iterdir())
        keep = np.linspace(0, len(paths) - 1, min(len(paths), FRAMES.per_film)).round().astype(int)
        film = np.stack([cv2.imread(str(paths[i])) for i in keep])
    lit = film.max(axis=(0, 3)) > FRAMES.bars
    rows, cols = np.flatnonzero(lit.any(1)), np.flatnonzero(lit.any(0))
    return list(film[:, rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1])


def dhash(bgr: np.ndarray) -> int:
    """64-bit difference hash: signs of horizontal steps on a 9x8 grey thumbnail."""
    grey = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(grey[:, 1:] > grey[:, :-1]).tobytes())


def dedup(
    sources: Iterable[Source], load: Callable[[Source], list[np.ndarray]]
) -> Iterator[tuple[Source, list[np.ndarray]]]:
    """Each film's frames minus any within FRAMES.dedup_bits of a kept frame; films load one at a time in PRIORITY."""
    kept = np.empty(0, np.uint64)
    for source in sorted(sources, key=lambda s: PRIORITY.index(s.split)):
        fresh = []
        for bgr in load(source):
            h = np.uint64(dhash(bgr))
            if not (np.bitwise_count(kept ^ h) <= FRAMES.dedup_bits).any():
                kept = np.append(kept, h)
                fresh.append(bgr)
        yield source, fresh


def main() -> None:
    """Write DATA/frames/<split>/<film>-<i>.png; it appears only once complete, and is never rebuilt."""
    out, part = DATA / "frames", DATA / "frames.part"
    if out.exists():
        return
    shutil.rmtree(part, ignore_errors=True)
    for source, kept in dedup(SOURCES, lambda s: frames(download(s))):
        (part / source.split).mkdir(parents=True, exist_ok=True)
        for i, bgr in enumerate(kept):
            cv2.imwrite(str(part / source.split / f"{slug(source.title)}-{i}.png"), bgr)
    part.rename(out)


def stencils(split: str) -> list[np.ndarray]:
    """Tone rasters of a split's frames, in path order, without the near-blank ones."""
    tones = (stencil(cv2.imread(str(p))) for p in sorted((DATA / "frames" / split).iterdir()))
    n = len(LANG.tones)
    return [t for t in tones if np.bincount(t.ravel(), minlength=n).min() >= FRAMES.min_minority * t.size]


if __name__ == "__main__":
    main()
