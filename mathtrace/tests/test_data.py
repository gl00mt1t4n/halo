import dataclasses
import subprocess

import numpy as np
import pytest

from mathtrace import data
from mathtrace.config import FRAMES, Source

COLOURS = {
    "red": (0, 0, 255),
    "white": (255, 255, 255),
    "blue": (255, 0, 0),
    "yellow": (0, 255, 255),
    "black": (0, 0, 0),
}


def still(rng: np.random.Generator) -> np.ndarray:
    # Flat 8x8 blocks: a frame with structure at the dHash scale, unlike pixel noise.
    return rng.integers(0, 256, (8, 9, 3), dtype=np.uint8).repeat(8, 0).repeat(8, 1)


def jitter(rng: np.random.Generator, bgr: np.ndarray) -> np.ndarray:
    return np.clip(bgr + rng.integers(-3, 4, bgr.shape), 0, 255).astype(np.uint8)


def distance(a: np.ndarray, b: np.ndarray) -> int:
    return (data.dhash(a) ^ data.dhash(b)).bit_count()


def test_dhash_ignores_brightness_and_noise_but_separates_stills():
    rng = np.random.default_rng(0)
    stills = [still(rng) // 2 for _ in range(20)]
    assert all(data.dhash(s) == data.dhash(s + 40) for s in stills)
    assert all(distance(s, jitter(rng, s)) <= FRAMES.dedup_bits for s in stills)
    assert all(distance(a, b) > FRAMES.dedup_bits for i, a in enumerate(stills) for b in stills[:i])


def test_dedup_keeps_a_shared_frame_once_in_the_highest_priority_split():
    rng = np.random.default_rng(1)
    shared, a, b, c = (still(rng) for _ in range(4))
    films = {
        Source("t", "PD-US", "train", "", ""): [shared, a],
        Source("v", "PD-US", "val", "", ""): [b, jitter(rng, shared)],
        Source("s", "PD-US", "test", "", ""): [c, jitter(rng, shared)],
    }
    kept = {s.split: frames for s, frames in data.dedup(films, films.__getitem__)}
    assert {k: len(v) for k, v in kept.items()} == {"test": 2, "val": 1, "train": 1}
    assert kept["val"][0] is b and kept["train"][0] is a


def video(tmp_path, colours: list[str], size: str = "640x360", pad: str = "") -> str:
    # One flat colour per sampling interval, so each sample names the interval it came from.
    path = tmp_path / "intervals.mkv"
    inputs = "".join(f"color=c={c}:s={size}:r=10:d={FRAMES.every_s}[v{i}];" for i, c in enumerate(colours))
    graph = inputs + "".join(f"[v{i}]" for i in range(len(colours))) + f"concat=n={len(colours)}" + pad
    subprocess.run(["ffmpeg", "-v", "error", "-filter_complex", graph, "-c:v", "ffv1", path], check=True)
    return path


def colour(bgr: np.ndarray) -> str:
    return min(COLOURS, key=lambda c: np.abs(bgr.mean((0, 1)) - COLOURS[c]).sum())


@pytest.mark.parametrize(("per_film", "expected"), [(8, list(COLOURS)), (2, ["red", "black"])])
def test_frames_samples_one_frame_per_interval_within_the_cap(tmp_path, monkeypatch, per_film, expected):
    monkeypatch.setattr(data, "FRAMES", dataclasses.replace(FRAMES, per_film=per_film))
    got = data.frames(video(tmp_path, list(COLOURS)))
    assert [colour(f) for f in got] == expected
    assert all(f.shape == (288, FRAMES.long_side, 3) for f in got)


def test_frames_crop_letterbox_and_pillarbox_bars(tmp_path):
    # A 384x216 picture boxed in black to 512x288, the long side frames already scale to.
    got = data.frames(video(tmp_path, ["red", "white"], "384x216", ",pad=512:288:64:36"))
    assert [f.shape for f in got] == [(216, 384, 3)] * 2
    assert [colour(f) for f in got] == ["red", "white"]
