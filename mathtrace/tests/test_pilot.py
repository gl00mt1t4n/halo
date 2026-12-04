import json
import sys
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml


def test_batch_backfills_overlong_frame_and_keeps_nominee(tmp_path, monkeypatch):
    pytest.importorskip("tokenizers")
    pilot = import_module("mathtrace.pilot")
    recipe = yaml.safe_load(Path(pilot.__file__).with_name("recipes").joinpath("sft.yaml").read_text())
    limit = recipe["max_length"]
    frame = np.full((96, 96, 3), 255, np.uint8)
    frame[18:48, 32:64] = 0
    square = tmp_path / "square.png"
    assert cv2.imwrite(str(square), frame)
    root, out = tmp_path / "frames", tmp_path / "batch"
    for split, film, count in (("train", "alpha", 40), ("train", "beta", 40), ("val", "sprite-fright", 20)):
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            (folder / f"{film}-{i}.png").hardlink_to(square)
    (root / "val/sprite-fright-117.png").hardlink_to(square)
    assert cv2.imwrite(str(root / "train/overlong-0.png"), frame[6:54])

    def count_tokens(messages, _snapshot):
        return 20, limit + int(messages[1]["content"].startswith("Canvas 384 192;"))

    monkeypatch.setattr(pilot.tokens, "counts", count_tokens)
    monkeypatch.setattr(sys, "argv", ["pilot", str(root), recipe["model_revision"], str(out), "--batch"])
    pilot.main()

    audit = json.loads((out / "audit.json").read_text())
    assert audit["splits"] == {
        "train": {"requested": 64, "accepted": 64, "rejected": 1},
        "val": {"requested": 16, "accepted": 16, "rejected": 0},
    }
    train = [entry for entry in audit["frames"] if entry["split"] == "train"]
    rejected = [entry for entry in train if entry["rejection"]]
    assert [(entry["source"], entry["row_tokens"]) for entry in rejected] == [("train/overlong-0.png", limit + 1)]
    assert sum(entry["source"].startswith("train/alpha-") for entry in train) == 32
    assert next(entry for entry in audit["frames"] if entry["split"] == "val")["source"] == "val/sprite-fright-117.png"
    for split, count in (("train", 64), ("val", 16)):
        rows = [json.loads(line) for line in (out / f"{split}.jsonl").read_text().splitlines()]
        assert len(rows) == count
        assert all(set(row) == {"messages"} and row["messages"][-1]["content"] for row in rows)
