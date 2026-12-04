"""Build locally verified Halo SFT rows from one frame or a small film batch."""

import argparse
import json
from collections.abc import Iterator
from itertools import pairwise, zip_longest
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import NamedTuple

import cv2
import yaml

from mathtrace import contour, tokens
from mathtrace.image import crop_bars

SYSTEM = (
    "Redraw the traced paths as black curves. Output equations only, one per line, within the requested budget. "
    "Use y X0 Y0 X1 Y1 ... for y as a function of x (x strictly increasing), "
    "x X0 Y0 X1 Y1 ... for x as a function of y (y strictly increasing), with 2 to 4 integer pairs, "
    "or ellipse X Y RX RY. Coordinates have origin at the bottom left. Do not hatch."
)
BATCH_COUNTS = {"train": 64, "val": 16}
VAL_NOMINEE = "sprite-fright-117.png"

type Row = dict[str, list[dict[str, str]]]


class _FrameCounts(NamedTuple):
    equations: int | None = None
    answer_tokens: int | None = None
    row_tokens: int | None = None
    rejection: str | None = None


def _build_row(
    path: Path, snapshot: Path, budget: int, limit: int, *, allow_empty: bool = False
) -> tuple[Row | None, _FrameCounts]:
    frame = cv2.imread(str(path))
    if frame is None:
        return None, _FrameCounts(rejection=f"cannot read {path}")
    try:
        cropped = crop_bars(frame)
    except IndexError:
        return None, _FrameCounts(rejection="frame has no pixels outside black bars")
    target = contour.target(cropped)
    program = contour.draw(target, budget)
    width, height = target.canvas.width, target.canvas.height
    paths = [
        " ".join(map(str, cv2.approxPolyDP(target.paths[a:b].astype("int32"), 0.75, False).ravel()))
        for a, b in pairwise(target.bounds)
    ]
    header = f"Canvas {width} {height}; at most {budget} equations. One path per line:\n"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": header + "\n".join(paths)},
        {"role": "assistant", "content": program.text()},
    ]
    answer, row = tokens.counts(messages, snapshot)
    if row > limit:
        reason = f"row uses {row} tokens, above recipe max_length {limit}; no row written"
    elif not allow_empty and not program.lines:
        reason = "frame yielded no equations"
    else:
        reason = None
    return (None if reason else {"messages": messages}), _FrameCounts(program.lines, answer, row, reason)


def _candidates(folder: Path, nominated: str | None) -> Iterator[Path]:
    """Shuffle within each film with a fixed seed, then alternate films."""
    films: dict[str, list[Path]] = {}
    for path in sorted(folder.glob("*.png")):
        if path.name == nominated:
            yield path
        else:
            films.setdefault(path.stem.rpartition("-")[0], []).append(path)
    rng = Random(42)
    for paths in films.values():
        rng.shuffle(paths)
    for group in zip_longest(*films.values()):
        yield from (path for path in group if path is not None)


def _batch(root: Path, snapshot: Path, out: Path, budget: int, limit: int) -> dict[str, dict[str, int]]:
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    splits = {}
    with TemporaryDirectory(dir=out) as staging:
        stage = Path(staging)
        for split, requested in BATCH_COUNTS.items():
            accepted = rejected = 0
            nominated = VAL_NOMINEE if split == "val" else None
            with (stage / f"{split}.jsonl").open("w") as stream:
                for path in _candidates(root / split, nominated):
                    row, counts = _build_row(path, snapshot, budget, limit)
                    frames.append({"split": split, "source": path.relative_to(root).as_posix(), **counts._asdict()})
                    if row is None:
                        rejected += 1
                        continue
                    stream.write(json.dumps(row) + "\n")
                    accepted += 1
                    if accepted == requested:
                        break
            splits[split] = {"requested": requested, "accepted": accepted, "rejected": rejected}
        audit = {
            "budget": budget,
            "max_length": limit,
            "model_revision": snapshot.name,
            "splits": splits,
            "frames": frames,
        }
        (stage / "audit.json").write_text(json.dumps(audit, separators=(",", ":")) + "\n")
        for path in stage.iterdir():
            path.replace(out / path.name)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path, help="Frame file, or the root containing train/ and val/ with --batch")
    parser.add_argument("snapshot", type=Path, help="Local pinned Qwen tokenizer snapshot directory")
    parser.add_argument("out", type=Path, help="JSONL file, or an output directory with --batch")
    parser.add_argument("--budget", type=int, default=contour.DEFAULT_BUDGET)
    parser.add_argument("--batch", action="store_true", help="Write 64 train rows, 16 validation rows and an audit")
    args = parser.parse_args()

    recipe = yaml.safe_load(Path(__file__).with_name("recipes").joinpath("sft.yaml").read_text())
    limit = recipe["max_length"]
    if args.snapshot.name != recipe["model_revision"]:
        parser.error("snapshot revision does not match the SFT recipe")
    if args.batch:
        if args.budget <= 0:
            parser.error("batch budget must be positive")
        for split in BATCH_COUNTS:
            if not (args.frame / split).is_dir():
                parser.error(f"missing {split} frame directory: {args.frame / split}")
        summary = _batch(args.frame, args.snapshot, args.out, args.budget, limit)
        if any(counts["accepted"] != counts["requested"] for counts in summary.values()):
            parser.error(f"not enough eligible rows; see {args.out / 'audit.json'}")
        print(f"{summary['train']['accepted']} train and {summary['val']['accepted']} val rows")  # noqa: T201
        return

    row, counts = _build_row(args.frame, args.snapshot, args.budget, limit, allow_empty=True)
    if counts.rejection is not None:
        parser.error(counts.rejection)
    args.out.write_text(json.dumps(row) + "\n")
    print(  # noqa: T201
        f"{counts.equations}/{args.budget} equations; {counts.answer_tokens} answer tokens; "
        f"{counts.row_tokens}/{limit} row tokens"
    )


if __name__ == "__main__":
    main()
