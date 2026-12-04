"""Build one locally verified Halo SFT row from a frame."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path)
    parser.add_argument("snapshot", type=Path, help="Local pinned Qwen tokenizer snapshot directory")
    parser.add_argument("out", type=Path)
    parser.add_argument("--budget", type=int, default=contour.DEFAULT_BUDGET)
    args = parser.parse_args()

    frame = cv2.imread(str(args.frame))
    if frame is None:
        parser.error(f"cannot read {args.frame}")
    target = contour.target(crop_bars(frame))
    program = contour.draw(target, args.budget)
    width, height = target.canvas.width, target.canvas.height
    paths = [
        " ".join(map(str, cv2.approxPolyDP(target.paths[a:b].astype("int32"), 0.75, False).ravel()))
        for a, b in pairwise(target.bounds)
    ]
    header = f"Canvas {width} {height}; at most {args.budget} equations. One path per line:\n"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": header},
        {"role": "assistant", "content": program.text()},
    ]
    recipe = yaml.safe_load(Path(__file__).with_name("recipes").joinpath("sft.yaml").read_text())
    limit = recipe["max_length"]
    if args.snapshot.name != recipe["model_revision"]:
        parser.error("snapshot revision does not match the SFT recipe")
    messages[1]["content"] += "\n".join(paths)
    answer, row = tokens.counts(messages, args.snapshot)
    if row > limit:
        parser.error(f"row uses {row} tokens, above recipe max_length {limit}; no row written")
    args.out.write_text(json.dumps({"messages": messages}) + "\n")
    print(f"{program.lines}/{args.budget} equations; {answer} answer tokens; {row}/{limit} row tokens")  # noqa: T201


if __name__ == "__main__":
    main()
