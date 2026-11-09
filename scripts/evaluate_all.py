#!/usr/bin/env python3
"""Evaluate cached predictions for a list of ARCTIC sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fyp_humanoid.arctic import ArcticDataset
from fyp_humanoid.evaluation import evaluate, summarize
from fyp_humanoid.pipeline import HandSequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="directory containing one cache per sequence")
    parser.add_argument("arctic_root", type=Path)
    parser.add_argument("sequences", type=Path, help="text file with one <subject>/<sequence> per line")
    parser.add_argument("--split", default="p2_train")
    parser.add_argument("--view", type=int, default=0)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--output", type=Path, help="optional JSON output path")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = ArcticDataset(args.arctic_root, args.split, view=args.view)
    results = []
    for name in (line.strip() for line in args.sequences.read_text().splitlines()):
        if not name or name.startswith("#"):
            continue
        cache = args.predictions / name.replace("/", "_")
        prediction = HandSequence.load(cache)
        frames = prediction.meta.get("frames")
        if frames is None:
            raise ValueError(f"{cache} has no frame mapping")
        truth = dataset.sequence(name).gt_sequence(frames=frames, scale=args.scale)
        results.append(evaluate(prediction, truth, args.min_confidence))
    summary = summarize(results)
    payload = {key: list(value) for key, value in summary.items()}
    text = json.dumps(payload, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
