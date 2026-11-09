#!/usr/bin/env python3
"""Evaluate one cached prediction against an ARCTIC sequence."""

from __future__ import annotations

import argparse
from pathlib import Path

from fyp_humanoid.arctic.dataset import ArcticDataset
from fyp_humanoid.evaluation import evaluate, format_report
from fyp_humanoid.pipeline import HandSequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path, help="HandSequence cache directory")
    parser.add_argument("arctic_root", type=Path)
    parser.add_argument("sequence", help="ARCTIC sequence, for example s02/laptop_use_01")
    parser.add_argument("--split", default="p2_train")
    parser.add_argument("--view", type=int, default=0)
    parser.add_argument("--min-confidence", type=float, default=0.0)
    parser.add_argument("--scale", type=float, default=1.0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    prediction = HandSequence.load(args.prediction)
    frames = prediction.meta.get("frames")
    if frames is None:
        raise ValueError("prediction cache has no frame mapping; run it from an ARCTIC image sequence")
    dataset = ArcticDataset(args.arctic_root, args.split, view=args.view)
    arctic_sequence = dataset.sequence(args.sequence)
    available = set(arctic_sequence.available_frames())
    keep = [i for i, frame in enumerate(frames) if frame in available]
    if not keep:
        raise ValueError(f"none of the {len(frames)} predicted frames are available in the ARCTIC split")
    prediction.frames = [prediction.frames[i] for i in keep]
    frames = [frames[i] for i in keep]
    ground_truth = arctic_sequence.gt_sequence(frames=frames, scale=args.scale)
    print(format_report(evaluate(prediction, ground_truth, args.min_confidence)))


if __name__ == "__main__":
    main()
