#!/usr/bin/env python3
"""Print the available ARCTIC sequences and basic metadata."""

from __future__ import annotations

import argparse
from pathlib import Path

from fyp_humanoid.arctic import ArcticDataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="ARCTIC data directory")
    parser.add_argument("--split", default="p2_train")
    parser.add_argument("--view", type=int, default=0)
    parser.add_argument("--sequence", help="Optional <subject>/<sequence> to inspect")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = ArcticDataset(args.root, args.split, view=args.view)
    print(f"{len(dataset.sequences)} sequences in {args.split}")
    for name in dataset.sequences if args.sequence is None else [args.sequence]:
        sequence = dataset.sequence(name)
        print(
            f"{name}: {sequence.frame_count} frames, "
            f"{len(sequence.available_frames())} images"
        )


if __name__ == "__main__":
    main()
