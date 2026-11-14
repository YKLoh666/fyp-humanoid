#!/usr/bin/env python3
"""Export a HandSequence cache as a model-independent pose demonstration."""

from __future__ import annotations

import argparse
from pathlib import Path

from fyp_humanoid.pipeline import HandSequence, PalmFrameNormalizer, WiLoRNormalizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path, help="HandSequence cache directory")
    parser.add_argument("output", type=Path, help="pose demonstration output directory")
    parser.add_argument("--normalizer", choices=("wilor", "palm"), default="wilor")
    parser.add_argument("--hands", nargs="+", choices=("left", "right"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    sequence = HandSequence.load(args.sequence)
    if args.normalizer == "wilor":
        normalizer = WiLoRNormalizer().fit(sequence)
    else:
        normalizer = PalmFrameNormalizer()
    sequence.save_pose(args.output, normalizer, sides=args.hands)
    print(f"saved pose demonstration: {len(sequence)} frames to {args.output}")


if __name__ == "__main__":
    main()
