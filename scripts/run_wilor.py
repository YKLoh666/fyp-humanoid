#!/usr/bin/env python3
"""Run WiLoR on a video or an ARCTIC image directory and cache the result."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fyp_humanoid.arctic.dataset import ImageSequence, gt_frame, ioi_offset, parse_imgname
from fyp_humanoid.pipeline import HandEstimator, Video, WiLoRBackend, WiLoRNormalizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="video file or directory of images")
    parser.add_argument("output", type=Path, help="cache directory")
    parser.add_argument("--confidence", type=float, default=0.1)
    parser.add_argument("--device")
    parser.add_argument("--mirrored", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.input.is_dir():
        paths = sorted(args.input.glob("*"))
        frame_ids = None
        parts = args.input.parts
        if "cropped_images" in parts:
            root = Path(*parts[: parts.index("cropped_images")])
            subject = parts[-3]
            with (root / "meta" / "misc.json").open() as handle:
                misc = json.load(handle)
            offset = ioi_offset(misc, subject)
            frame_ids = [gt_frame(parse_imgname(path).frame, offset) for path in paths]
        source = ImageSequence(paths, mirrored=args.mirrored, frame_ids=frame_ids)
    else:
        source = Video(args.input, mirrored=args.mirrored)
    sequence = HandEstimator(
        WiLoRBackend(hand_conf=args.confidence, device=args.device)
    ).run(source, mirrored=args.mirrored)
    normalizer = WiLoRNormalizer().fit(sequence)
    sequence.save(args.output, normalizer=normalizer)
    print(f"saved {len(sequence)} frames to {args.output}")
    print(json.dumps(sequence.timing_summary(), indent=2))


if __name__ == "__main__":
    main()
