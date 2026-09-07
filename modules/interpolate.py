"""
interpolate.py -- Unit 3: gap interpolation
=============================================
Loads a track JSON (typically predict.py's raw output), fills SHORT gaps
(runs of consecutive missing frames bounded by valid detections on both
sides) using linear interpolation, and leaves longer gaps as still-missing
rather than inventing an unreliable trajectory across them.

Also records which frames were filled in (the "interpolated" flag array),
so draw.py can visually distinguish real detections from filled-in ones,
and so you can report an honest "how much of this did we actually
observe vs. estimate" number in your report.

USAGE
-----
    python interpolate.py --input raw.json --output interpolated.json --max-gap 8

--max-gap is in FRAMES, not seconds -- e.g. at 25 fps, --max-gap 8 means
gaps of up to ~0.32s get filled; anything longer stays as a gap.
Leading/trailing gaps (before the first or after the last detection) are
never filled, since there's only one side to interpolate from.
"""

import argparse

import numpy as np

from common import load_track_json, save_track_json, track_to_array, array_to_track


def interpolate_track(values, valid_mask, max_gap):
    """values: (T, 21, 2) with NaN where missing. valid_mask: (T,) bool.
    Returns (new_values, new_valid_mask, was_interpolated)."""
    T = len(valid_mask)
    new_values = values.copy()
    new_valid = valid_mask.copy()
    was_interpolated = np.zeros(T, dtype=bool)

    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) < 2:
        return new_values, new_valid, was_interpolated  # nothing to interpolate between

    for k in range(len(valid_idx) - 1):
        start, end = valid_idx[k], valid_idx[k + 1]
        gap_len = end - start - 1
        if gap_len == 0:
            continue
        if gap_len > max_gap:
            continue  # leave as missing -- too long to trust a straight-line fill
        for t in range(start + 1, end):
            alpha = (t - start) / (end - start)
            new_values[t] = (1 - alpha) * values[start] + alpha * values[end]
            new_valid[t] = True
            was_interpolated[t] = True

    return new_values, new_valid, was_interpolated


def interpolate_file(input_path, output_path, max_gap):
    data = load_track_json(input_path)
    tracks = data["tracks"]

    new_tracks = {}
    interpolated_flags = {}

    for hand in ("left", "right"):
        values, valid_mask = track_to_array(tracks[hand])
        new_values, new_valid, was_interp = interpolate_track(values, valid_mask, max_gap)
        new_tracks[hand] = array_to_track(new_values, new_valid)
        interpolated_flags[hand] = was_interp.tolist()

        n_filled = int(was_interp.sum())
        n_before = int(valid_mask.sum())
        n_after = int(new_valid.sum())
        print(f"{hand}: {n_before} detected -> {n_after} after filling "
              f"({n_filled} frames interpolated, max_gap={max_gap})")

    save_track_json(
        output_path, data["fps"], data["width"], data["height"],
        tracks=new_tracks, interpolated=interpolated_flags,
    )
    print(f"Done -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to raw track JSON")
    parser.add_argument("--output", required=True, help="Path to write interpolated JSON")
    parser.add_argument("--max-gap", type=int, default=12,
                         help="Max consecutive missing frames to fill (frames, not seconds)")
    args = parser.parse_args()

    interpolate_file(args.input, args.output, args.max_gap)