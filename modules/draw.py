"""
draw.py -- Unit 2: drawing / visualization
=============================================
Loads a track JSON (works with predict.py's raw output, interpolate.py's
output, or smooth.py's output -- same schema throughout) and draws the
hand skeletons on top of the source video, writing a new output video.

This is the unit you run three times to visually compare raw vs.
interpolated vs. smoothed on the same footage.

USAGE
-----
    python draw.py --video handover.mp4 --joints raw.json          --output raw_overlay.mp4
    python draw.py --video handover.mp4 --joints interpolated.json --output interp_overlay.mp4
    python draw.py --video handover.mp4 --joints smoothed.json     --output smoothed_overlay.mp4

If the JSON has an "interpolated" flag array (i.e. it came from
interpolate.py or was passed through smooth.py afterwards), filled-in
frames are drawn in grey instead of the normal left/right hand color, so
you can see at a glance which joints were actually observed vs. estimated.
"""

import argparse

import cv2
import numpy as np

from common import (
    HAND_CONNECTIONS, HAND_COLORS, INTERPOLATED_COLOR,
    load_track_json, open_video_reader, FFmpegVideoWriter,
)


def draw_hand(frame, keypoints_2d, color):
    pts = np.asarray(keypoints_2d)[:, :2].astype(int)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 3, color, -1)


def draw_video(video_path, joints_path, output_path):
    data = load_track_json(joints_path)
    tracks = data["tracks"]
    interpolated = data.get("interpolated")

    cap, fps, width, height = open_video_reader(video_path)
    writer = FFmpegVideoWriter(output_path, fps, width, height)

    num_frames = data["num_frames"]
    frame_idx = 0

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if frame_idx >= num_frames:
            break  # joints JSON shorter than video (shouldn't normally happen)

        for hand in ("left", "right"):
            entry = tracks[hand][frame_idx]
            if entry is None:
                continue
            was_interp = bool(interpolated[hand][frame_idx]) if interpolated else False
            color = INTERPOLATED_COLOR if was_interp else HAND_COLORS[hand]
            draw_hand(frame_bgr, entry, color)

        writer.write(frame_bgr)
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"Drawn {frame_idx} frames...")

    cap.release()
    writer.close()
    print(f"Done. Wrote {frame_idx} frames -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Path to source video")
    parser.add_argument("--joints", required=True, help="Path to track JSON to draw")
    parser.add_argument("--output", required=True, help="Path to output overlay video")
    args = parser.parse_args()

    draw_video(args.video, args.joints, args.output)