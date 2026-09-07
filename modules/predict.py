"""
Runs WiLoR-mini on every frame of an input video and exports the raw hand joint tracks to a JSON file, using the
track-based schema documented in common.py.

USAGE
-----
    python predict.py --input handover.mp4 --output raw.json

NOTE ON OUTPUT FORMAT -- VERIFY BEFORE TRUSTING
-------------------------------------------------
Based on WiLoR-mini's public usage pattern: pipe.predict(image) returns a
list of dicts, one per detected hand, each with 'is_right' and
'wilor_preds' -> 'pred_keypoints_2d' (21 joints). Uncomment the debug print
below on your first run to confirm this matches your installed version.
"""

import argparse

import cv2
import numpy as np
import torch
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
    WiLorHandPose3dEstimationPipeline,
)

from common import open_video_reader, save_track_json


def predict_video(input_path, output_path, device_str=None, dtype_str="fp32"):
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float16 if dtype_str == "fp16" else torch.float32
    pipe = WiLorHandPose3dEstimationPipeline(device=device, dtype=dtype, verbose=False)

    cap, fps, width, height = open_video_reader(input_path)

    left_track, right_track = [], []
    frame_idx = 0

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        outputs = pipe.predict(image_rgb)

        left_kpts, right_kpts = None, None
        for hand in outputs:
            kpts_2d = np.array(hand["wilor_preds"]["pred_keypoints_2d"]).reshape(21, -1)[:, :2]
            if bool(hand["is_right"]):
                if right_kpts is None:  # keep first if duplicate detections
                    right_kpts = kpts_2d.tolist()
            else:
                if left_kpts is None:
                    left_kpts = kpts_2d.tolist()

        left_track.append(left_kpts)
        right_track.append(right_kpts)

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"Processed {frame_idx} frames...")

    cap.release()

    save_track_json(
        output_path, fps, width, height,
        tracks={"left": left_track, "right": right_track},
    )

    n_left = sum(1 for x in left_track if x is not None)
    n_right = sum(1 for x in right_track if x is not None)
    print(f"Done. {frame_idx} frames -> {output_path}")
    print(f"Left hand detected in {n_left}/{frame_idx} frames "
          f"({100*n_left/frame_idx:.1f}%)")
    print(f"Right hand detected in {n_right}/{frame_idx} frames "
          f"({100*n_right/frame_idx:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to input video")
    parser.add_argument("--output", required=True, help="Path to output JSON")
    parser.add_argument("--device", default=None, help="'cuda' or 'cpu' (auto-detected if omitted)")
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"],
                         help="fp32 recommended on Pascal GPUs like the P2000")
    args = parser.parse_args()

    predict_video(args.input, args.output, args.device, args.dtype)