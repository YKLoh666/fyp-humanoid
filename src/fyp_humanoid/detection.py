from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------- detections
@dataclass
class HandDetection:
    """One hand in one frame. Model-agnostic part: this is all the interface needs."""
    side: str             # "left" | "right"
    kp: np.ndarray        # (21,3) raw keypoints in the model's own frame, OpenPose joint order
    det_conf: float       # detector confidence (a weak proxy for pose accuracy)
    bbox: np.ndarray      # (4,) x1,y1,x2,y2 in pixels
    kp2d: np.ndarray | None  # (21,2) joint positions in pixels, or None (results saved before kp2d existed)


@dataclass
class WiLoRDetection(HandDetection):
    """WiLoR-only extras (MediaPipe has no equivalent)."""
    betas: np.ndarray         # (10,)
    global_orient: np.ndarray  # (3,) axis-angle. Never filter this raw; convert to quaternions first.
    hand_pose: np.ndarray     # (15,3) axis-angle, MANO joint order
    cam_t: np.ndarray         # (3,) pred_cam_t_full (virtual-camera, not metric)
    focal: float              # scaled_focal_length
