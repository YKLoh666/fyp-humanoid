from __future__ import annotations

import numpy as np

from ..core import HANDS
from ..detection import WiLoRDetection


def reprojection_error(seq, size=None) -> dict:
    """Return median pixel error for WiLoR's absolute-joint projection."""
    w, h = size or seq.size
    errors = []
    for frame in seq.frames:
        for detection in frame.values():
            if not isinstance(detection, WiLoRDetection) or detection.kp2d is None:
                continue
            points = detection.kp + detection.cam_t
            projected = detection.focal * points[:, :2] / points[:, 2:3] + np.array([w / 2, h / 2])
            errors.append(np.linalg.norm(projected - detection.kp2d, axis=1).mean())
    return {"median_px": float(np.median(errors)) if errors else float("nan"), "n": len(errors)}


# --------------------------------------------------------------------------- detection diagnostics
def recall_curve(pred, gt, thresholds=(0.1, 0.2, 0.3, 0.5, 0.7), hands=HANDS) -> dict:
    """{side: {threshold: recall}}: GT-valid frames in which the prediction has that hand at det_conf >= threshold."""
    out = {}
    for side in hands:
        if side not in gt.sides_present():
            continue
        g = gt.valid(side)
        if g.sum() == 0:
            continue
        conf = np.array([pred.frames[i][side].det_conf if side in pred.frames[i] else -1.0 for i in range(len(pred))])
        out[side] = {t: float(((conf >= t) & g).sum() / g.sum()) for t in thresholds}
    return out


def handedness_report(pred, gt, hands=HANDS) -> dict:
    """Left/right swap check. For frames where the prediction has `side` and GT has BOTH hands, compare the predicted
    wrist (2D) with the GT wrist of the same side and of the other side.
    closer_to_other counts frames where the other GT hand is closer: many of them means swapped labels.
    median_px_same is the typical distance to the same-side GT wrist (large with few swaps = detections that
    match neither hand). Unreliable when the two hands are close together in the image."""
    out = {}
    for side in hands:
        other = "left" if side == "right" else "right"
        if side not in gt.sides_present() or other not in gt.sides_present() or side not in pred.sides_present():
            continue
        Pw, Gs, Go = pred.kp2d(side)[:, 0], gt.kp2d(side)[:, 0], gt.kp2d(other)[:, 0]
        ok = np.isfinite(Pw).all(1) & np.isfinite(Gs).all(1) & np.isfinite(Go).all(1)
        if not ok.any():
            continue
        ds, do = np.linalg.norm(Pw - Gs, axis=1)[ok], np.linalg.norm(Pw - Go, axis=1)[ok]
        out[side] = {"n": int(ok.sum()), "closer_to_other": int((do < ds).sum()),
                     "median_px_same": float(np.median(ds)), "median_px_other": float(np.median(do))}
    return out
