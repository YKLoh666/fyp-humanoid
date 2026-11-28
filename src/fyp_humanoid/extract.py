"""Slim WiLoR detections -> per-side arrays in the ego camera frame."""
import numpy as np

from .constants import N_JOINTS, SIDES, WRIST
from .geometry import crop_angle_deg, crop_rotation, crop_to_full_translation


def select_hands(dets):
    """Per frame {'left': (det, n_candidates) | None, 'right': ...}: highest-confidence detection per side."""
    out = []
    for frame in dets:
        sel, cnt = {s: None for s in SIDES}, {s: 0 for s in SIDES}
        for d in sorted(frame, key=lambda d: -d["conf"]):
            side = "right" if d["is_right"] else "left"
            cnt[side] += 1
            if sel[side] is None:
                sel[side] = d
        out.append({s: (sel[s], cnt[s]) if sel[s] is not None else None for s in SIDES})
    return out


def extract_arrays(dets, K, box_scale, alpha):
    """-> {side: dict of (n, ...) arrays}; NaN where the side has no detection."""
    n = len(dets)
    nan = lambda *shape: np.full(shape, np.nan)
    out = {s: dict(joints_cam=nan(n, N_JOINTS, 3), kp_root=nan(n, N_JOINTS, 3), hand_pose=nan(n, 15, 3),
                   global_orient=nan(n, 3), betas=nan(n, 10), conf=nan(n), box=nan(n, 4),
                   crop_angle=nan(n), n_cands=np.zeros(n)) for s in SIDES}
    for i, sel in enumerate(select_hands(dets)):
        for s in SIDES:
            if sel[s] is None:
                continue
            d, cnt = sel[s]
            t = crop_to_full_translation(d["cam"], d["box"], K, box_scale)
            o = out[s]
            o["joints_cam"][i] = d["kp3d"] @ crop_rotation(d["box"], K, alpha).T + t
            o["kp_root"][i] = d["kp3d"] - d["kp3d"][WRIST]
            o["hand_pose"][i] = np.asarray(d["hand_pose"]).reshape(15, 3)
            o["global_orient"][i] = np.asarray(d["global_orient"]).reshape(3)
            if d["betas"] is not None:
                o["betas"][i] = np.asarray(d["betas"]).reshape(10)
            o["conf"][i], o["box"][i] = d["conf"], d["box"]
            o["crop_angle"][i], o["n_cands"][i] = crop_angle_deg(d["box"], K), cnt
    return out
