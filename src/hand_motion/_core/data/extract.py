"""Slim WiLoR detections -> per-side arrays in the ego camera frame.

Outputs are keyed without the `pred_` prefix; the builder saves them as
`{side}_pred_{key}`. `joints_cam` additionally becomes `{side}_pred_cam`.
Optional fields (`hand_pose`, `global_orient`, `betas`) stay NaN when the
detector omitted them — callers must tolerate NaN in those slots.
"""
import numpy as np

from hand_motion._core.constants import N_JOINTS, SIDES, WRIST
from hand_motion._core.geometry import crop_angle_deg, crop_rotation, crop_to_full_translation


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

    def nan(*shape, dtype=np.float64):
        return np.full(shape, np.nan, dtype=dtype)

    out = {s: dict(
        joints_cam=nan(n, N_JOINTS, 3),
        kp_root=nan(n, N_JOINTS, 3),
        hand_pose=nan(n, 15, 3),
        global_orient=nan(n, 3),
        betas=nan(n, 10),
        conf=nan(n),
        box=nan(n, 4),
        crop_angle=nan(n),
        n_cands=np.zeros(n, dtype=np.float64),
    ) for s in SIDES}

    for i, sel in enumerate(select_hands(dets)):
        for s in SIDES:
            if sel[s] is None:
                continue
            d, cnt = sel[s]
            t = crop_to_full_translation(d["cam"], d["box"], K, box_scale)
            o = out[s]

            # core joints: kp3d is in crop-local frame; un-rotate + translate to camera frame
            kp3d = np.asarray(d["kp3d"])
            o["joints_cam"][i] = (kp3d @ crop_rotation(d["box"], K, alpha).T + t).astype(np.float64)
            o["kp_root"][i]    = (kp3d - kp3d[WRIST]).astype(np.float64)

            # optional MANO parameters — tolerate missing keys in the slim detections
            hp = d.get("hand_pose")
            if hp is not None:
                o["hand_pose"][i] = np.asarray(hp).reshape(15, 3).astype(np.float64)
            go = d.get("global_orient")
            if go is not None:
                o["global_orient"][i] = np.asarray(go).reshape(3).astype(np.float64)
            bet = d.get("betas")
            if bet is not None:
                o["betas"][i] = np.asarray(bet).reshape(10).astype(np.float64)

            o["conf"][i]        = float(d["conf"])
            o["box"][i]         = np.asarray(d["box"], dtype=np.float64)
            o["crop_angle"][i]  = float(crop_angle_deg(d["box"], K))
            o["n_cands"][i]     = float(cnt)

    return out