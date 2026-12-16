"""Evaluation-only camera-motion compensation helpers.

This module consumes paired prediction archives without changing the frozen metrics or
training path. Extrinsics use ARCTIC's world-to-camera convention.
"""

import numpy as np

from hand_motion._core.geometry import cam_to_world


def to_world(points_camera, cam_R, cam_T):
    """Transform (T,J,3) camera points with paired ARCTIC extrinsics.

    Recording joints are in real camera coordinates for both hands. Do not mirror.
    """
    points = np.asarray(points_camera, dtype=float).copy()
    return cam_to_world(points, np.asarray(cam_R), np.asarray(cam_T), "w2c")


def wrist_metrics(prediction, target, mask, fps=30., threshold=.1):
    """Position, temporal, speed-ratio and displacement metrics on a common mask."""
    p, g = np.asarray(prediction)[:, 0], np.asarray(target)[:, 0]
    ok = np.asarray(mask, bool) & np.isfinite(p).all(-1) & np.isfinite(g).all(-1)
    result = {"position_mm": _mean(np.linalg.norm(p - g, axis=-1) * 1000, ok)}
    for order, name in ((1, "velocity"), (2, "acceleration")):
        valid = ok.copy()
        for _ in range(order):
            valid = valid[1:] & valid[:-1]
        dp, dg = np.diff(p, n=order, axis=0), np.diff(g, n=order, axis=0)
        result[f"{name}_error"] = _mean(np.linalg.norm(dp - dg, axis=-1) * fps**order * 1000, valid)
        if order == 1:
            pred_speed = np.linalg.norm(dp, axis=-1) * fps
            gt_speed = np.linalg.norm(dg, axis=-1) * fps
            result["speed_ratio"] = _mean(pred_speed / np.maximum(gt_speed, 1e-9), valid & (gt_speed > 1e-9))
            result["speed_ratio_gt_over_threshold"] = _mean(
                pred_speed / np.maximum(gt_speed, 1e-9), valid & (gt_speed > threshold))
    for offset in (1, 3, 10):
        valid = ok[offset:] & ok[:-offset]
        pd = p[offset:] - p[:-offset]
        gd = g[offset:] - g[:-offset]
        result[f"displacement_{offset}_mm"] = _mean(np.linalg.norm(pd - gd, axis=-1) * 1000, valid)
    for lag in range(-5, 6):
        a = np.arange(1, len(p) - 1)
        b = a - lag
        keep = (b >= 1) & (b < len(p))
        a, b = a[keep], b[keep]
        stencil_a = ok[a] & ok[a - 1]
        stencil_b = ok[b] & ok[b - 1]
        keep = stencil_a & stencil_b
        if keep.sum() >= 10:
            if "_lag_candidates" not in result:
                result["_lag_candidates"] = []
            pv = p[a[keep]] - p[a[keep] - 1]
            gv = g[b[keep]] - g[b[keep] - 1]
            result["_lag_candidates"].append((float(np.square(pv - gv).mean()), lag))
    candidates = result.pop("_lag_candidates", [])
    result["lag_frames"] = float(min(candidates)[1]) if candidates else float("nan")
    return result


def perturb_extrinsics(cam_R, cam_T, *, rotation_sigma_deg=0., rotation_drift_deg_s=0.,
                       translation_sigma_m=0., translation_drift_m_s=0., scale=1., seed=42):
    """Perturb the prediction transform while leaving target transforms untouched."""
    from scipy.spatial.transform import Rotation

    R, T = np.asarray(cam_R, float).copy(), np.asarray(cam_T, float).copy()
    rng = np.random.default_rng(seed)
    n = len(T)
    times = np.arange(n) / 30.
    rotvec = rng.normal(0, np.radians(rotation_sigma_deg), (n, 3))
    rotvec += times[:, None] * np.radians(rotation_drift_deg_s) * np.array([0., 1., 0.])
    Rnoise = Rotation.from_rotvec(rotvec).as_matrix()
    Rperturbed = np.einsum("nij,njk->nik", Rnoise, R)
    trans = rng.normal(0, translation_sigma_m, T.shape)
    trans += times[:, None] * translation_drift_m_s * np.array([1., 0., 0.])
    return Rperturbed, T * scale + trans


def camera_motion_stats(cam_R, cam_T, timestamps=None, extrinsics=True):
    """Per-sequence median and p95 camera angular and translation speeds."""
    from scipy.spatial.transform import Rotation

    R, T = np.asarray(cam_R), np.asarray(cam_T)
    position = -np.einsum("nji,nj->ni", R, T) if extrinsics else T
    times = np.asarray(timestamps if timestamps is not None else np.arange(len(T)) / 30., float)
    dt = np.diff(times)
    angle = np.linalg.norm((Rotation.from_matrix(R[1:]) * Rotation.from_matrix(R[:-1]).inv()).as_rotvec(), axis=1)
    rotation_rate = np.degrees(angle / dt)
    speed = np.linalg.norm(np.diff(position, axis=0), axis=1) / dt
    return {"rotation_rate_median_deg_s": float(np.median(rotation_rate)),
            "rotation_rate_p95_deg_s": float(np.quantile(rotation_rate, .95)),
            "translation_speed_median_m_s": float(np.median(speed)),
            "translation_speed_p95_m_s": float(np.quantile(speed, .95))}


def _mean(values, mask):
    selected = np.asarray(values)[np.asarray(mask, bool)]
    return float(selected.mean()) if selected.size else float("nan")
