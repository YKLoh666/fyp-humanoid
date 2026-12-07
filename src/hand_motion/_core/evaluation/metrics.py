"""Recording-level, NaN-safe wrist-relative pose and temporal metrics."""

import numpy as np
import pandas as pd

from hand_motion._core.constants import FINGERTIP_INDICES, MANO_EDGES


def mean(values, mask):
    selected = np.asarray(values)[np.asarray(mask, bool)]
    return float(selected.mean()) if selected.size else np.nan


def rotation_aligned_pose_error(prediction, target, valid):
    """Diagnostic only: best proper rotation about the wrist, without scale fitting."""
    p, g = prediction[valid, 1:], target[valid, 1:]
    if not len(p):
        return np.nan
    u, _, vh = np.linalg.svd(np.einsum("tji,tjk->tik", p, g))
    correction = np.broadcast_to(np.eye(3), u.shape).copy()
    correction[:, -1, -1] = np.linalg.det(u @ vh)
    aligned = p @ (u @ correction @ vh)
    return float(np.linalg.norm(aligned - g, axis=-1).mean() * 1000)


def root_orientation_error_deg(prediction, target, valid):
    """Mean SO(3) geodesic error, with prediction and target in the same frame."""
    valid = np.asarray(valid, bool) & np.isfinite(prediction).all((1, 2)) & np.isfinite(
        target
    ).all((1, 2))
    if not valid.any():
        return np.nan
    relative = np.swapaxes(target[valid], -1, -2) @ prediction[valid]
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(cosine)).mean())


def pose_metrics(prediction, target, mask, rotations=None, left=False):
    mask = mask & np.isfinite(target).all(-1) & np.isfinite(prediction).all(-1)
    error = np.linalg.norm(prediction - target, axis=-1) * 1000
    row = {
        "mpjpe20": mean(error[:, 1:], mask[:, 1:]),
        "fingertip_mpjpe": mean(error[:, FINGERTIP_INDICES], mask[:, FINGERTIP_INDICES]),
    }
    for threshold in (5, 10, 20, 30, 50):
        row[f"pck{threshold}"] = mean(error[:, 1:] <= threshold, mask[:, 1:]) * 100
    for order, label in ((1, "velocity"), (2, "acceleration")):
        valid = mask.copy()
        for _ in range(order):
            valid = valid[1:] & valid[:-1]
        difference = np.diff(prediction, n=order, axis=0) - np.diff(target, n=order, axis=0)
        row[label] = mean(
            np.linalg.norm(difference[:, 1:], axis=-1) * 1000 * 30**order, valid[:, 1:]
        )
    parent, child = zip(*MANO_EDGES)
    p = np.linalg.norm(prediction[:, parent, :] - prediction[:, child, :], axis=-1)
    g = np.linalg.norm(target[:, parent, :] - target[:, child, :], axis=-1)
    valid = mask[:, parent] & mask[:, child]
    row["bone_error"] = mean(np.abs(p - g) * 1000, valid)
    variation, reference = [], []
    for bone in range(20):
        keep = valid[:, bone]
        if keep.sum() > 1:
            variation.append(p[keep, bone].std() * 1000)
            reference.append(g[keep, bone].std() * 1000)
    row["bone_variation"] = float(np.mean(variation)) if variation else np.nan
    row["gt_bone_variation"] = float(np.mean(reference)) if reference else np.nan
    if rotations is not None:
        p, g = prediction.copy(), target.copy()
        if left:
            p[..., 0] *= -1
            g[..., 0] *= -1
        p = np.einsum("tjc,tcd->tjd", p, rotations)
        g = np.einsum("tjc,tcd->tjd", g, rotations)
        rotation_valid = np.isfinite(rotations).all((1, 2))
        for order, label in ((1, "world_velocity"), (2, "world_acceleration")):
            valid = mask & rotation_valid[:, None]
            for _ in range(order):
                valid = valid[1:] & valid[:-1]
            difference = np.diff(p, n=order, axis=0) - np.diff(g, n=order, axis=0)
            row[label] = mean(
                np.linalg.norm(difference[:, 1:], axis=-1) * 1000 * 30**order, valid[:, 1:]
            )
    return row


def summarize(rows):
    frame = pd.DataFrame(rows)
    identifiers = ["recording", "subject", "object", "method", "subset"]
    metrics = [c for c in frame.select_dtypes(include="number") if c not in ("side", "frames")]
    # Both hands contribute once to each recording; recordings contribute equally.
    recording = frame.groupby(identifiers, dropna=False)[metrics].mean().reset_index()
    summary = recording.groupby(["method", "subset"])[metrics].mean().reset_index()
    subjects = recording.groupby(["subject", "method", "subset"])[metrics].mean().reset_index()
    return frame, recording, summary, subjects


def paired_intervals(recording, reference, count=2000):
    rows = []
    rng = np.random.default_rng(42)
    metrics = recording.select_dtypes(include="number").columns
    for (method, subset), group in recording.groupby(["method", "subset"]):
        if method == reference:
            continue
        baseline = recording[(recording.method == reference) & (recording.subset == subset)]
        merged = group.merge(baseline, on="recording", suffixes=("_method", "_reference"))
        for metric in metrics:
            delta = (merged[f"{metric}_method"] - merged[f"{metric}_reference"]).dropna().to_numpy()
            if not len(delta):
                continue
            estimates = delta[rng.integers(len(delta), size=(count, len(delta)))].mean(1)
            lo, hi = np.quantile(estimates, [0.025, 0.975])
            rows.append(
                {
                    "method": method,
                    "reference": reference,
                    "subset": subset,
                    "metric": metric,
                    "difference": delta.mean(),
                    "lo": lo,
                    "hi": hi,
                    "recordings": len(delta),
                }
            )
    return pd.DataFrame(rows)


def motion_metrics(
    prediction, target, frames, rotations=None, root_rotation=None, gt_root_rotation=None
):
    """Physical fidelity, anatomy and global wrist/depth metrics; no fitted alignment."""
    from hand_motion._core.data import relative

    p, pv = relative(prediction)
    g, gv = relative(target)
    mask = pv & gv & frames[:, None]
    row = pose_metrics(p, g, mask, rotations)
    if root_rotation is not None and gt_root_rotation is not None:
        row["root_orientation_deg"] = root_orientation_error_deg(
            root_rotation, gt_root_rotation, frames
        )
    row["rotation_aligned_mpjpe20"] = rotation_aligned_pose_error(p, g, mask.all(-1))
    parent, child = zip(*MANO_EDGES)
    a = p[:, child] - p[:, parent]
    b = g[:, child] - g[:, parent]
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    valid = mask[:, parent] & mask[:, child] & (na > 1e-8) & (nb > 1e-8)
    cosine = np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-12)
    row["direction_deg"] = mean(np.degrees(np.arccos(cosine.clip(-1, 1))), valid)
    finger = [8, 12, 16, 20]
    pa = np.linalg.norm(p[:, finger] - p[:, 4:5], axis=-1)
    ga = np.linalg.norm(g[:, finger] - g[:, 4:5], axis=-1)
    row["aperture_mm"] = mean(np.abs(pa - ga) * 1000, mask[:, finger] & mask[:, 4:5])
    wrist_valid = frames & np.isfinite(prediction[:, 0]).all(-1) & np.isfinite(target[:, 0]).all(-1)
    e = prediction[:, 0] - target[:, 0]
    row["wrist_mm"] = mean(np.linalg.norm(e, axis=-1) * 1000, wrist_valid)
    row["depth_mm"] = mean(np.abs(e[:, 2]) * 1000, wrist_valid)
    row["depth_bias_mm"] = mean(e[:, 2] * 1000, wrist_valid)
    for order, label in ((1, "velocity"), (2, "acceleration")):
        valid = wrist_valid.copy()
        for _ in range(order):
            valid = valid[1:] & valid[:-1]
        difference = np.diff(e, n=order, axis=0) * 1000 * 30**order
        row[f"wrist_{label}"] = mean(np.linalg.norm(difference, axis=-1), valid)
        row[f"depth_{label}"] = mean(np.abs(difference[:, 2]), valid)
    speed_valid = mask[1:, 1:] & mask[:-1, 1:]

    def ratio(a, b, valid):
        denominator = mean(b, valid)
        return mean(a, valid) / denominator if denominator > 1e-9 else np.nan

    row["pose_speed_ratio"] = ratio(
        np.linalg.norm(np.diff(p[:, 1:], axis=0), axis=-1),
        np.linalg.norm(np.diff(g[:, 1:], axis=0), axis=-1),
        speed_valid,
    )
    wrist_stencil = wrist_valid[1:] & wrist_valid[:-1]
    row["wrist_speed_ratio"] = ratio(
        np.linalg.norm(np.diff(prediction[:, 0], axis=0), axis=-1),
        np.linalg.norm(np.diff(target[:, 0], axis=0), axis=-1),
        wrist_stencil,
    )
    for horizon in (1, 3, 10):
        valid = wrist_valid.copy()
        for _ in range(horizon):
            valid = valid[1:] & valid[:-1]
        displacement_error = e[horizon:] - e[:-horizon]
        row[f"wrist_displacement_{horizon}_mm"] = mean(
            np.linalg.norm(displacement_error, axis=-1) * 1000, valid
        )
    speed = np.linalg.norm(np.diff(prediction[:, 0], axis=0), axis=-1) * 30
    gt_speed = np.linalg.norm(np.diff(target[:, 0], axis=0), axis=-1) * 30
    row["moving_speed_ratio"] = ratio(speed, gt_speed, wrist_stencil & (gt_speed >= 0.1))
    row["slow_wrist_speed_mm_s"] = mean(speed * 1000, wrist_stencil & (gt_speed < 0.02))
    row["palm_fingertips_mm"] = palm_fingertip_error(prediction, target, frames)
    wrist_lags = []
    for lag in range(-5, 6):
        idx = np.arange(5, max(5, len(prediction) - 6))
        valid = wrist_stencil[idx] & wrist_stencil[idx - lag]
        if valid.sum() >= 10:
            predicted_velocity = np.diff(prediction[:, 0], axis=0)[idx[valid]]
            target_velocity = np.diff(target[:, 0], axis=0)[idx[valid] - lag]
            wrist_lags.append((np.square(predicted_velocity - target_velocity).mean(), lag))
    row["wrist_lag_frames"] = float(min(wrist_lags)[1]) if wrist_lags else np.nan
    # Diagnostic best alignment of pose velocities; positive lag means prediction trails GT.
    lags = []
    for lag in range(-5, 6):
        a_idx = np.arange(1, len(p))
        b_idx = a_idx - lag
        keep = (b_idx >= 1) & (b_idx < len(p))
        a_idx, b_idx = a_idx[keep], b_idx[keep]
        ok = (mask[a_idx, 1:] & mask[a_idx - 1, 1:] & mask[b_idx, 1:] & mask[b_idx - 1, 1:]).all(-1)
        if ok.sum() >= 10:
            a = (p[a_idx, 1:] - p[a_idx - 1, 1:])[ok]
            b = (g[b_idx, 1:] - g[b_idx - 1, 1:])[ok]
            lags.append((float(np.mean((a - b) ** 2)), lag))
    row["best_lag_frames"] = float(min(lags)[1]) if lags else np.nan
    return row


def palm_frame(joints):
    centered = joints - joints[:, :1]

    def unit(vector):
        norm = np.linalg.norm(vector, axis=-1, keepdims=True)
        return vector / np.where(norm > 0.001, norm, np.nan)

    forward = unit(centered[:, 9])
    across = centered[:, 5] - centered[:, 17]
    across = unit(across - (across * forward).sum(-1, keepdims=True) * forward)
    axes = np.stack((across, forward, np.cross(across, forward)), axis=-1)
    return centered @ axes


def palm_fingertip_error(prediction, target, frames):
    predicted = palm_frame(prediction)
    truth = palm_frame(target)
    valid = frames & np.isfinite(predicted).all((1, 2)) & np.isfinite(truth).all((1, 2))
    error = np.linalg.norm(predicted[:, FINGERTIP_INDICES] - truth[:, FINGERTIP_INDICES], axis=-1)
    return mean(error * 1000, valid)
