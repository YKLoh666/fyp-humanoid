"""Recording-level, NaN-safe wrist-relative pose and temporal metrics."""

import numpy as np
import pandas as pd

from .constants import FINGERTIP_INDICES, MANO_EDGES


def mean(values, mask):
    selected = np.asarray(values)[np.asarray(mask, bool)]
    return float(selected.mean()) if selected.size else np.nan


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
