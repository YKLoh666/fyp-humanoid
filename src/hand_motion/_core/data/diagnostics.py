"""Per-sequence statistics (index.csv) used to inspect the extraction, not part of the refiner evaluation."""

import json

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from hand_motion._core.constants import SIDES, WRIST
from hand_motion._core.utils import runs


def side_stats(P, G):
    """P, G: (n,21,3) camera frame, NaN where missing. Lengths in cm except *_mm."""
    det, gv = np.isfinite(P).all((1, 2)), np.isfinite(G).all((1, 2))
    m = det & gv
    row = {
        "n_frames": len(P),
        "n_gt": int(gv.sum()),
        "n_matched": int(m.sum()),
        "det_rate": float(m.sum() / max(1, gv.sum())),
    }
    gaps = [b - a for a, b in runs(gv & ~det)]
    row.update(n_gaps=len(gaps), longest_gap=max(gaps) if gaps else 0)
    if m.sum() == 0:
        return row
    p, g = P[m], G[m]
    e = (p[:, WRIST] - g[:, WRIST]) * 100  # cm
    per_joint_err = np.linalg.norm(p - g, axis=-1)  # metres, (n,21)
    row.update(
        mpjpe_cam=np.linalg.norm(p - g, axis=-1).mean() * 100,  # cm
        mpjpe_mm=float(np.nanmean(per_joint_err) * 1000.0),  # mm (§6 direct fidelity metric)
        mpjpe_root=np.linalg.norm((p - p[:, :1]) - (g - g[:, :1]), axis=-1).mean() * 100,
        wrist_err=np.linalg.norm(e, axis=1).mean(),
        bias_x=e[:, 0].mean(),
        bias_y=e[:, 1].mean(),
        bias_z=e[:, 2].mean(),
        gt_depth=g[:, WRIST, 2].mean() * 100,
        size_ratio=(
            np.linalg.norm(p[:, 9] - p[:, 0], axis=-1)
            / np.clip(np.linalg.norm(g[:, 9] - g[:, 0], axis=-1), 1e-9, None)
        ).mean(),
    )
    row["depth_bias_pct"] = 100 * row["bias_z"] / max(row["gt_depth"], 1e-9)
    return row


def rebuild_index(cfg):
    """Recompute per-sequence stats from the saved npz files (cheap, no inference) and write work/index.csv."""
    rows = []
    for p in tqdm(sorted(cfg.seq_dir.glob("s*/*.npz")), desc="index"):
        with np.load(p) as z:
            meta = json.loads(str(z["meta"]))
            for s in SIDES:
                st = side_stats(z[f"{s}_pred_cam"], z[f"{s}_gt_cam"])
                if f"{s}_vis_mask" in z:  # §5 mined mask (new schema)
                    st["mask_rate"] = float(1.0 - z[f"{s}_vis_mask"].mean())
                rows.append(
                    {
                        "subject": meta["subject"],
                        "seq": meta["seq"],
                        "split": meta["split"],
                        "side": s,
                        **st,
                    }
                )
    df = pd.DataFrame(rows)
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg.work_dir / "index.csv", index=False)
    return df


def bias_by_subject(df):
    cols = [
        "det_rate",
        "mpjpe_cam",
        "mpjpe_mm",
        "mpjpe_root",
        "wrist_err",
        "bias_x",
        "bias_z",
        "depth_bias_pct",
        "size_ratio",
    ]
    if "mask_rate" in df.columns:  # only if the new schema was loaded
        cols.append("mask_rate")
    return df.groupby(["side", "subject"])[cols].mean().round(3)
