from __future__ import annotations

import numpy as np

from ..core import HANDS
from ..detection import WiLoRDetection

MM = 1000.0

from .core import _abs_joints, _accel
from .diagnostics import reprojection_error  # noqa: F401


# --------------------------------------------------------------------------- evaluate
def evaluate(pred, gt, min_conf: float = 0.0, hands=HANDS) -> dict:
    """Evaluate the focused project scoreboard on aligned hand sequences.

    The result contains detection recall, root-relative pose MPJPE, and temporal
    acceleration error. Camera-space metrics are included only when ``pred`` is
    explicitly marked as calibrated camera-space data, as done by
    :func:`relift_cam_t`. Raw WiLoR outputs receive virtual-camera diagnostics
    instead and must not be interpreted as metric depth.
    """
    if len(pred) != len(gt):
        raise ValueError(f"length mismatch: pred {len(pred)} vs gt {len(gt)}; build both from the same frame list")
    T = len(gt)
    ids = np.asarray(gt.meta.get("frames", np.arange(T)), dtype=np.int64)
    calibrated_camera = pred.meta.get("camera_space") == "calibrated"

    per_frame: dict[str, dict[str, np.ndarray]] = {}
    out: dict[str, dict] = {}
    for side in hands:
        n_gt = int(gt.valid(side).sum()) if side in gt.sides_present() else 0
        if n_gt == 0:
            continue
        idx = np.array([i for i in range(T) if side in pred.frames[i] and side in gt.frames[i]
                        and pred.frames[i][side].det_conf >= min_conf], dtype=int)
        r = {"n_gt": n_gt, "n_matched": len(idx), "recall": len(idx) / n_gt}
        gv = gt.valid(side)
        r["n_extra"] = int(sum(1 for i in range(T) if side in pred.frames[i] and not gv[i]
                               and pred.frames[i][side].det_conf >= min_conf))
        out[side] = r
        if len(idx) == 0:
            continue
        m = np.zeros(T, bool)
        m[idx] = True
        mask = m[:, None, None]
        P = np.where(mask, pred.kp_raw(side), np.nan)
        G = np.where(mask, gt.kp_raw(side), np.nan)
        Pr, Gr = P - P[:, :1], G - G[:, :1]
        pf = per_frame[side] = {}
        pf["mpjpe_root"] = MM * np.linalg.norm(Pr[idx] - Gr[idx], axis=-1).mean(-1)

        ap, okp = _accel(np.where(mask, Pr, np.nan), ids)
        ag, _ = _accel(np.where(mask, Gr, np.nan), ids)
        pf["accel_root"] = MM * np.linalg.norm(ap[okp] - ag[okp], axis=-1).mean(-1)
        pf["accel_pred_root"] = MM * np.linalg.norm(ap[okp], axis=-1).mean(-1)
        pf["accel_gt_root"] = MM * np.linalg.norm(ag[okp], axis=-1).mean(-1)
        r["n_accel"] = int(okp.sum())

        if isinstance(pred.frames[idx[0]][side], WiLoRDetection):
            Pa = np.full_like(P, np.nan)
            Pa[idx] = np.stack([_abs_joints(pred.frames[i][side]) for i in idx])
            wp, wg = Pa[idx, 0], G[idx, 0]
            if calibrated_camera:
                pf["mpjpe_camera"] = MM * np.linalg.norm(Pa[idx] - G[idx], axis=-1).mean(-1)
                pf["wrist_xyz_camera"] = MM * np.linalg.norm(wp - wg, axis=-1)
                pf["wrist_z_camera"] = MM * np.abs(wp[:, 2] - wg[:, 2])
                aa, oka = _accel(Pa, ids)
                ag2, _ = _accel(np.where(mask, G, np.nan), ids)
                pf["accel_camera"] = MM * np.linalg.norm(aa[oka] - ag2[oka], axis=-1).mean(-1)
                r["n_accel_camera"] = int(oka.sum())
            else:
                pf["wrist_z_virtual"] = MM * np.abs(wp[:, 2] - wg[:, 2])
                ok = (wp[:, 2] > 0) & (wg[:, 2] > 0)
                if ok.any():
                    r["z_logratio_std"] = float(np.log(wp[ok, 2] / wg[ok, 2]).std())
        for k, v in pf.items():
            r[k] = float(np.mean(v)) if len(v) else float("nan")

    if per_frame:
        pooled = {"n_gt": sum(out[s]["n_gt"] for s in out), "n_matched": sum(out[s]["n_matched"] for s in out)}
        pooled["recall"] = pooled["n_matched"] / pooled["n_gt"]
        pooled["n_extra"] = sum(out[s].get("n_extra", 0) for s in out)
        pooled["n_accel"] = sum(out[s].get("n_accel", 0) for s in out)
        pooled["n_accel_camera"] = sum(out[s].get("n_accel_camera", 0) for s in out)
        keys = {k for pf in per_frame.values() for k in pf}
        for k in keys:
            v = np.concatenate([pf[k] for pf in per_frame.values() if k in pf])
            pooled[k] = float(v.mean()) if len(v) else float("nan")
        out["all"] = pooled
    return out
