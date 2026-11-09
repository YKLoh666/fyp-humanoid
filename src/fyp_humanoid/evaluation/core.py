from __future__ import annotations

import numpy as np

from ..detection import WiLoRDetection

MM = 1000.0

# --------------------------------------------------------------------------- helpers
def procrustes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Similarity-align X (N,3) onto Y (N,3): optimal scale, rotation (no reflection), translation."""
    mx, my = X.mean(0), Y.mean(0)
    X0, Y0 = X - mx, Y - my
    U, S, Vt = np.linalg.svd(X0.T @ Y0)
    d = np.sign(np.linalg.det(U @ Vt)) or 1.0
    D = np.diag([1.0, 1.0, d])
    s = (S * np.array([1.0, 1.0, d])).sum() / max((X0 ** 2).sum(), 1e-12)
    return s * X0 @ (U @ D @ Vt) + my


def bootstrap_ci(values, n: int = 2000, alpha: float = 0.05, seed: int = 0):
    """(mean, lo, hi) of the mean over `values` (one entry per sequence), NaNs dropped."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def _accel(J: np.ndarray, ids: np.ndarray):
    """Second difference of (T,21,3) joints on consecutive-frame triples; (K,21,3) and the triple mask (T-2,)."""
    a = J[2:] - 2 * J[1:-1] + J[:-2]
    consec = (np.diff(ids)[:-1] == 1) & (np.diff(ids)[1:] == 1)
    ok = consec & np.isfinite(a).all(axis=(1, 2))
    return a, ok


def _abs_joints(det):
    return det.kp.astype(np.float64) + det.cam_t.astype(np.float64) if isinstance(det, WiLoRDetection) else None


def reprojection_error(seq, size=None) -> dict:
    """Median pixel distance between kp2d and the projection of (kp + cam_t) with WiLoR's focal and the image
    centre. Small (a few px) supports using kp + cam_t as absolute camera-frame joints; large means the
    assumption or the principal point is wrong. `size` defaults to seq.size."""
    w, h = size or seq.size
    errs = []
    for f in seq.frames:
        for d in f.values():
            if isinstance(d, WiLoRDetection) and d.kp2d is not None:
                P = _abs_joints(d)
                uv = d.focal * P[:, :2] / P[:, 2:3] + np.array([w / 2, h / 2])
                errs.append(np.linalg.norm(uv - d.kp2d, axis=1).mean())
    return {"median_px": float(np.median(errs)) if errs else float("nan"), "n": len(errs)}
