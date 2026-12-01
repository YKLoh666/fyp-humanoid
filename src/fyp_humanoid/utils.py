"""Small helpers with no heavy dependencies."""
import hashlib
import os
import pickle
from pathlib import Path

import numpy as np


def runs(mask):
    """(start, end) index pairs (end exclusive) of consecutive True values."""
    m = np.asarray(mask, dtype=int)
    edges = np.flatnonzero(np.diff(np.r_[0, m, 0]))
    return list(zip(edges[::2], edges[1::2]))


def interp_linear(x, valid):
    """x (T, F): linear interpolation across frames where `valid`; edge values are held."""
    x, valid = np.asarray(x, float), np.asarray(valid, bool)
    if not valid.any():
        raise ValueError("no valid frames to interpolate from")
    idx = np.arange(len(x))
    return np.stack([np.interp(idx, idx[valid], x[valid, c]) for c in range(x.shape[1])], 1)


def mpjpe_mm(pred, gt, ok):
    """Masked MPJPE in mm. pred, gt (..., 63) in metres; ok (...) weights. Mean over scored frames of the MEAN OVER JOINTS of the
    per-joint L2 distance. (np.linalg.norm over the 63 axis is NOT MPJPE: it is ~sqrt(21) times larger.)"""
    d = (np.asarray(pred, float) - np.asarray(gt, float)).reshape(*np.shape(pred)[:-1], 21, 3)
    err = np.linalg.norm(d, axis=-1).mean(-1)
    ok = np.asarray(ok, float)
    return float((err * ok).sum() / (ok.sum() + 1e-9) * 1000.0)


def observed_span(valid):
    """Boolean mask of the frames from the first to the last observed frame (inclusive); all False if none is observed.
    Frames outside it would have to be EXTRAPOLATED, which no method here does."""
    valid = np.asarray(valid, bool)
    span = np.zeros(len(valid), bool)
    if valid.any():
        idx = np.flatnonzero(valid)
        span[idx[0]:idx[-1] + 1] = True
    return span


def mask_outside_span(Y, valid):
    """Copy of Y (T, F) with NaN before the first and after the last observed frame: no frame is created by extrapolation."""
    Y = np.array(Y, float)
    Y[~observed_span(valid)] = np.nan
    return Y


def md5_short(text: str, n: int = 10) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:n]


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")     # unique per process: parallel shards must not share a temp file
    tmp.write_text(text)
    os.replace(tmp, path)


def cached(path, build_fn, meta):
    """Pickle cache with a metadata check and atomic writes. Only load pickles you created yourself."""
    path = Path(path)
    if path.exists():
        with open(path, "rb") as f:
            blob = pickle.load(f)
        if blob["meta"] == meta:
            return blob["data"]
    data = build_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"meta": meta, "data": data}, f, protocol=4)
    os.replace(tmp, path)
    return data