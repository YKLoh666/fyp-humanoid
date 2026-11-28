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


def md5_short(text: str, n: int = 10) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:n]


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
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
