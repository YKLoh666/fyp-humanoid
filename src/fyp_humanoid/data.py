"""Samples and windows for the refiner. Everything here is numpy-only.

A Sample is one hand of one sequence. Inputs never use GT; GT appears only in `G` / `loss_ok` (targets, scoring).
Positions are camera-frame metres, flattened to (T, 63) = 21 joints x 3."""
import json
from dataclasses import dataclass

import numpy as np
from tqdm.auto import tqdm

from .constants import IMG_H, IMG_W, SIDES
from .utils import interp_linear

AUX_DIM = 7          # [observed, conf, box cx, box cy, box w, crop angle, n candidates]
MIN_VALID = 50       # sequence QA: hands detected in fewer frames are excluded (no GT used)
NEAR_MARGIN = 0.1    # a GT wrist within 10% of the image border still counts as "in or near view"


@dataclass
class Sample:
    P: np.ndarray        # (T,63) raw WiLoR joints (NaN where not detected)
    valid: np.ndarray    # (T,) detected
    aux: np.ndarray      # (T,AUX_DIM)
    G: np.ndarray        # (T,63) GT (NaN where unavailable)
    loss_ok: np.ndarray  # (T,) GT finite and (detected or in/near view): the frames that are scored/trained
    subject: str
    seq: str
    side: str
    split: str = ""

    def __len__(self):
        return len(self.valid)

    @property
    def seq_id(self):
        return f"{self.subject}/{self.seq}"

    @property
    def key(self):
        return f"{self.subject}/{self.seq}/{self.side}"


def load_sequence(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files if k != "meta"}
        d["meta"] = json.loads(str(z["meta"]))
    return d


def make_sample(d, side, min_valid=MIN_VALID):
    """One hand-sequence dict (from load_sequence) -> Sample, or None if it fails the QA rule."""
    P3 = d[f"{side}_pred_cam"]
    n = len(P3)
    valid = np.isfinite(P3[:, 0, 0])
    if valid.sum() < min_valid:
        return None
    box = np.nan_to_num(d[f"{side}_box"])
    aux = np.stack([valid.astype(float),
                    np.nan_to_num(d[f"{side}_conf"]),
                    (box[:, 0] + box[:, 2]) / 2 / IMG_W, (box[:, 1] + box[:, 3]) / 2 / IMG_H,
                    (box[:, 2] - box[:, 0]) / IMG_W,
                    np.nan_to_num(d[f"{side}_crop_angle"]) / 30.0,
                    np.nan_to_num(d[f"{side}_n_cands"]) / 3.0], 1)
    G3 = d[f"{side}_gt_cam"]
    w = G3[:, 0]
    z = np.where(w[:, 2] > 0, w[:, 2], 1.0)
    uv = (w @ d["K"].T)[:, :2] / z[:, None]
    near = ((uv[:, 0] > -NEAR_MARGIN * IMG_W) & (uv[:, 0] < (1 + NEAR_MARGIN) * IMG_W)
            & (uv[:, 1] > -NEAR_MARGIN * IMG_H) & (uv[:, 1] < (1 + NEAR_MARGIN) * IMG_H) & (w[:, 2] > 0))
    gfin = np.isfinite(G3[:, 0, 0])
    return Sample(P=P3.reshape(n, 63), valid=valid, aux=aux, G=G3.reshape(n, 63), loss_ok=gfin & (valid | near),
                  subject=d["meta"]["subject"], seq=d["meta"]["seq"], side=side, split=d["meta"]["split"])


def load_samples(seq_dir, splits=("train", "val"), min_valid=MIN_VALID, verbose=True):
    """All usable hand-sequences whose frozen split is in `splits`."""
    out, dropped = [], []
    paths = sorted(seq_dir.glob("s*/*.npz"))
    for p in tqdm(paths, desc="load", disable=not verbose):
        d = load_sequence(p)
        if d["meta"]["split"] not in splits:
            continue
        for side in SIDES:
            s = make_sample(d, side, min_valid)
            (out if s is not None else dropped).append(s if s is not None else f"{d['meta']['subject']}/{d['meta']['seq']}/{side}")
    if verbose:
        print(f"{len(out)} hand-sequences loaded from splits {splits}; {len(dropped)} dropped by QA (< {min_valid} detected frames)")
    return out


def make_window(s, a, T, rng=None, gap_len=(1, 30), n_gaps=2, outlier_p=0.0):
    """T frames starting at a (edge-padded past the end). With `rng`, adds synthetic gaps and an outlier run to the
    INPUT only; targets stay clean. Returns numpy arrays; positions are centred on the window's wrist mean."""
    n = len(s)
    pos = np.arange(a, a + T)
    pad = pos >= n
    idx = np.minimum(pos, n - 1)
    valid = s.valid[idx] & ~pad
    P = s.P[idx].copy()
    aux = s.aux[idx].copy()
    if rng is not None:
        orig = valid.copy()
        for _ in range(int(rng.integers(0, n_gaps + 1))):
            g, st = int(rng.integers(gap_len[0], gap_len[1] + 1)), int(rng.integers(0, T))
            valid[st:st + g] = False
        if not valid.any() and orig.any():
            valid[np.flatnonzero(orig)[0]] = True
        if outlier_p > 0 and rng.random() < outlier_p:
            L = int(rng.integers(2, 7))
            st = int(rng.integers(0, max(1, T - L)))
            d = rng.normal(size=3)
            d = d / np.linalg.norm(d) * rng.uniform(0.05, 0.15)
            m = valid.copy(); m[:st] = False; m[st + L:] = False
            P[m] += np.tile(d, 21)
    if valid.any():
        base = interp_linear(np.nan_to_num(P), valid)
    else:
        base = np.tile(np.nanmean(s.P, axis=0), (T, 1))
    aux[:, 0] = valid
    cen = np.tile(base[:, :3].mean(0), 21)
    return dict(x=np.concatenate([base - cen, aux], 1).astype(np.float32),
                base=(base - cen).astype(np.float32),
                gt=np.nan_to_num(s.G[idx] - cen).astype(np.float32),
                ok=(s.loss_ok[idx] & ~pad).astype(np.float32),
                cen=cen, valid=valid)


def window_starts(n, T, stride):
    """Start indices covering [0, n) with the given stride; the last window is aligned to the end."""
    if n <= T:
        return [0]
    starts = list(range(0, n - T + 1, stride))
    if starts[-1] + T < n:
        starts.append(n - T)
    return starts


def sample_batch(samples, T, B, rng, tc):
    """Random training windows, sequences drawn proportionally to length."""
    lens = np.array([len(s) for s in samples], float)
    p = lens / lens.sum()
    ws = []
    for _ in range(B):
        s = samples[int(rng.choice(len(samples), p=p))]
        a = int(rng.integers(0, max(1, len(s) - T + 1)))
        ws.append(make_window(s, a, T, rng, tc.gap_len, tc.n_gaps, tc.outlier_p))
    return {k: np.stack([w[k] for w in ws]) for k in ("x", "base", "gt", "ok")}


def make_val_set(samples, T, stride, tc, seed=123):
    """Fixed validation windows with fixed synthetic corruption, so early stopping is stable."""
    ws = []
    for i, s in enumerate(samples):
        for a in window_starts(len(s), T, stride):
            ws.append(make_window(s, a, T, np.random.default_rng([seed, i, a]), tc.gap_len, tc.n_gaps, tc.outlier_p))
    return {k: np.stack([w[k] for w in ws]) for k in ("x", "base", "gt", "ok")}
