"""data.py
Samples and windows for the refiner. Everything here is numpy (+ scipy for SLERP).

A Sample is one hand of one sequence. Inputs never use GT; GT appears only in `G` / `loss_ok` (targets, scoring).
Positions are camera-frame metres, flattened to (T, 63) = 21 joints x 3."""
import json
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from tqdm.auto import tqdm

from .constants import BONE_PARENTS, IMG_H, IMG_W, SIDES
from .geometry import estimate_wrist_rotation_from_joints
from .utils import cached, interp_linear, observed_span, runs

AUX_DIM = 7          # [observed, conf, box cx, box cy, box w, crop angle, n candidates]
MIN_VALID = 50       # sequence QA: hands detected in fewer frames are excluded (no GT used)
MAX_DEPTH_M = np.inf  # optional plausibility gate on the wrist depth (m); OFF by default so 'raw' is untouched WiLoR output.
                      # Pass max_depth=1.5 to test it as an ablation (egocentric hands are within arm's reach).
BATCH_KEYS = ("x", "base", "base_hs", "gt", "ok")   # arrays stacked into a validation batch (base_hs: B2's Hermite/SLERP prior)
TRAIN_KEYS = ("x", "base", "gt", "ok")              # training batches skip base_hs (only B2 uses it, and it costs time per window)
VIS_FRAC = 0.5       # mined per-joint mask -> frame-level: a frame counts as visible if at least this fraction of joints is
NEAR_MARGIN = 0.1    # a GT wrist within 10% of the image border still counts as "in or near view"


@dataclass
class Sample:
    P: np.ndarray        # (T,63) raw WiLoR joints (NaN where not detected)
    valid: np.ndarray    # (T,) detected
    aux: np.ndarray      # (T,AUX_DIM)
    G: np.ndarray        # (T,63) GT (NaN where unavailable)
    loss_ok: np.ndarray  # (T,) GT finite, GT wrist in/near view, and between the first and last detection: scored/trained
                         # (frames before the first / after the last detection would need extrapolation, so are never scored)
    subject: str
    seq: str
    side: str
    split: str = ""
    vis: np.ndarray = None   # (T,) bool, frame-level mined visibility (§5 raycast + out-of-frame masks); None if not stored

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


def bone_lengths(J):
    """J (..., 21, 3) -> (..., 21) length of the bone from each joint to its parent (entry 0, the wrist, is 0)."""
    out = np.zeros(J.shape[:-1])
    for j in range(1, 21):
        out[..., j] = np.linalg.norm(J[..., j, :] - J[..., BONE_PARENTS[j], :], axis=-1)
    return out


def bone_template(seq_dir, splits=("train",)):
    """§2 canonical skeleton: mean bone length (21,) of the GT hands of `splits` (train only, so no val/test leakage). Cached next to the sequences."""
    paths = [p for p in sorted(seq_dir.glob("s*/*.npz"))]

    def build():
        acc, n = np.zeros(21), 0
        for p in paths:
            d = load_sequence(p)
            if d["meta"]["split"] not in splits:
                continue
            for side in SIDES:
                G = d[f"{side}_gt_cam"]
                G = G[np.isfinite(G[:, 0, 0])]
                if len(G):
                    acc += bone_lengths(G).sum(0)
                    n += len(G)
        if n == 0:
            raise RuntimeError(f"bone_template: no GT frames in splits {splits}")
        return acc / n
    return cached(seq_dir / "_bone_template.pkl", build, dict(files=[p.name for p in paths], splits=list(splits)))


def canonicalise_bones(J, template):
    """J (T, 63) or (T, 21, 3) -> same shape, every bone rescaled to its template length. Bone DIRECTIONS (so joint angles) and the
    wrist position are unchanged; NaN frames stay NaN."""
    J3 = np.asarray(J, float).reshape(len(J), 21, 3)
    out = np.empty_like(J3)
    out[:, 0] = J3[:, 0]
    for j in range(1, 21):
        p = BONE_PARENTS[j]
        v = J3[:, j] - J3[:, p]
        out[:, j] = out[:, p] + v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9, None) * template[j]
    return out.reshape(np.shape(J))


def _det_field(d, side, name):
    """Detector field of one hand. Schema v3 stores them as `{side}_pred_{name}` (build.py); older files as `{side}_{name}`."""
    for k in (f"{side}_pred_{name}", f"{side}_{name}"):
        if k in d:
            return d[k]
    raise KeyError(f"{side}_pred_{name}")


def make_sample(d, side, min_valid=MIN_VALID, max_depth=MAX_DEPTH_M, template=None, mirror_left=False):
    """One hand-sequence dict (from load_sequence) -> Sample, or None if it fails the QA rule.
    Optional: detections with wrist depth > max_depth are dropped (set NaN, valid=False, features zeroed) before the QA count;
    off by default."""
    P3 = d[f"{side}_pred_cam"]
    n = len(P3)
    with np.errstate(invalid="ignore"):
        too_far = P3[:, 0, 2] > max_depth
    if too_far.any():
        P3 = P3.copy()
        P3[too_far] = np.nan
    valid = np.isfinite(P3[:, 0, 0])
    if valid.sum() < min_valid:
        return None
    box = np.nan_to_num(_det_field(d, side, "box"))
    aux = np.stack([valid.astype(float),
                    np.nan_to_num(_det_field(d, side, "conf")),
                    (box[:, 0] + box[:, 2]) / 2 / IMG_W, (box[:, 1] + box[:, 3]) / 2 / IMG_H,
                    (box[:, 2] - box[:, 0]) / IMG_W,
                    np.nan_to_num(_det_field(d, side, "crop_angle")) / 30.0,
                    np.nan_to_num(_det_field(d, side, "n_cands")) / 3.0], 1) * valid[:, None]   # undetected/rejected frames: all zeros
    G3 = d[f"{side}_gt_cam"]
    w = G3[:, 0]
    z = np.where(w[:, 2] > 0, w[:, 2], 1.0)
    uv = (w @ d["K"].T)[:, :2] / z[:, None]
    near = ((uv[:, 0] > -NEAR_MARGIN * IMG_W) & (uv[:, 0] < (1 + NEAR_MARGIN) * IMG_W)
            & (uv[:, 1] > -NEAR_MARGIN * IMG_H) & (uv[:, 1] < (1 + NEAR_MARGIN) * IMG_H) & (w[:, 2] > 0))
    gfin = np.isfinite(G3[:, 0, 0])
    loss_ok = gfin & near & observed_span(valid)       # decided on the original (un-mirrored) geometry
    vis = None
    if f"{side}_vis_mask" in d:
        vis = np.asarray(d[f"{side}_vis_mask"]).reshape(n, 21).mean(1) >= VIS_FRAC
    if mirror_left and side == "left":                 # §2.1: left hands -> right-hand convention (x <- -x)
        P3, G3 = P3.copy(), G3.copy()
        P3[..., 0] *= -1
        G3[..., 0] *= -1
        aux[:, 2] = np.where(valid, 1.0 - aux[:, 2], 0.0)       # box centre x mirrored too
    if template is not None:                           # §2.2: one canonical skeleton for every subject (inputs and targets)
        P3, G3 = canonicalise_bones(P3, template), canonicalise_bones(G3, template)
    return Sample(P=P3.reshape(n, 63), valid=valid, aux=aux, G=G3.reshape(n, 63), loss_ok=loss_ok,
                  subject=d["meta"]["subject"], seq=d["meta"]["seq"], side=side, split=d["meta"]["split"], vis=vis)


def load_samples(seq_dir, splits=("train", "val"), min_valid=MIN_VALID, verbose=True, max_depth=MAX_DEPTH_M, canonical=False):
    """All usable hand-sequences whose frozen split is in `splits`.
    canonical=True applies the §2 pre-processing: left hands mirrored to right-hand convention and every hand projected onto the
    train-set mean bone lengths (GT and detections alike). Use the same setting for train, val and test."""
    out, dropped = [], []
    template = bone_template(seq_dir) if canonical else None
    paths = sorted(seq_dir.glob("s*/*.npz"))
    for p in tqdm(paths, desc="load", disable=not verbose):
        d = load_sequence(p)
        if d["meta"]["split"] not in splits:
            continue
        for side in SIDES:
            s = make_sample(d, side, min_valid, max_depth, template, mirror_left=canonical)
            (out if s is not None else dropped).append(s if s is not None else f"{d['meta']['subject']}/{d['meta']['seq']}/{side}")
    if verbose:
        print(f"{len(out)} hand-sequences loaded from splits {splits}; {len(dropped)} dropped by QA (< {min_valid} detected frames)")
    return out


def _tangents(t_key, Y_key):
    """Per-frame tangent (K, F) at each keyframe: Catmull-Rom finite difference between the two neighbouring keyframes (non-uniform
    spacing), one-sided at the two ends. At a gap edge the neighbour on the far side is across the gap, so the tangent is close to
    the chord slope and the spline does not run away over long gaps. (Fitting the true local velocity there was tried: with
    detector noise it is amplified by the gap length and was far worse than linear interpolation.)"""
    dt = np.diff(t_key).astype(float)
    slope = np.diff(Y_key, axis=0) / dt[:, None]
    m = np.empty_like(Y_key)
    m[0], m[-1] = slope[0], slope[-1]
    if len(t_key) > 2:
        m[1:-1] = (Y_key[2:] - Y_key[:-2]) / (t_key[2:] - t_key[:-2])[:, None]
    return m


def _hermite(t_key, Y_key, t):
    """Cubic Hermite spline through keyframes (t_key (K,) int frame indices, Y_key (K, F)), evaluated at the frames t = arange(T).
    Tangents: see `_tangents`. Passes exactly through every keyframe; outside [t_key[0], t_key[-1]] the end value is held."""
    K = len(t_key)
    if K == 1:
        return np.tile(Y_key[0], (len(t), 1))
    t_key = np.asarray(t_key)
    dt = np.diff(t_key).astype(float)
    m = _tangents(t_key, Y_key)
    tc = np.clip(np.asarray(t, float), t_key[0], t_key[-1])
    i = np.clip(np.searchsorted(t_key, tc, side="right") - 1, 0, K - 2)
    h = dt[i][:, None]
    u = ((tc - t_key[i]) / dt[i])[:, None]
    u2, u3 = u * u, u * u * u
    return ((2 * u3 - 3 * u2 + 1) * Y_key[i] + (u3 - 2 * u2 + u) * h * m[i]
            + (-2 * u3 + 3 * u2) * Y_key[i + 1] + (u3 - u2) * h * m[i + 1])


def interp_hermite_slerp(P, valid):
    """Decoupled gap filling of P (T, 63) across the frames where `valid` (Baseline-2 prior; the linear one is `interp_linear`).
      wrist translation  -> cubic Hermite
      wrist rotation     -> SLERP (frame built from the joints: wrist -> middle MCP / index MCP, as in geometry.py)
      wrist-local joints -> cubic Hermite (joints expressed in that wrist frame, so a rotating hand is not 'shrunk' by
                            interpolating world coordinates)
    Recomposed as J = R(t) L(t) + w(t). Observed frames are reproduced exactly; edge values are held, like `interp_linear`."""
    P = np.asarray(P, float)
    valid = np.asarray(valid, bool)
    if not valid.any():
        raise ValueError("no valid frames to interpolate from")
    T = len(P)
    t = np.arange(T)
    k = np.flatnonzero(valid)
    Jk = P[k].reshape(len(k), 21, 3)
    Rk = estimate_wrist_rotation_from_joints(Jk)                      # (K,3,3), columns = basis vectors
    wk = Jk[:, 0]
    Lk = np.einsum("kab,kna->knb", Rk, Jk - wk[:, None])              # R^T (J - w): wrist-local joints
    w = _hermite(k, wk, t)
    L = _hermite(k, Lk.reshape(len(k), 63), t).reshape(T, 21, 3)
    if len(k) == 1:
        R = np.tile(Rk[0], (T, 1, 1))
    else:
        R = Slerp(k, Rotation.from_matrix(Rk))(np.clip(t, k[0], k[-1])).as_matrix()
    return (np.einsum("tab,tnb->tna", R, L) + w[:, None]).reshape(T, 63)


def make_window(s, a, T, rng=None, gap_len=(1, 30), n_gaps=2, outlier_p=0.0, noise_mm=None, outlier_len=(2, 6), with_hs=True):
    """T frames starting at a (edge-padded past the end). With `rng`, adds synthetic gaps and an outlier run to the
    INPUT only; targets stay clean. Returns numpy arrays; positions are centred on the window's wrist mean.
    Two interpolated priors of the same corrupted input are returned:
      base     linear interpolation       -> B1 (1-Euro), the refiners' input / anchor
      base_hs  Hermite (wrist translation + wrist-local joints) / SLERP (wrist rotation) -> B2 (Savitzky-Golay)"""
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
            g = min(int(rng.integers(gap_len[0], gap_len[1] + 1)), max(1, T - 2))
            st = int(rng.integers(1, T - g))          # interior: at least one frame before and after the gap
            valid[st:st + g] = False
        if not valid.any() and orig.any():
            valid[np.flatnonzero(orig)[0]] = True
        if noise_mm is not None:                      # §5: Gaussian noise, sigma ~ U(noise_mm) mm, on the visible joints
            sig = rng.uniform(noise_mm[0], noise_mm[1]) / 1000.0
            P[valid] += rng.normal(scale=sig, size=(int(valid.sum()), P.shape[1]))
        if outlier_p > 0 and rng.random() < outlier_p:
            L = int(rng.integers(outlier_len[0], outlier_len[1] + 1))
            st = int(rng.integers(0, max(1, T - L)))
            d = rng.normal(size=3)
            d = d / np.linalg.norm(d) * rng.uniform(0.05, 0.15)
            m = valid.copy(); m[:st] = False; m[st + L:] = False
            P[m] += np.tile(d, 21)
    if valid.any():
        base = interp_linear(np.nan_to_num(P), valid)
        base_hs = interp_hermite_slerp(np.nan_to_num(P), valid) if with_hs else base
    else:
        base = np.tile(np.nanmean(s.P, axis=0), (T, 1))
        base_hs = base
    aux[:, 0] = valid
    aux[~valid, 1:] = 0.0      # a missing frame carries no detection features, exactly like a real undetected frame
                               # (otherwise a synthetic gap would still show the hidden frame's box/confidence)
    cen = np.tile(base[:, :3].mean(0), 21)
    span = observed_span(valid)       # frames between the window's first and last observed frame; outside it a model would
                                      # have to extrapolate from one side only, so those frames are neither trained on nor used
    return dict(x=np.concatenate([base - cen, aux], 1).astype(np.float32),
                base=(base - cen).astype(np.float32),
                base_hs=(base_hs - cen).astype(np.float32),
                gt=np.nan_to_num(s.G[idx] - cen).astype(np.float32),
                ok=(s.loss_ok[idx] & ~pad & span).astype(np.float32),
                cen=cen, valid=valid, span=span)


def gt_pretrain_samples(samples, mined=False, mined_len=(5, 60)):
    """Data for masked-GT pretraining: the same hands, but the 'detections' are the ground truth itself.
    A frame counts as detected where the GT wrist is in/near view (loss_ok); elsewhere it is missing, like a real
    out-of-view gap. GT has no detector features (confidence, box, ...), so those stay zero; only the valid flag is set.
    Windows from these samples then get synthetic gaps from make_window as usual, which is the 'masking'.
    mined=True also hides the frames the §5 visibility mining marks as occluded (object / contralateral-hand raycast + out of frame;
    runs of `mined_len` frames), while keeping them as scored targets: these are real occlusion gaps with GT underneath."""
    out = []
    for s in samples:
        v = s.loss_ok.copy()
        if v.sum() < MIN_VALID:
            continue
        hide = np.zeros(len(s), bool)
        if mined and s.vis is not None:
            for a, b in runs(~s.vis):
                if mined_len[0] <= b - a <= mined_len[1]:
                    hide[a:b] = True
        vin = v & ~hide
        if vin.sum() < MIN_VALID:
            continue
        aux = np.zeros_like(s.aux)
        aux[:, 0] = vin
        out.append(replace(s, P=np.where(vin[:, None], s.G, np.nan), valid=vin, aux=aux, loss_ok=v & observed_span(vin)))
    return out


def window_starts(n, T, stride):
    """Start indices covering [0, n) with the given stride; the last window is aligned to the end."""
    if n <= T:
        return [0]
    starts = list(range(0, n - T + 1, stride))
    if starts[-1] + T < n:
        starts.append(n - T)
    return starts


def sample_batch(samples, T, B, rng, tc):
    """Random training windows, sequences drawn proportionally to length. Synthetic gaps/outliers are added to the input only
    if tc.synthetic; otherwise the windows are the real WiLoR detections as they are."""
    lens = np.array([len(s) for s in samples], float)
    p = lens / lens.sum()
    ws = []
    for _ in range(B):
        s = samples[int(rng.choice(len(samples), p=p))]
        a = int(rng.integers(0, max(1, len(s) - T + 1)))
        ws.append(make_window(s, a, T, rng if tc.synthetic else None, tc.gap_len, tc.n_gaps, tc.outlier_p,
                              tc.noise_mm, tc.outlier_len, with_hs=False))
    return {k: np.stack([w[k] for w in ws]) for k in TRAIN_KEYS}


def make_val_set(samples, T, stride, tc, seed=123, with_meta=False):
    """Fixed validation windows (with fixed synthetic corruption if tc.synthetic), so early stopping is stable.
    with_meta=True adds "sid" (index into `samples`) and "t0" (first frame) to the batch, for sequence-level statistics."""
    ws, sid, t0 = [], [], []
    for i, s in enumerate(samples):
        for a in window_starts(len(s), T, stride):
            ws.append(make_window(s, a, T, np.random.default_rng([seed, i, a]) if tc.synthetic else None,
                                  tc.gap_len, tc.n_gaps, tc.outlier_p, tc.noise_mm, tc.outlier_len))
            sid.append(i); t0.append(a)
    out = {k: np.stack([w[k] for w in ws]) for k in BATCH_KEYS}
    if with_meta:
        out["sid"], out["t0"] = np.asarray(sid), np.asarray(t0)
    return out