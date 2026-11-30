"""Classical baselines, all operating on a Sample and returning (T,63) filled trajectories (camera frame, metres).
Frames before the first and after the last detection are NaN for every method (nothing is extrapolated).

  raw                      WiLoR output, gaps left as NaN (scored on observed frames only)
  hampel_linear            Hampel outlier gate on the wrist, then linear interpolation over gaps/outliers
  hampel_linear_savgol     the above + Savitzky-Golay smoothing
  kalman_rts               constant-velocity Kalman filter with an innovation gate + RTS smoother (offline)

All parameters are tuned on dev subjects only (see tune())."""
import itertools

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter

from .utils import interp_linear, mask_outside_span


# ------------------------------------------------------------------ building blocks
def hampel_flags(P, valid, win=15, k=3.0, floor=0.02):
    """Frames whose wrist deviates from a rolling median by more than floor + k * 1.4826 * rolling MAD.
    P (T,63) with NaN at invalid frames; returns a bool mask (only valid frames can be flagged)."""
    w = interp_linear(np.nan_to_num(P[:, :3]), valid)
    med = median_filter(w, size=(win, 1), mode="nearest")
    dev = np.linalg.norm(w - med, axis=1)
    mad = median_filter(dev, size=win, mode="nearest")
    return valid & (dev > floor + k * 1.4826 * mad)


def savgol_smooth(Y, window=9, poly=2):
    n = len(Y)
    w = min(window, n if n % 2 else n - 1)
    if w <= poly or w < 3:
        return Y
    return savgol_filter(Y, w, poly, axis=0, mode="interp")


def kalman_rts(y, obs, q=1e-5, r=1e-4, gate=4.0, max_rej=5):
    """Constant-velocity Kalman filter + RTS smoother, shared across the C channels (identical dynamics and
    observation pattern, so one 2x2 covariance serves all of them; it is kept as three floats for speed).
      q: process noise on acceleration (m^2/frame^4);  r: measurement noise (m^2)
      gate: skip the update when the wrist innovation exceeds `gate` std (frame-level outlier rejection);
            after `max_rej` consecutive rejections the measurement is accepted again (track re-acquisition)
    y (T,C) metres, obs (T,) bool. Returns (T,C): smoothed, with gaps filled by the model."""
    T, C = y.shape
    first = int(np.flatnonzero(obs)[0])
    x0, x1 = y[first].astype(float).copy(), np.zeros(C)           # position, velocity per channel
    p00, p01, p11 = 1.0, 0.0, 1.0                                 # shared covariance [[p00, p01], [p01, p11]]
    xp0, xp1, xf0, xf1 = (np.empty((T, C)) for _ in range(4))
    Pp, Pf = np.empty((T, 3)), np.empty((T, 3))
    q00, q01, q11 = 0.25 * q, 0.5 * q, q
    rej = 0
    for t in range(T):
        if t > 0:                                                 # predict: x <- F x,  P <- F P F^T + Q
            x0 = x0 + x1
            p00, p01, p11 = p00 + 2 * p01 + p11 + q00, p01 + p11 + q01, p11 + q11
        xp0[t], xp1[t], Pp[t] = x0, x1, (p00, p01, p11)
        if obs[t]:
            S = p00 + r
            nu = y[t] - x0
            if gate and t > first and rej < max_rej and (nu[:3] @ nu[:3]) / 3.0 / S > gate * gate:
                rej += 1
            else:
                rej = 0
                k0, k1 = p00 / S, p01 / S
                x0, x1 = x0 + nu * k0, x1 + nu * k1
                p00, p01, p11 = p00 - k0 * p00, p01 - k0 * p01, p11 - k1 * p01
        xf0[t], xf1[t], Pf[t] = x0, x1, (p00, p01, p11)
    out0, d0, d1 = np.empty((T, C)), None, None
    s0, s1 = xf0[-1], xf1[-1]
    out0[-1] = s0
    for t in range(T - 2, -1, -1):                                # RTS backward pass: Cg = Pf[t] F^T inv(Pp[t+1])
        a00, a01, a11 = Pf[t]
        b00, b01, b11 = Pp[t + 1]
        det = b00 * b11 - b01 * b01
        m00, m01, m10, m11 = a00 + a01, a01, a01 + a11, a11       # Pf F^T
        c00, c01 = (m00 * b11 - m01 * b01) / det, (-m00 * b01 + m01 * b00) / det
        c10, c11 = (m10 * b11 - m11 * b01) / det, (-m10 * b01 + m11 * b00) / det
        e0, e1 = s0 - xp0[t + 1], s1 - xp1[t + 1]
        s0, s1 = xf0[t] + e0 * c00 + e1 * c01, xf1[t] + e0 * c10 + e1 * c11
        out0[t] = s0
    return out0


# ------------------------------------------------------------------ methods on Samples
def m_raw(s):
    return s.P.copy()


def _hampel_filled(s, win, k, floor):
    keep = s.valid & ~hampel_flags(s.P, s.valid, win, k, floor)
    if not keep.any():
        keep = s.valid
    return interp_linear(np.nan_to_num(s.P), keep)


# Every filled method returns NaN before the first and after the last detection: no method creates frames by extrapolation.
def m_hampel_linear(s, win=15, k=3.0, floor=0.02):
    return mask_outside_span(_hampel_filled(s, win, k, floor), s.valid)


def m_hampel_linear_savgol(s, win=15, k=3.0, floor=0.02, sg_window=9, sg_poly=2):
    return mask_outside_span(savgol_smooth(_hampel_filled(s, win, k, floor), sg_window, sg_poly), s.valid)


def m_kalman_rts(s, q=1e-5, r=1e-4, gate=4.0):
    return mask_outside_span(kalman_rts(np.nan_to_num(s.P), s.valid, q, r, gate), s.valid)


METHODS = {"raw": m_raw, "hampel_linear": m_hampel_linear,
           "hampel_linear_savgol": m_hampel_linear_savgol, "kalman_rts": m_kalman_rts}

GRIDS = {
    "raw": {},
    "hampel_linear": dict(win=[9, 15, 21], k=[3.0, 5.0], floor=[0.02, 0.04]),
    "hampel_linear_savgol": dict(win=[15], k=[3.0, 5.0], floor=[0.02, 0.04],
                                 sg_window=[5, 9, 15, 25], sg_poly=[2, 3]),
    "kalman_rts": dict(q=[1e-7, 1e-6, 1e-5, 1e-4], r=[1e-5, 1e-4, 1e-3], gate=[3.0, 4.5, 6.0]),
}


def tune(samples, name, grid=None, objective=None, log=print):
    """Grid search on the given (dev) samples. objective(samples, outputs) -> float, lower is better;
    defaults to the mean per-sequence MPJPE (cm) over all scored frames (observed, outlier and gap)."""
    from .evaluate import scored_mpjpe
    grid = GRIDS[name] if grid is None else grid
    fn = METHODS[name]
    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*grid.values())] or [{}]
    if objective is None:
        objective = lambda ss, outs: float(np.nanmean([scored_mpjpe(s, y) for s, y in zip(ss, outs)]))
    results = []
    for params in combos:
        outs = [fn(s, **params) for s in samples]
        results.append((objective(samples, outs), params))
    results.sort(key=lambda t: t[0])
    log(f"[tune] {name}: {len(combos)} combos; best {results[0][0]:.3f} with {results[0][1]}")
    for k in keys:                                      # an optimum on the grid boundary means the grid is too narrow
        vals = sorted(set(grid[k]))
        if len(vals) > 1 and results[0][1][k] in (vals[0], vals[-1]):
            log(f"[tune] WARNING {name}: best {k}={results[0][1][k]} is at the edge of its grid {vals}; "
                f"extend the grid in baselines.GRIDS before trusting this baseline")
    return results[0][1], results