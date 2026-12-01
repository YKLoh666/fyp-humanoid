"""§6 Baseline 1 — Linear Interpolation + One-Euro Filter.

`make_window` already supplies the linear interpolation (`batch["base"]`), so
this baseline only applies a One-Euro filter per joint-coordinate.

The sequences are processed OFFLINE, so by default (`bidirectional=True`) the filter is run forward and backward in time
and the two passes are averaged; this cancels the lag of the causal filter, which would otherwise be a strawman against a
bidirectional refiner. `bidirectional=False` gives the plain causal One-Euro.

Hyperparameters (Optuna):
    min_cutoff   (Hz)   — low = smoother, high = more responsive
    beta         (-)    — velocity coupling; 0 = plain low-pass
    d_cutoff     (Hz)   — derivative cutoff

Reference: Casiez, Roussel & Vogel (CHI 2012).
"""
import numpy as np

from .base import Baseline


def _smoothing_factor(t_e, cutoff):
    r = 2.0 * np.pi * cutoff * t_e
    return r / (r + 1.0)


def one_euro(x, dt, min_cutoff, beta, d_cutoff):
    """x: (T,) or (T, D). Returns filtered copy, same shape."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        return one_euro(x[:, None], dt, min_cutoff, beta, d_cutoff)[:, 0]
    T, D = x.shape
    if T == 0:
        return x.copy()

    out = np.empty_like(x)
    x_hat = x[0].copy()
    dx_hat = np.zeros(D)
    out[0] = x_hat
    a_d = _smoothing_factor(dt, d_cutoff)

    for i in range(1, T):
        dx = (x[i] - x[i - 1]) / dt                       # Casiez et al.: derivative of the RAW signal
        dx_hat = a_d * dx + (1.0 - a_d) * dx_hat
        cutoff = min_cutoff + beta * np.abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = a * x[i] + (1.0 - a) * x_hat
        out[i] = x_hat
    return out


class OneEuroBaseline(Baseline):
    name = "linear_1euro"

    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0, dt=1.0 / 30.0, bidirectional=True):
        super().__init__(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff, dt=dt, bidirectional=bool(bidirectional))

    def predict(self, batch):
        base = batch["base"]
        squeeze = base.ndim == 2
        if squeeze:
            base = base[None]

        B, T, J3 = base.shape
        # (B, T, 63) -> (T, B*63): one vectorised pass over all series (a per-series Python loop is ~100x slower)
        flat = base.transpose(1, 0, 2).reshape(T, B * J3)
        p = self.params
        out = one_euro(flat, p["dt"], p["min_cutoff"], p["beta"], p["d_cutoff"])
        if p.get("bidirectional", True):
            back = one_euro(flat[::-1], p["dt"], p["min_cutoff"], p["beta"], p["d_cutoff"])[::-1]
            out = 0.5 * (out + back)
        out = out.reshape(T, B, J3).transpose(1, 0, 2)                  # (B, T, 63)
        return out[0] if squeeze else out