"""§6 Baseline 1 — Linear Interpolation + One-Euro Filter.

`make_window` already supplies the linear interpolation (`batch["base"]`), so
this baseline only applies a One-Euro filter per joint-coordinate.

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
        dx = (x[i] - x_hat) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * dx_hat
        cutoff = min_cutoff + beta * np.abs(dx_hat)
        a = _smoothing_factor(dt, cutoff)
        x_hat = a * x[i] + (1.0 - a) * x_hat
        out[i] = x_hat
    return out


class OneEuroBaseline(Baseline):
    name = "linear_1euro"

    def __init__(self, min_cutoff=1.0, beta=0.05, d_cutoff=1.0, dt=1.0 / 30.0):
        super().__init__(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff, dt=dt)

    def predict(self, batch):
        base = batch["base"]
        squeeze = base.ndim == 2
        if squeeze:
            base = base[None]

        B, T, J3 = base.shape
        # (B, T, 63) -> (B*63, T) -> filter -> back
        flat = base.reshape(B, T, -1).transpose(0, 2, 1).reshape(-1, T)   # (B*63, T)
        out_flat = np.empty_like(flat)
        for i in range(flat.shape[0]):
            out_flat[i] = one_euro(
                flat[i], self.params["dt"],
                self.params["min_cutoff"], self.params["beta"], self.params["d_cutoff"],
            )
        out = out_flat.reshape(B, J3, T).transpose(0, 2, 1)                # (B, T, 63)
        return out[0] if squeeze else out