"""§6 Baseline 2 — Decoupled Cubic Hermite/SLERP + Savitzky-Golay.

NOTE: the current `make_window` produces a *linear* base trajectory, so this
baseline currently amounts to "Savitzky-Golay over the linear interp". When
the Phase-1 loader update lands (Cubic Hermite for wrist translation,
SLERP for wrist rotation, Hermite for wrist-local joints), replace the
`predict` body with the decoupled pipeline — the search space stays the same.

Hyperparameters (Optuna):
    window_length   Savgol window in frames (odd, > polyorder)
    polyorder       Savgol polynomial order
"""
import numpy as np
from scipy.signal import savgol_filter

from .base import Baseline


class HermiteSavgolBaseline(Baseline):
    name = "hermite_savgol"

    def __init__(self, window_length=11, polyorder=3):
        super().__init__(window_length=int(window_length), polyorder=int(polyorder))

    def _fix_spec(self, T):
        wl = int(self.params["window_length"])
        po = int(self.params["polyorder"])
        if wl % 2 == 0:
            wl += 1
        if wl > T:
            wl = T if T % 2 == 1 else T - 1
        if wl <= po:
            wl = po + 2 if po % 2 == 0 else po + 1
        if wl > T:
            return None
        return wl, po

    def predict(self, batch):
        base = batch["base"]
        squeeze = base.ndim == 2
        if squeeze:
            base = base[None]
        B, T, _ = base.shape

        spec = self._fix_spec(T)
        if spec is None:
            out = base.copy()
        else:
            wl, po = spec
            out = savgol_filter(base, window_length=wl, polyorder=po, axis=1)
        return out[0] if squeeze else out