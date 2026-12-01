"""§6 Baseline 2 — Decoupled Cubic Hermite/SLERP + Savitzky-Golay.

The decoupled gap filling (Cubic Hermite for wrist translation, SLERP for wrist
rotation, Hermite for wrist-local joints) is done by `data.interp_hermite_slerp`
and delivered by `make_window` as `batch["base_hs"]`; this baseline smooths that
trajectory with Savitzky-Golay. (`batch["base"]` stays linear, for B1 and the
refiners.) The search space is unchanged.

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
        base = batch["base_hs"] if "base_hs" in batch else batch["base"]   # fall back for old batches without it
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