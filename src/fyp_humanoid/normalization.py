from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .core import WRIST, palm_axes
from .detection import HandDetection, WiLoRDetection

if TYPE_CHECKING:
    from .sequence import HandSequence


# --------------------------------------------------------------------------- normalizers
class HandNormalizer(ABC):
    """HandDetection -> kp_local (21,3) in the interface frame. Subclasses choose the route."""

    def fit(self, seq: HandSequence) -> HandNormalizer:
        return self

    @abstractmethod
    def transform(self, det: HandDetection) -> np.ndarray: ...

    def state(self) -> dict:
        """JSON-serialisable fitted state, recorded in meta.json for auditing."""
        return {}

    def transform_sequence(self, seq: HandSequence) -> dict[str, np.ndarray]:
        """{side: (T,21,3)}, NaN where the hand was not detected."""
        return {side: seq.stack(side, self.transform, (21, 3)) for side in seq.sides_present()}


class PalmFrameNormalizer(HandNormalizer):
    """Needs only keypoints (works for any backend): build the palm frame every frame.
    kp_local = (J - J[0]) @ palm_axes(J - J[0])"""

    def transform(self, det):
        P = det.kp.astype(np.float64) - det.kp[WRIST]
        return P @ palm_axes(P)


class WiLoRNormalizer(HandNormalizer):
    """Uses WiLoR's own wrist rotation: kp_local = R_go^-1 (J - J[0]) @ R0[side].
    R0 is a constant per hand estimated once in fit(). Needs WiLoRDetection."""

    def __init__(self):
        self.R0: dict[str, np.ndarray] = {}

    @staticmethod
    def to_canonical(det: WiLoRDetection) -> np.ndarray:
        """Wrist-centre, then undo global_orient. Result is in MANO's own axes."""
        rel = det.kp.astype(np.float64) - det.kp[WRIST]
        return Rot.from_rotvec(np.asarray(det.global_orient).reshape(3)).inv().apply(rel)

    def fit(self, seq):
        """Fit the canonical axes for each hand side. Returns self for chaining."""
        for side in seq.sides_present():
            Rs = [palm_axes(self.to_canonical(f[side])) for f in seq.frames if side in f]
            self.R0[side] = Rot.from_matrix(np.array(Rs)).mean().as_matrix()   # always det +1
        return self

    def state(self):
        """JSON-serialisable fitted state, recorded in meta.json for auditing."""
        return {"R0": {side: R.tolist() for side, R in self.R0.items()}}

    def transform(self, det):
        """Transform a WiLoRDetection to kp_local in the canonical frame."""
        if det.side not in self.R0:
            raise RuntimeError(f"call fit() first (no R0 for {det.side})")
        return self.to_canonical(det) @ self.R0[det.side]
