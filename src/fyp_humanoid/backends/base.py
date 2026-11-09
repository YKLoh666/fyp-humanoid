from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

from ..detection import HandDetection

if TYPE_CHECKING:
    from ..normalization import HandNormalizer


# --------------------------------------------------------------------------- backends
class HandBackend(ABC):
    """Anything that turns one RGB frame into hand detections."""
    name = "base"

    @abstractmethod
    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        """All hands found in the frame, no filtering by side."""

    @abstractmethod
    def default_normalizer(self) -> HandNormalizer:
        """The natural way to put this backend's keypoints into the interface frame."""

    def start(self, fps: float, size: tuple[int, int]):
        """Called once before the first frame of a video. Stateful backends (trackers) reset here."""

    def finish(self):
        """Called once after the last frame. Release resources here."""

    def params(self) -> dict:
        """Settings worth recording next to the results (thresholds etc.)."""
        return {}

    def predict(self, frame_rgb: np.ndarray) -> dict[str, HandDetection]:
        """Best detection per side, so a second same-side hit can't overwrite the first."""
        best: dict[str, HandDetection] = {}
        for d in self.detect(frame_rgb):
            if d.side not in best or d.det_conf > best[d.side].det_conf:
                best[d.side] = d
        return best
