"""Typed result returned to trajectory consumers."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class JointSequence:
    """Two-hand OpenPose-21 trajectory in metres and camera coordinates."""

    joints_camera: np.ndarray  # (frames, left/right, 21 joints, xyz)
    timestamps: np.ndarray
    frame_indices: np.ndarray
    valid: np.ndarray
    available: np.ndarray
    confidence: np.ndarray
    metadata: dict

    @property
    def wrist_camera(self) -> np.ndarray:
        return self.joints_camera[:, :, 0]

    @property
    def joint_order(self) -> str:
        return "openpose21"

    @property
    def hand_order(self) -> tuple[str, str]:
        return ("left", "right")

    @property
    def coordinates(self) -> str:
        return "camera"

    @property
    def unit(self) -> str:
        return "metre"

    def save(self, path: str | Path) -> Path:
        """Save a portable compressed NPZ that downstream code can load without pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez_compressed(
                stream,
                joints_camera=self.joints_camera,
                wrist_camera=self.wrist_camera,
                timestamps=self.timestamps,
                frame_indices=self.frame_indices,
                valid=self.valid,
                available=self.available,
                confidence=self.confidence,
                meta=json.dumps(self.metadata),
            )
        return path

