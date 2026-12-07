"""Typed result returned to trajectory consumers."""

import json
from dataclasses import dataclass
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
    joints_world: np.ndarray | None = None
    wrist_world: np.ndarray | None = None
    camera_to_world: np.ndarray | None = None
    camera_valid: np.ndarray | None = None
    valid_world: np.ndarray | None = None

    @property
    def has_world_frame(self) -> bool:
        return self.joints_world is not None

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
        arrays = {
            "joints_camera": self.joints_camera,
            "wrist_camera": self.wrist_camera,
            "timestamps": self.timestamps,
            "frame_indices": self.frame_indices,
            "valid": self.valid,
            "available": self.available,
            "confidence": self.confidence,
            "meta": json.dumps(self.metadata),
        }
        for key in ("joints_world", "wrist_world", "camera_to_world", "camera_valid", "valid_world"):
            value = getattr(self, key)
            if value is not None:
                arrays[key] = value
        with path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "JointSequence":
        """Load an archive written by :meth:`save`, including optional world fields."""
        with np.load(path, allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        return cls(
            joints_camera=arrays["joints_camera"], timestamps=arrays["timestamps"],
            frame_indices=arrays["frame_indices"], valid=arrays["valid"],
            available=arrays["available"], confidence=arrays["confidence"],
            metadata=json.loads(arrays["meta"].item()),
            **{key: arrays.get(key) for key in
               ("joints_world", "wrist_world", "camera_to_world", "camera_valid", "valid_world")},
        )

