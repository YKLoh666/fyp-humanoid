"""Settings for camera input, detection, and temporal refinement."""

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from hand_motion._core.config import MotionConfig
from hand_motion._core.demo.camera_track import CameraTrack


@dataclass(frozen=True)
class CameraSettings:
    """Camera calibration for the source video, before the library resizes frames."""

    intrinsics: Sequence[Sequence[float]] | None = None
    profile: Mapping | None = None
    track: CameraTrack | None = None
    sync_offset_s: float = 0.0
    horizontal_fov_degrees: float = 60.0

    def __post_init__(self):
        if not 10 <= self.horizontal_fov_degrees <= 150:
            raise ValueError("Horizontal field of view must be between 10 and 150 degrees")
        if sum(x is not None for x in (self.intrinsics, self.profile, self.track)) > 1:
            raise ValueError("Choose intrinsics, a camera profile or a camera tracker, not more than one")
        if not -1 <= self.sync_offset_s <= 1:
            raise ValueError("sync_offset_s must be between -1 and 1")


@dataclass(frozen=True)
class VideoSettings:
    duration_seconds: float = 10.0
    target_fps: int = 30
    max_dimension: int = 960

    def __post_init__(self):
        if not 2 <= self.duration_seconds <= 60:
            raise ValueError("Video duration must be between 2 and 60 seconds")
        if self.target_fps != 30:
            raise ValueError("The current refinement models require 30 Hz input")
        if self.max_dimension < 64:
            raise ValueError("Maximum image dimension must be at least 64 pixels")


@dataclass(frozen=True)
class DetectionSettings:
    confidence_threshold: float = 0.5
    model_dtype: str = "float32"

    def __post_init__(self):
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("Detection confidence must be between 0 and 1")
        if self.model_dtype not in ("float16", "float32", "bfloat16"):
            raise ValueError("model_dtype must be float16, float32, or bfloat16")


@dataclass(frozen=True)
class ModelBundle:
    """A frozen, compatible refinement model and its tuned parameters.

    Leave either path unset to use the project's local deployment artifact. A custom
    bundle must include both files, and the policy must contain the parameter file hash.
    """

    policy_path: Path | None = None
    parameters_path: Path | None = None

    def resolved(self) -> "ModelBundle":
        root = Path(os.environ.get("HAND_MOTION_MODEL_DIR", "work/study"))
        return ModelBundle(
            Path(self.policy_path) if self.policy_path is not None else root / "models/policy.json",
            Path(self.parameters_path)
            if self.parameters_path is not None
            else root / "tuning/parameters.json",
        )


@dataclass(frozen=True)
class RefinementSettings:
    """Choose one refinement method and, when needed, its frozen model bundle."""

    method: str = "refined"
    model_bundle: ModelBundle = field(default_factory=ModelBundle)
    motion: MotionConfig | None = None

    def __post_init__(self):
        aliases = {"stabilized": "structured_init", "calibrated": "const_rot_control"}
        if self.method in aliases:
            object.__setattr__(self, "method", aliases[self.method])
        supported = {
            "raw", "linear", "savgol", "one_euro", "shape", "articulation",
            "structured_init", "const_rot_control", "orientation_refined", "wrist_refined", "refined",
        }
        if self.method not in supported:
            raise ValueError(f"method must be one of {sorted(supported)}")


@dataclass(frozen=True)
class EstimatorSettings:
    """Top-level settings. Omitted stages use their documented defaults."""

    camera: CameraSettings = field(default_factory=CameraSettings)
    video: VideoSettings = field(default_factory=VideoSettings)
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    refinement: RefinementSettings = field(default_factory=RefinementSettings)

