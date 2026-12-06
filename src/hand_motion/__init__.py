"""Public RGB-video to hand-joint utility for downstream motion consumers."""

from hand_motion._core.config import MotionConfig

from .config import (
    CameraSettings,
    DetectionSettings,
    EstimatorSettings,
    ModelBundle,
    RefinementSettings,
    VideoSettings,
)
from .estimator import HandDetector, HandMotionEstimator
from .sequence import JointSequence

__all__ = [
    "CameraSettings",
    "DetectionSettings",
    "EstimatorSettings",
    "HandDetector",
    "HandMotionEstimator",
    "JointSequence",
    "ModelBundle",
    "MotionConfig",
    "RefinementSettings",
    "VideoSettings",
]
