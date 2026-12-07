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
from hand_motion._core.demo.camera_track import CameraTrack, load_camera_track

__all__ = [
    "CameraSettings",
    "CameraTrack",
    "DetectionSettings",
    "EstimatorSettings",
    "HandDetector",
    "HandMotionEstimator",
    "JointSequence",
    "load_camera_track",
    "ModelBundle",
    "MotionConfig",
    "RefinementSettings",
    "VideoSettings",
]
