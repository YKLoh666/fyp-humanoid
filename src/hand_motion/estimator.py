"""High-level RGB-video to hand-joint sequence interface."""

import json
import tempfile
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Protocol

import numpy as np

from hand_motion._core.demo.video import process_video

from .config import EstimatorSettings
from .sequence import JointSequence


class HandDetector(Protocol):
    """Optional custom detector adapter.

    Return the WiLoR-compatible per-frame detection records consumed by the pose
    converter. This lets callers select another detector without changing the video API.
    """

    def infer_frame(self, rgb: np.ndarray, confidence: float) -> Sequence[dict]: ...


class HandMotionEstimator:
    """Estimate hand joints from RGB video using explicit, overridable stage settings.

    With no arguments, this uses the default WiLoR detector and local frozen refinement
    artifacts. Supply settings to customize stages, or pass a ``HandDetector`` object to
    replace WiLoR inference.
    """

    def __init__(self, settings: EstimatorSettings | None = None, detector: HandDetector | None = None):
        self.settings = settings or EstimatorSettings()
        self.detector = detector

    def estimate(
        self,
        video: str | Path,
        *,
        intrinsics=None,
        camera_profile: dict | None = None,
        camera_track=None,
        sync_offset_s: float | None = None,
        output_dir: str | Path | None = None,
        progress=None,
    ) -> JointSequence:
        """Process a video and return one selected method's two-hand joint sequence.

        ``intrinsics`` is a 3 x 3 matrix for the upright source video. A camera profile
        may be supplied instead. An optional camera tracker adds unverified world-frame
        fields; otherwise outputs remain camera-relative.
        """
        settings = self.settings
        camera = settings.camera
        if intrinsics is not None and camera.intrinsics is not None:
            raise ValueError("Supply intrinsics either to the estimator or its settings, not both")
        if camera_profile is not None and camera.profile is not None:
            raise ValueError("Supply a camera profile either to the estimator or its settings, not both")
        if camera_track is not None and camera.track is not None:
            raise ValueError("Supply a camera tracker either to the estimator or its settings, not both")
        k = intrinsics if intrinsics is not None else camera.intrinsics
        profile = camera_profile if camera_profile is not None else camera.profile
        track = camera_track if camera_track is not None else camera.track
        if sum(x is not None for x in (k, profile, track)) > 1:
            raise ValueError("Supply either intrinsics, a camera profile or a camera tracker")
        offset = camera.sync_offset_s if sync_offset_s is None else sync_offset_s
        if not -1 <= offset <= 1:
            raise ValueError("sync_offset_s must be between -1 and 1")

        refinement = settings.refinement
        bundle = refinement.model_bundle.resolved()
        if output_dir is None:
            context = tempfile.TemporaryDirectory(prefix="hand-motion-")
            output_root = Path(context.name)
        else:
            context = nullcontext()
            output_root = Path(output_dir)
        with context:
            run = process_video(
                video,
                output_root=output_root,
                seconds=settings.video.duration_seconds,
                horizontal_fov=camera.horizontal_fov_degrees,
                original_k=k,
                policy=bundle.policy_path,
                parameters=bundle.parameters_path,
                progress=progress,
                camera_profile=profile,
                camera_track=track,
                sync_offset_s=offset,
                hand_confidence=settings.detection.confidence_threshold,
                detector=self.detector,
                detector_dtype=settings.detection.model_dtype,
                target_fps=settings.video.target_fps,
                max_dimension=settings.video.max_dimension,
                methods=(refinement.method,),
                motion_override=refinement.motion,
            )
            run_metadata = json.loads((run / "run.json").read_text())
            track_path = Path(run_metadata["exports"][refinement.method])
            with np.load(track_path, allow_pickle=False) as saved:
                track = {key: saved[key] for key in saved.files}
            track_metadata = json.loads(track["meta"].item())
            track_metadata["intermediates_kept"] = output_dir is not None
            if output_dir is not None:
                track_metadata["run_directory"] = str(run.resolve())
            return JointSequence(
                joints_camera=track["joints_camera"],
                timestamps=track["timestamps"],
                frame_indices=track["frame_indices"],
                valid=track["valid"],
                available=track["available"],
                confidence=track["confidence"],
                metadata=track_metadata,
                joints_world=track.get("joints_world"), wrist_world=track.get("wrist_world"),
                camera_to_world=track.get("camera_to_world"), camera_valid=track.get("camera_valid"),
                valid_world=track.get("valid_world"),
            )

