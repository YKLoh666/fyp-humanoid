"""High-level RGB-video to hand-joint sequence interface."""

import json
import tempfile
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from hand_motion._core.config import Config, MotionConfig
from hand_motion._core.data import load_recording
from hand_motion._core.demo.video import process_video
from hand_motion._core.refinement.export import export as export_recording
from hand_motion._core.refinement.pipeline import verify_policy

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

    def retrieve_arctic(
        self,
        subject: str,
        sequence: str,
        *,
        output_dir: str | Path,
        cache_dir: str | Path | None = None,
    ) -> Path:
        """Refine a cached ARCTIC WiLoR recording and save its joint sequence.

        This skips video decoding and WiLoR inference. The input is the paired
        prediction cache created by the dataset builder, normally
        ``work/seqs/<subject>/<sequence>.npz``. The selected refinement comes from
        this estimator's :class:`RefinementSettings`. The compressed output is
        written to ``<output_dir>/<method>/`` and its path is returned, so callers
        need not load the full trajectory into memory.

        ``ARCTIC_ROOT``, ``MANO_DIR`` and ``WORK_DIR`` environment variables use
        the same defaults as the dataset tools. ``cache_dir`` overrides only the
        root containing subject folders.
        """
        if (
            len(subject) != 3
            or subject[0] != "s"
            or not subject[1:].isdigit()
        ):
            raise ValueError("subject must be a single ARCTIC subject ID such as 's06'")
        if not sequence or Path(sequence).name != sequence or "/" in sequence or "\\" in sequence:
            raise ValueError("sequence must be a single ARCTIC sequence name")
        if not str(output_dir):
            raise ValueError("output_dir is required")

        cfg = Config()
        source_root = Path(cache_dir) if cache_dir is not None else cfg.seq_dir
        source = source_root / subject / f"{sequence}.npz"
        if not source.is_file():
            raise FileNotFoundError(f"ARCTIC prediction cache not found: {source}")

        recording = load_recording(source, cfg)
        if recording.subject != subject or recording.name != sequence:
            raise ValueError(f"Cache identity does not match requested recording: {source}")

        refinement = self.settings.refinement
        method = refinement.method
        bundle = refinement.model_bundle.resolved()
        parameters_path = Path(bundle.parameters_path)
        selected = json.loads(parameters_path.read_text()) if parameters_path.is_file() else {}
        motion_values = selected.get(method, selected.get("stabilized", asdict(MotionConfig())))
        motion = refinement.motion or MotionConfig(**motion_values)

        checkpoint = None
        if method in {"orientation_refined", "wrist_refined", "refined"}:
            policy_path = Path(bundle.policy_path)
            if not policy_path.is_file() or not parameters_path.is_file():
                raise FileNotFoundError(
                    "Learned refinement requires the selected policy and tuning parameter files"
                )
            policy = verify_policy(policy_path)
            if str(parameters_path.resolve()) not in policy["sha256"]:
                raise ValueError("Selected parameters do not belong to the frozen refinement model")
            checkpoint = policy_path
        elif method == "calibrated":
            checkpoint = parameters_path.parent / "calibration.json"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Calibrated refinement requires {checkpoint}")

        return export_recording(
            recording,
            motion,
            Path(output_dir) / method,
            method=method,
            checkpoint=checkpoint,
        )

