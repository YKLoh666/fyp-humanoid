from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import shutil
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Iterable, Mapping

import mujoco
import numpy as np

from retargeter.dex5_retargeting import (
    FINGER_NAMES,
    Dex5Kinematics,
    Dex5Retargeter,
    HumanHandState,
    RetargetingResult,
    extract_human_hand_state_from_mano_vertices,
)
from retargeter.oakink_to_dex5 import (
    OakInkManoFrame,
    extract_oakink_mano_frames,
    generate_mano_vertices,
    load_mano_model,
    load_oakink_hand_param,
)
from simulation.dex5_physics_scene import (
    DEFAULT_DEX5_URDF,
    DEFAULT_HAND_POSITION,
    DEFAULT_HAND_QUATERNION,
    DEFAULT_BASE_LIFT_HEIGHT,
    DEFAULT_BASE_LIFT_KD,
    DEFAULT_BASE_LIFT_COMPLETION_TOLERANCE,
    DEFAULT_BASE_LIFT_KP,
    DEFAULT_BASE_LIFT_FORCE_LIMIT,
    DEFAULT_BASE_LIFT_SPEED,
    ContactMetrics,
    ControllerTelemetry,
    Dex5PhysicsScene,
    SceneConfig,
)
from simulation.dex5_grasp_environment import Dex5GraspEnvironment, TactileEpisodeConfig
from simulation.grasp_protocol import (
    GraspProtocolConfig,
    IncrementalGraspEvaluator,
    grasp_issues as _shared_grasp_issues,
    hard_failure_reason as _shared_hard_failure_reason,
    quaternion_distance as _shared_quaternion_distance,
    stable_issues as _shared_stable_issues,
)
from tactile import Dex5TactileSensor, TactileLogger


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEFT_URDF = PROJECT_ROOT / "assets" / "robots" / "Dex5-1P" / "L" / "Dex5-URDF-L.urdf"
MIN_LIFT_HEIGHT = 0.10
REQUIRED_HOLD_TIME = 5.0

PHASE_GRASPING = "GRASPING"
PHASE_LIFTING = "LIFTING"
PHASE_HOLDING = "HOLDING"
PHASE_SUCCESS = "SUCCESS"
PHASE_FAILED = "FAILED"


@dataclass(frozen=True)
class SimilarityTransform:
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    fit_rmse: float

    def apply(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64)
        return self.scale * points @ self.rotation + self.translation


@dataclass(frozen=True)
class RetargetedFrame:
    source_index: int
    q_ref: np.ndarray
    loss: float
    target_fingertips: dict[str, np.ndarray]
    robot_fingertips: dict[str, np.ndarray]


@dataclass(frozen=True)
class SuccessThresholds:
    min_contacts: int
    min_fingers: int
    require_thumb: bool
    min_normal_force: float
    max_linear_speed: float
    max_angular_speed: float
    max_hand_distance: float
    max_bottle_drift: float
    max_orientation_drift: float
    max_penetration: float
    max_tracking_error: float
    max_retarget_loss: float


@dataclass(frozen=True)
class EvaluationResult:
    success: bool
    status: str
    reason: str
    simulation_time: float
    stable_hold_time: float
    maximum_stable_hold_time: float
    phase_reached: str
    maximum_lift_height: float
    final_bottle_height: float
    grasp_completed: bool
    grasp_completed_time: float | None
    lift_started: bool
    lift_started_time: float | None
    base_lift_completed: bool
    base_lift_completed_time: float | None
    lift_threshold_reached: bool
    lift_time: float | None
    minimum_contact_points: int
    minimum_distinct_fingers: int
    minimum_normal_force: float
    maximum_linear_speed: float
    maximum_angular_speed: float
    maximum_hold_position_drift: float
    maximum_orientation_drift: float
    maximum_penetration: float
    minimum_retargeting_loss: float
    floor_contact_detected: bool
    support_contact_detected: bool
    warnings: tuple[str, ...]
    metrics_rows: list[dict[str, object]]
    final_metrics: dict[str, object]


@dataclass(frozen=True)
class RandomizedTrialSpec:
    """One deterministic physical-condition sample for a fresh MuJoCo trial."""

    trial_index: int
    seed: int
    randomization: tuple[str, ...]
    sliding_friction: float
    bottle_mass: float


@dataclass(frozen=True)
class RandomizedTrialResult:
    """Flat, serializable result record for one trial."""

    trial_index: int
    seed: int
    global_seed: int
    trial_seed: int | None
    randomization: str
    friction: float
    mass: float
    sliding_friction: float
    bottle_mass: float
    success: bool
    status: str
    failure_reason: str
    phase_reached: str
    stable_hold_time: float
    maximum_stable_hold_time: float
    maximum_lift_height: float
    lift_threshold_reached: bool
    lift_time: float | None
    grasp_completed: bool
    base_lift_completed: bool
    minimum_contact_points: int
    minimum_distinct_fingers: int
    minimum_normal_force: float
    maximum_normal_force: float
    maximum_tactile_normal_force: float
    maximum_tangential_force: float
    maximum_friction_ratio: float
    slip_events: int
    maximum_object_velocity: float
    maximum_object_displacement: float
    maximum_tracking_error: float
    maximum_torque: float
    maximum_linear_speed: float
    maximum_angular_speed: float
    maximum_penetration: float
    floor_contact_detected: bool
    support_contact_detected: bool
    episode_length: float
    q_ref_sha256: str
    initial_hand_position: tuple[float, float, float]
    initial_hand_quaternion_wxyz: tuple[float, float, float, float]
    initial_bottle_position: tuple[float, float, float]
    initial_bottle_quaternion_wxyz: tuple[float, float, float, float]
    tactile_sample_count: int
    tactile_dim: int | None
    proprioception_dim: int | None
    retargeting_view_dim: int | None
    object_dim: int | None
    combined_observation_dim: int | None
    tactile_observation_interval: int | None
    observations_finite: bool | None
    trial_output_directory: Path | None
    tactile_output_directory: Path | None
    tactile_csv_path: Path | None
    tactile_npz_path: Path | None
    tactile_summary_path: Path | None
    raw_contacts_path: Path | None


@dataclass(frozen=True)
class RandomizedEvaluationResult:
    """Aggregate results for a set of independent physical-condition trials."""

    seed: int
    randomization: tuple[str, ...]
    trials: tuple[RandomizedTrialResult, ...]
    success_count: int
    failure_count: int
    success_rate: float
    failure_rate: float
    failure_reasons: dict[str, int]
    friction_bins: tuple[dict[str, object], ...]
    mass_bins: tuple[dict[str, object], ...]


@dataclass
class _EpisodeMetricTracker:
    maximum_lift_height: float = 0.0
    minimum_contact_points: int | None = None
    minimum_distinct_fingers: int | None = None
    minimum_normal_force: float | None = None
    maximum_linear_speed: float = 0.0
    maximum_angular_speed: float = 0.0
    maximum_hold_position_drift: float = 0.0
    maximum_orientation_drift: float = 0.0
    maximum_penetration: float = 0.0
    floor_contact_detected: bool = False
    support_contact_detected: bool = False

    def update(
        self,
        contacts: ContactMetrics,
        bottle,
        *,
        lift_height: float,
        include_minima: bool,
        hold_reference_position: np.ndarray | None = None,
        hold_reference_quaternion: np.ndarray | None = None,
    ) -> None:
        distinct_fingers = sum(count > 0 for count in contacts.finger_contacts.values())
        linear_speed = float(np.linalg.norm(bottle.linear_velocity))
        angular_speed = float(np.linalg.norm(bottle.angular_velocity))
        self.maximum_lift_height = max(self.maximum_lift_height, lift_height)
        self.maximum_linear_speed = max(self.maximum_linear_speed, linear_speed)
        self.maximum_angular_speed = max(self.maximum_angular_speed, angular_speed)
        self.maximum_penetration = max(
            self.maximum_penetration,
            contacts.maximum_penetration,
        )
        self.floor_contact_detected = self.floor_contact_detected or contacts.floor_contact
        self.support_contact_detected = (
            self.support_contact_detected or contacts.support_contact
        )
        if include_minima:
            self.minimum_contact_points = _minimum_optional(
                self.minimum_contact_points,
                contacts.contact_count,
            )
            self.minimum_distinct_fingers = _minimum_optional(
                self.minimum_distinct_fingers,
                distinct_fingers,
            )
            self.minimum_normal_force = _minimum_optional(
                self.minimum_normal_force,
                contacts.total_normal_force,
            )
        if hold_reference_position is not None:
            self.maximum_hold_position_drift = max(
                self.maximum_hold_position_drift,
                float(np.linalg.norm(bottle.position - hold_reference_position)),
            )
        if hold_reference_quaternion is not None:
            self.maximum_orientation_drift = max(
                self.maximum_orientation_drift,
                _quaternion_distance(bottle.quaternion, hold_reference_quaternion),
            )


def _minimum_optional(current: int | float | None, value: int | float):
    return value if current is None else min(current, value)


def _fit_similarity(source: np.ndarray, target: np.ndarray) -> SimilarityTransform:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError(f"Similarity point sets must have matching (N,3) shapes, got {source.shape} and {target.shape}")
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_centered = source - source_center
    target_centered = target - target_center
    left, singular_values, right_transpose = np.linalg.svd(source_centered.T @ target_centered)
    rotation = left @ right_transpose
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1.0
        rotation = left @ right_transpose
    denominator = float(np.sum(source_centered * source_centered))
    if denominator < 1e-12:
        raise ValueError("Cannot calibrate a degenerate MANO landmark set")
    scale = float(np.sum(singular_values) / denominator)
    translation = target_center - scale * source_center @ rotation
    aligned = scale * source @ rotation + translation
    fit_rmse = float(np.sqrt(np.mean((aligned - target) ** 2)))
    return SimilarityTransform(scale=scale, rotation=rotation, translation=translation, fit_rmse=fit_rmse)


def _relative_landmarks(state: HumanHandState) -> np.ndarray:
    palm = np.asarray(state.palm_pose, dtype=np.float32)[:3, 3]
    return np.stack([np.zeros(3, dtype=np.float32)] + [state.fingertips[name] - palm for name in FINGER_NAMES])


def _calibrate_state(state: HumanHandState, transform: SimilarityTransform) -> HumanHandState:
    palm = np.asarray(state.palm_pose, dtype=np.float32)[:3, 3]
    relative = np.stack([state.fingertips[name] - palm for name in FINGER_NAMES])
    transformed = transform.apply(relative).astype(np.float32)
    palm_pose = np.eye(4, dtype=np.float32)
    return HumanHandState(
        palm_pose=palm_pose,
        fingertips={name: transformed[index] for index, name in enumerate(FINGER_NAMES)},
    )


def _neutral_calibration(
    mano,
    mano_backend: str,
    frame: OakInkManoFrame,
    retargeter: Dex5Retargeter,
) -> SimilarityTransform:
    neutral_vertices = generate_mano_vertices(
        mano,
        mano_backend,
        np.zeros(48, dtype=np.float32),
        frame.shape,
        np.zeros(3, dtype=np.float32),
        use_global_orient=False,
    )
    neutral_state = extract_human_hand_state_from_mano_vertices(neutral_vertices)
    robot_open = retargeter.kinematics.fingertip_positions(np.zeros(16, dtype=np.float32))
    robot_landmarks = np.stack(
        [np.zeros(3, dtype=np.float32)]
        + [robot_open[name].detach().cpu().numpy() for name in FINGER_NAMES]
    )
    return _fit_similarity(_relative_landmarks(neutral_state), robot_landmarks)


def retarget_oakink_frames(
    frames: list[OakInkManoFrame],
    *,
    mano,
    mano_backend: str,
    urdf_path: Path,
    calibration: str,
    keep_global_orient: bool,
    retarget_scale: float | None,
    steps: int,
    learning_rate: float,
    smooth_weight: float,
) -> tuple[list[RetargetedFrame], dict[str, object]]:
    if not frames:
        raise ValueError("No OakInk MANO frames were selected")
    if calibration not in {"neutral", "none"}:
        raise ValueError("calibration must be 'neutral' or 'none'")
    if calibration == "neutral" and retarget_scale is not None:
        raise ValueError("--retarget-scale cannot be combined with --calibration neutral")

    retargeter = Dex5Retargeter(urdf_path, scale=1.0 if calibration == "neutral" else retarget_scale)
    calibration_cache: dict[bytes, SimilarityTransform] = {}
    retargeted: list[RetargetedFrame] = []
    previous_q_ref: np.ndarray | None = None
    calibration_rmse: list[float] = []

    for sequence_index, frame in enumerate(frames):
        vertices = generate_mano_vertices(
            mano,
            mano_backend,
            frame.pose_axis_angle,
            frame.shape,
            frame.translation,
            use_global_orient=keep_global_orient,
        )
        human_state = extract_human_hand_state_from_mano_vertices(vertices)
        if calibration == "neutral":
            shape_key = np.asarray(frame.shape, dtype=np.float32).tobytes()
            transform = calibration_cache.get(shape_key)
            if transform is None:
                transform = _neutral_calibration(mano, mano_backend, frame, retargeter)
                calibration_cache[shape_key] = transform
            human_state = _calibrate_state(human_state, transform)
            calibration_rmse.append(transform.fit_rmse)

        result: RetargetingResult = retargeter.retarget(
            human_state,
            initial_q_ref=previous_q_ref,
            steps=steps,
            lr=learning_rate,
            smooth_weight=smooth_weight,
        )
        retargeted.append(
            RetargetedFrame(
                source_index=frame.index,
                q_ref=result.q_ref,
                loss=result.loss,
                target_fingertips=result.target_fingertips,
                robot_fingertips=result.robot_fingertips,
            )
        )
        previous_q_ref = result.q_ref
        print(
            f"retargeted frame {sequence_index + 1}/{len(frames)} "
            f"source={frame.index} loss={result.loss:.8f}"
        )

    metadata: dict[str, object] = {
        "frame_count": len(retargeted),
        "calibration": calibration,
        "keep_global_orient": keep_global_orient,
        "maximum_retarget_loss": max(frame.loss for frame in retargeted),
    }
    if calibration_rmse:
        metadata["maximum_calibration_rmse"] = max(calibration_rmse)
    return retargeted, metadata


def _quaternion_distance(first: np.ndarray, second: np.ndarray) -> float:
    return _shared_quaternion_distance(first, second)


def _target_limit_count(scene: Dex5PhysicsScene, q_ref: np.ndarray, margin: float) -> int:
    lower = scene.kinematics.lower[scene.kinematics.command_indices]
    upper = scene.kinematics.upper[scene.kinematics.command_indices]
    span = np.maximum(upper - lower, 1e-6)
    normalized_margin = margin * span
    return int(np.count_nonzero((q_ref <= lower + normalized_margin) | (q_ref >= upper - normalized_margin)))


def _smoothstep(alpha: float) -> float:
    clipped = float(np.clip(alpha, 0.0, 1.0))
    return clipped * clipped * (3.0 - 2.0 * clipped)


def _hard_failure_reason(
    scene: Dex5PhysicsScene,
    contacts: ContactMetrics,
    *,
    thresholds: SuccessThresholds,
) -> str | None:
    return _shared_hard_failure_reason(
        contacts,
        scene.bottle_state(),
        thresholds=thresholds,
        floor_z=scene.config.floor_z,
        bottle_height=scene.config.bottle_height,
    )


def _grasp_issues(
    contacts: ContactMetrics,
    bottle,
    *,
    thresholds: SuccessThresholds,
    maximum_retarget_loss: float,
    allow_support_contact: bool,
) -> list[str]:
    return _shared_grasp_issues(
        contacts,
        bottle,
        thresholds=thresholds,
        maximum_retarget_loss=maximum_retarget_loss,
        allow_support_contact=allow_support_contact,
    )


def _stable_issues(
    contacts: ContactMetrics,
    bottle,
    *,
    thresholds: SuccessThresholds,
    bottle_reference_position: np.ndarray,
    bottle_reference_quaternion: np.ndarray,
    maximum_retarget_loss: float,
) -> list[str]:
    return _shared_stable_issues(
        contacts,
        bottle,
        thresholds=thresholds,
        bottle_reference_position=bottle_reference_position,
        bottle_reference_quaternion=bottle_reference_quaternion,
        maximum_retarget_loss=maximum_retarget_loss,
    )


def _metrics_row(
    scene: Dex5PhysicsScene,
    contacts: ContactMetrics,
    telemetry: ControllerTelemetry,
    *,
    phase: str,
    status: str,
    frame_index: int,
    q_ref: np.ndarray,
    stable_hold_time: float,
    z_reference: float | None = None,
    minimum_lift_height: float = 0.0,
    lift_threshold_reached: bool = False,
    base_lift_target: float = 0.0,
) -> dict[str, object]:
    bottle = scene.bottle_state()
    actual_full = scene.data.qpos[scene.qpos_addresses].copy()
    actual_command = actual_full[scene.kinematics.command_indices]
    lift_height = 0.0 if z_reference is None else float(bottle.position[2] - z_reference)
    base_lift_telemetry = getattr(scene, "last_base_lift_telemetry", None)
    base_lift_position = (
        scene.base_lift_position()
        if hasattr(scene, "base_lift_position")
        else 0.0
    )
    return {
        "simulation_time": float(scene.data.time),
        "phase": phase,
        "status": status,
        "frame_index": frame_index,
        "stable_hold_time": stable_hold_time,
        "z_reference": z_reference,
        "lift_height": lift_height,
        "minimum_lift_height": minimum_lift_height,
        "lift_threshold_reached": lift_threshold_reached,
        "base_lift_target": base_lift_target,
        "base_lift_position": base_lift_position,
        "base_lift_force": (
            0.0 if base_lift_telemetry is None else base_lift_telemetry.force
        ),
        "base_lift_saturated": (
            False if base_lift_telemetry is None else base_lift_telemetry.saturated
        ),
        "contact_count": contacts.contact_count,
        "thumb_contact": contacts.thumb_contact,
        "palm_contacts": contacts.palm_contacts,
        "finger_contacts": json.dumps(contacts.finger_contacts, sort_keys=True),
        "contact_locations": json.dumps(contacts.locations),
        "total_normal_force": contacts.total_normal_force,
        "total_tangential_force": contacts.total_tangential_force,
        "maximum_penetration": contacts.maximum_penetration,
        "floor_contact": contacts.floor_contact,
        "support_contact": contacts.support_contact,
        "bottle_position": json.dumps(bottle.position.tolist()),
        "bottle_quaternion_wxyz": json.dumps(bottle.quaternion.tolist()),
        "bottle_linear_velocity": json.dumps(bottle.linear_velocity.tolist()),
        "bottle_angular_velocity": json.dumps(bottle.angular_velocity.tolist()),
        "bottle_linear_speed": float(np.linalg.norm(bottle.linear_velocity)),
        "bottle_angular_speed": float(np.linalg.norm(bottle.angular_velocity)),
        "distance_to_hand": bottle.distance_to_hand,
        "q_ref": json.dumps(np.asarray(q_ref, dtype=float).tolist()),
        "actual_q": json.dumps(actual_command.tolist()),
        "maximum_tracking_error": float(np.max(np.abs(telemetry.target - actual_full))),
        "torque": json.dumps(telemetry.torque.tolist()),
        "saturated_actuators": telemetry.saturated_count,
        "joint_limit_hits": telemetry.limit_hit_count,
    }


def _print_progress(row: dict[str, object], reason: str = "") -> None:
    suffix = f" reason={reason}" if reason else ""
    print(
        f"t={float(row['simulation_time']):7.3f}s phase={row['phase']:<11s} "
        f"frame={int(row['frame_index']):4d} contacts={int(row['contact_count']):2d} "
        f"Fn={float(row['total_normal_force']):7.3f}N "
        f"lift={float(row['lift_height']):6.3f}m "
        f"base={float(row['base_lift_position']):6.3f}m "
        f"speed={float(row['bottle_linear_speed']):6.3f}m/s "
        f"error={float(row['maximum_tracking_error']):6.3f}rad "
        f"status={row['status']}{suffix}"
    )


def _step_target(
    scene: Dex5PhysicsScene,
    q_ref: np.ndarray,
    *,
    kp: float,
    kd: float,
    base_lift_target: float = 0.0,
    base_lift_velocity: float = 0.0,
) -> tuple[ControllerTelemetry, ContactMetrics]:
    telemetry = scene.apply_pd_control(
        q_ref,
        kp=kp,
        kd=kd,
        base_lift_target=base_lift_target,
        base_lift_velocity=base_lift_velocity,
    )
    scene.step()
    return telemetry, scene.contact_metrics()


def evaluate_grasp(
    scene: Dex5PhysicsScene,
    frames: list[RetargetedFrame],
    *,
    thresholds: SuccessThresholds,
    kp: float,
    kd: float,
    replay_fps: float,
    single_pose_close_duration: float,
    settle_duration: float,
    minimum_lift_height: float,
    lift_timeout: float,
    base_lift_height: float,
    base_lift_speed: float,
    base_lift_completion_tolerance: float,
    hold_duration: float,
    hold_timeout: float,
    log_hz: float,
    report_hz: float,
    target_limit_margin: float,
    viewer=None,
    viewer_fps: float = 60.0,
    tactile_sensor: Dex5TactileSensor | None = None,
    tactile_logger: TactileLogger | None = None,
    tactile_debug: bool = False,
    tactile_debug_hz: float = 5.0,
    tactile_observation_interval: int = 1,
    tactile_observation_callback: Callable[
        [object, np.ndarray, ControllerTelemetry, int, str, int, int | None],
        None,
    ]
    | None = None,
    verbose: bool = True,
) -> EvaluationResult:
    if not frames:
        raise ValueError("At least one retargeted frame is required")
    if minimum_lift_height <= 0:
        raise ValueError("minimum_lift_height must be positive")
    if lift_timeout <= 0:
        raise ValueError("lift_timeout must be positive")
    if base_lift_height < minimum_lift_height:
        raise ValueError("base_lift_height must be at least minimum_lift_height")
    if base_lift_speed <= 0:
        raise ValueError("base_lift_speed must be positive")
    if base_lift_completion_tolerance < 0:
        raise ValueError("base_lift_completion_tolerance must be nonnegative")
    if hasattr(scene, "has_movable_base") and not scene.has_movable_base:
        raise ValueError("The grasp-lift evaluator requires SceneConfig.movable_base=True")
    timestep = float(scene.model.opt.timestep)
    log_interval = max(1, int(round(1.0 / (log_hz * timestep))))
    report_interval = max(1, int(round(1.0 / (report_hz * timestep))))
    render_interval = max(1, int(round(1.0 / (viewer_fps * timestep))))
    tactile_debug_interval = max(
        1,
        int(round(1.0 / (tactile_debug_hz * timestep))),
    )
    if tactile_logger is not None and tactile_sensor is None:
        raise ValueError("tactile_logger requires tactile_sensor")
    if tactile_observation_interval <= 0:
        raise ValueError("tactile_observation_interval must be positive")
    maximum_retarget_loss = max(frame.loss for frame in frames)
    minimum_retargeting_loss = min(frame.loss for frame in frames)
    final_target_limit_count = _target_limit_count(scene, frames[-1].q_ref, target_limit_margin)
    metrics_rows: list[dict[str, object]] = []
    status = PHASE_GRASPING
    phase = PHASE_GRASPING
    phase_reached = PHASE_GRASPING
    reason = ""
    global_step = 0
    maximum_stable_steps = 0
    stable_steps = 0
    last_row: dict[str, object] = {}
    last_issues: list[str] = []
    tracker = _EpisodeMetricTracker()
    z_reference: float | None = None
    lift_start_time: float | None = None
    grasp_completed_time: float | None = None
    base_lift_completed_time: float | None = None
    base_lift_completed = False
    lift_time: float | None = None
    lift_threshold_reached = False
    base_lift_target = 0.0
    hold_reference_position: np.ndarray | None = None
    hold_reference_quaternion: np.ndarray | None = None
    wall_start = time.perf_counter()

    def sample_tactile(
        step_phase: str,
        q_ref: np.ndarray,
        telemetry: ControllerTelemetry,
        *,
        frame_index: int,
        source_index: int | None,
    ) -> None:
        if (
            tactile_sensor is None
            or global_step % tactile_observation_interval != 0
        ):
            return
        observation = tactile_sensor.observe(
            scene.data,
            q_ref=q_ref,
            telemetry=telemetry,
        )
        if tactile_logger is not None:
            tactile_logger.record(
                observation,
                frame=global_step,
                phase=step_phase,
            )
        if tactile_observation_callback is not None:
            tactile_observation_callback(
                observation,
                np.asarray(q_ref, dtype=np.float64).copy(),
                telemetry,
                global_step,
                step_phase,
                frame_index,
                source_index,
            )
        if tactile_debug and global_step % tactile_debug_interval == 0:
            print(tactile_sensor.debug_report(observation.tactile))

    def pace_viewer() -> None:
        nonlocal status, phase, reason
        if viewer is None or global_step % render_interval != 0:
            return
        viewer.sync()
        if not viewer.is_running() and status != PHASE_SUCCESS:
            status = PHASE_FAILED
            phase = PHASE_FAILED
            reason = "VIEWER_CLOSED"
        target_wall_time = wall_start + float(scene.data.time)
        remaining = target_wall_time - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)

    def record_step(
        contacts: ContactMetrics,
        telemetry: ControllerTelemetry,
        *,
        step_phase: str,
        frame_index: int,
        q_ref: np.ndarray,
        terminal: bool = False,
    ) -> None:
        nonlocal last_row
        row = _metrics_row(
            scene,
            contacts,
            telemetry,
            phase=step_phase,
            status=status,
            frame_index=frame_index,
            q_ref=q_ref,
            stable_hold_time=stable_steps * timestep,
            z_reference=z_reference,
            minimum_lift_height=minimum_lift_height,
            lift_threshold_reached=lift_threshold_reached,
            base_lift_target=base_lift_target,
        )
        last_row = row
        if global_step % log_interval == 0 or terminal:
            metrics_rows.append(row)
        if verbose and (global_step % report_interval == 0 or terminal):
            _print_progress(row, reason)

    def process_step(
        step_phase: str,
        frame_index: int,
        frame: RetargetedFrame,
        q_ref_target: np.ndarray | None = None,
    ) -> bool:
        nonlocal global_step, status, phase, reason
        current_q_ref = frame.q_ref if q_ref_target is None else q_ref_target
        telemetry, contacts = _step_target(
            scene,
            current_q_ref,
            kp=kp,
            kd=kd,
            base_lift_target=0.0,
        )
        sample_tactile(
            step_phase,
            current_q_ref,
            telemetry,
            frame_index=frame_index,
            source_index=frame.source_index,
        )
        bottle = scene.bottle_state()
        tracker.update(
            contacts,
            bottle,
            lift_height=0.0,
            include_minima=False,
        )
        hard_failure = _hard_failure_reason(scene, contacts, thresholds=thresholds)
        if hard_failure is not None:
            status = PHASE_FAILED
            phase = PHASE_FAILED
            reason = hard_failure
        record_step(
            contacts,
            telemetry,
            step_phase=step_phase,
            frame_index=frame_index,
            q_ref=current_q_ref,
            terminal=status == PHASE_FAILED,
        )
        pace_viewer()
        global_step += 1
        return status != PHASE_FAILED

    scene.reset(np.zeros(16, dtype=np.float32))
    if tactile_sensor is not None:
        tactile_sensor.reset(scene.data)
    replay_steps_per_frame = max(1, int(round(1.0 / (replay_fps * timestep))))
    for frame_index, frame in enumerate(frames):
        scene.update_target_sites(frame.target_fingertips)
        step_count = replay_steps_per_frame
        if len(frames) == 1:
            step_count = max(1, int(round(single_pose_close_duration / timestep)))
        if verbose:
            print(f"phase: replay frame={frame_index} source={frame.source_index}")
        for replay_step in range(step_count):
            q_ref_target = frame.q_ref
            if len(frames) == 1:
                alpha = _smoothstep((replay_step + 1) / step_count)
                q_ref_target = alpha * frame.q_ref
            if not process_step(PHASE_GRASPING, frame_index, frame, q_ref_target):
                break
        if status == PHASE_FAILED:
            break

    if status != PHASE_FAILED:
        final_frame = frames[-1]
        grasp_wait_steps = max(1, int(round(settle_duration / timestep)))
        for _ in range(grasp_wait_steps):
            telemetry, contacts = _step_target(
                scene,
                final_frame.q_ref,
                kp=kp,
                kd=kd,
                base_lift_target=0.0,
            )
            bottle = scene.bottle_state()
            sample_tactile(
                PHASE_GRASPING,
                final_frame.q_ref,
                telemetry,
                frame_index=len(frames) - 1,
                source_index=final_frame.source_index,
            )
            tracker.update(
                contacts,
                bottle,
                lift_height=0.0,
                include_minima=False,
            )
            hard_failure = _hard_failure_reason(scene, contacts, thresholds=thresholds)
            last_issues = _grasp_issues(
                contacts,
                bottle,
                thresholds=thresholds,
                maximum_retarget_loss=maximum_retarget_loss,
                allow_support_contact=True,
            )
            if hard_failure is not None:
                status = PHASE_FAILED
                phase = PHASE_FAILED
                reason = hard_failure
            elif not last_issues:
                z_reference = float(bottle.position[2])
                lift_start_time = float(scene.data.time)
                grasp_completed_time = lift_start_time
                phase = PHASE_LIFTING
                status = PHASE_LIFTING
                phase_reached = PHASE_LIFTING
                tracker.support_contact_detected = False
                if verbose:
                    print(
                        f"phase: {PHASE_GRASPING} -> {PHASE_LIFTING} "
                        f"z_reference={z_reference:.5f}m"
                    )
                scene.release_support()
            record_step(
                contacts,
                telemetry,
                step_phase=phase,
                frame_index=len(frames) - 1,
                q_ref=final_frame.q_ref,
                terminal=status == PHASE_FAILED or phase == PHASE_LIFTING,
            )
            pace_viewer()
            global_step += 1
            if phase in {PHASE_LIFTING, PHASE_FAILED}:
                break
        if phase == PHASE_GRASPING:
            status = PHASE_FAILED
            phase = PHASE_FAILED
            reason = "GRASP_NOT_ESTABLISHED"

    if status != PHASE_FAILED and phase == PHASE_LIFTING:
        final_frame = frames[-1]
        lift_steps = max(1, int(round(lift_timeout / timestep)))
        for lift_step in range(lift_steps):
            elapsed_lift_time = (lift_step + 1) * timestep
            base_lift_target = min(base_lift_height, base_lift_speed * elapsed_lift_time)
            target_velocity = base_lift_speed if base_lift_target < base_lift_height else 0.0
            telemetry, contacts = _step_target(
                scene,
                final_frame.q_ref,
                kp=kp,
                kd=kd,
                base_lift_target=base_lift_target,
                base_lift_velocity=target_velocity,
            )
            bottle = scene.bottle_state()
            assert z_reference is not None
            lift_height = float(bottle.position[2] - z_reference)
            sample_tactile(
                PHASE_LIFTING,
                final_frame.q_ref,
                telemetry,
                frame_index=len(frames) - 1,
                source_index=final_frame.source_index,
            )
            tracker.update(
                contacts,
                bottle,
                lift_height=lift_height,
                include_minima=True,
            )
            hard_failure = _hard_failure_reason(scene, contacts, thresholds=thresholds)
            last_issues = _grasp_issues(
                contacts,
                bottle,
                thresholds=thresholds,
                maximum_retarget_loss=maximum_retarget_loss,
                allow_support_contact=False,
            )
            if hard_failure is not None:
                status = PHASE_FAILED
                phase = PHASE_FAILED
                reason = hard_failure
            elif last_issues:
                status = PHASE_FAILED
                phase = PHASE_FAILED
                reason = "GRASP_LOST_DURING_LIFT"
            else:
                base_position = scene.base_lift_position()
                if (
                    not base_lift_completed
                    and base_lift_target >= base_lift_height
                    and base_position
                    >= base_lift_height - base_lift_completion_tolerance
                ):
                    base_lift_completed = True
                    base_lift_completed_time = float(scene.data.time - lift_start_time)
                    if verbose:
                        print(
                            f"base lift completed: target={base_lift_target:.5f}m "
                            f"position={base_position:.5f}m "
                            f"time={base_lift_completed_time:.3f}s"
                        )
                if base_lift_completed and lift_height >= minimum_lift_height:
                    lift_threshold_reached = True
                    assert lift_start_time is not None
                    lift_time = float(scene.data.time - lift_start_time)
                    phase = PHASE_HOLDING
                    status = PHASE_HOLDING
                    phase_reached = PHASE_HOLDING
                    hold_reference_position = bottle.position.copy()
                    hold_reference_quaternion = bottle.quaternion.copy()
                    stable_steps = 0
                    if verbose:
                        print(
                            f"phase: {PHASE_LIFTING} -> {PHASE_HOLDING} "
                            f"lift={lift_height:.5f}m lift_time={lift_time:.3f}s "
                            f"base_lift={base_position:.5f}m"
                        )
            record_step(
                contacts,
                telemetry,
                step_phase=phase,
                frame_index=len(frames) - 1,
                q_ref=final_frame.q_ref,
                terminal=status == PHASE_FAILED or phase == PHASE_HOLDING,
            )
            pace_viewer()
            global_step += 1
            if phase in {PHASE_HOLDING, PHASE_FAILED}:
                break
        if phase == PHASE_LIFTING:
            status = PHASE_FAILED
            phase = PHASE_FAILED
            reason = "LIFT_THRESHOLD_NOT_REACHED"
            if verbose:
                print(
                    f"phase: {PHASE_LIFTING} -> {PHASE_FAILED} "
                    f"reason={reason} max_lift={tracker.maximum_lift_height:.5f}m"
                )

    if status != PHASE_FAILED and phase == PHASE_HOLDING:
        final_frame = frames[-1]
        required_stable_steps = max(1, int(round(hold_duration / timestep)))
        timeout_steps = max(
            required_stable_steps,
            int(round(hold_timeout / timestep)),
        )
        for _ in range(timeout_steps):
            telemetry, contacts = _step_target(
                scene,
                final_frame.q_ref,
                kp=kp,
                kd=kd,
                base_lift_target=base_lift_height,
            )
            bottle = scene.bottle_state()
            assert z_reference is not None
            lift_height = float(bottle.position[2] - z_reference)
            sample_tactile(
                PHASE_HOLDING,
                final_frame.q_ref,
                telemetry,
                frame_index=len(frames) - 1,
                source_index=final_frame.source_index,
            )
            hard_failure = _hard_failure_reason(scene, contacts, thresholds=thresholds)
            if hold_reference_position is None:
                hold_reference_position = bottle.position.copy()
                hold_reference_quaternion = bottle.quaternion.copy()
            assert hold_reference_quaternion is not None
            tracker.update(
                contacts,
                bottle,
                lift_height=lift_height,
                include_minima=True,
                hold_reference_position=hold_reference_position,
                hold_reference_quaternion=hold_reference_quaternion,
            )
            last_issues = _stable_issues(
                contacts,
                bottle,
                thresholds=thresholds,
                bottle_reference_position=hold_reference_position,
                bottle_reference_quaternion=hold_reference_quaternion,
                maximum_retarget_loss=maximum_retarget_loss,
            )
            if lift_height < minimum_lift_height:
                last_issues.append("LIFT_HEIGHT_BELOW_THRESHOLD")
            if hard_failure is not None:
                status = PHASE_FAILED
                phase = PHASE_FAILED
                reason = hard_failure
            elif last_issues:
                maximum_stable_steps = max(maximum_stable_steps, stable_steps)
                stable_steps = 0
                hold_reference_position = None
                hold_reference_quaternion = None
            else:
                stable_steps += 1
                maximum_stable_steps = max(maximum_stable_steps, stable_steps)
                if stable_steps >= required_stable_steps:
                    status = PHASE_SUCCESS
                    phase = PHASE_SUCCESS
                    phase_reached = PHASE_SUCCESS
                    reason = "LIFT_AND_STABLE_HOLD_COMPLETED"
            record_step(
                contacts,
                telemetry,
                step_phase=phase,
                frame_index=len(frames) - 1,
                q_ref=final_frame.q_ref,
                terminal=status in {PHASE_SUCCESS, PHASE_FAILED},
            )
            pace_viewer()
            global_step += 1
            if status in {PHASE_SUCCESS, PHASE_FAILED}:
                break
        if phase == PHASE_HOLDING:
            status = PHASE_FAILED
            phase = PHASE_FAILED
            reason = "FIVE_SECOND_HOLD_NOT_ACHIEVED"

    if status == PHASE_FAILED and phase_reached == PHASE_GRASPING:
        final_tracking_error = float(last_row.get("maximum_tracking_error", 0.0)) if last_row else 0.0
        saturated_actuators = int(last_row.get("saturated_actuators", 0)) if last_row else 0
        if maximum_retarget_loss > thresholds.max_retarget_loss:
            reason = "RETARGETING_ERROR"
        elif final_target_limit_count > 0 and final_tracking_error > thresholds.max_tracking_error:
            reason = "JOINT_LIMITED_RETARGETING"
        elif saturated_actuators > 0 and final_tracking_error > thresholds.max_tracking_error:
            reason = "ACTUATOR_FORCE_INSUFFICIENT"
        elif final_tracking_error > thresholds.max_tracking_error:
            reason = "JOINT_TRACKING_ERROR"
        elif last_issues:
            reason = last_issues[0]
        elif not reason:
            reason = "GRASP_NOT_ESTABLISHED"

    warnings: list[str] = []
    if last_row and float(last_row.get("maximum_tracking_error", 0.0)) > thresholds.max_tracking_error:
        warnings.append("JOINT_TRACKING_ERROR")
    if last_row and int(last_row.get("saturated_actuators", 0)) > 0:
        warnings.append("ACTUATOR_SATURATION")
    if last_row and int(last_row.get("joint_limit_hits", 0)) > 0:
        warnings.append("JOINT_LIMIT_CONTACT")
    if final_target_limit_count > 0:
        warnings.append("RETARGET_TARGET_NEAR_LIMIT")

    if last_row:
        last_row = dict(last_row)
        last_row["status"] = status
        last_row["reason"] = reason
        last_row["phase_reached"] = phase_reached
        last_row["grasp_completed"] = grasp_completed_time is not None
        last_row["grasp_completed_time"] = grasp_completed_time
        last_row["lift_started"] = lift_start_time is not None
        last_row["lift_started_time"] = lift_start_time
        last_row["base_lift_completed"] = base_lift_completed
        last_row["base_lift_completed_time"] = base_lift_completed_time
        last_row["maximum_lift_height"] = tracker.maximum_lift_height
        last_row["lift_time"] = lift_time
        last_row["maximum_stable_hold_time"] = maximum_stable_steps * timestep
        last_row["warnings"] = warnings
        last_row["target_limit_count"] = final_target_limit_count
        last_row["maximum_retarget_loss"] = maximum_retarget_loss
        if not metrics_rows or metrics_rows[-1] != last_row:
            metrics_rows.append(last_row)
    return EvaluationResult(
        success=status == PHASE_SUCCESS,
        status=status,
        reason=reason,
        simulation_time=float(scene.data.time),
        stable_hold_time=stable_steps * timestep,
        maximum_stable_hold_time=maximum_stable_steps * timestep,
        phase_reached=phase_reached,
        maximum_lift_height=tracker.maximum_lift_height,
        final_bottle_height=float(scene.bottle_state().position[2]),
        grasp_completed=grasp_completed_time is not None,
        grasp_completed_time=grasp_completed_time,
        lift_started=lift_start_time is not None,
        lift_started_time=lift_start_time,
        base_lift_completed=base_lift_completed,
        base_lift_completed_time=base_lift_completed_time,
        lift_threshold_reached=lift_threshold_reached,
        lift_time=lift_time,
        minimum_contact_points=int(tracker.minimum_contact_points or 0),
        minimum_distinct_fingers=int(tracker.minimum_distinct_fingers or 0),
        minimum_normal_force=float(tracker.minimum_normal_force or 0.0),
        maximum_linear_speed=tracker.maximum_linear_speed,
        maximum_angular_speed=tracker.maximum_angular_speed,
        maximum_hold_position_drift=tracker.maximum_hold_position_drift,
        maximum_orientation_drift=tracker.maximum_orientation_drift,
        maximum_penetration=tracker.maximum_penetration,
        minimum_retargeting_loss=minimum_retargeting_loss,
        floor_contact_detected=tracker.floor_contact_detected,
        support_contact_detected=tracker.support_contact_detected,
        warnings=tuple(warnings),
        metrics_rows=metrics_rows,
        final_metrics=last_row,
    )


def _json_ready(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def parse_randomization(value: str) -> tuple[str, ...]:
    """Parse a comma-separated subset of `none`, `friction`, and `mass`."""

    normalized = tuple(
        item.strip().lower()
        for item in value.split(",")
        if item.strip()
    )
    if not normalized or normalized == ("none",):
        return ()
    if "none" in normalized:
        raise ValueError("--randomization none cannot be combined with other modes")
    unknown = set(normalized) - {"friction", "mass"}
    if unknown:
        raise ValueError(
            "Unsupported randomization mode(s): " + ", ".join(sorted(unknown))
        )
    return tuple(mode for mode in ("friction", "mass") if mode in normalized)


def sample_randomized_trial_specs(
    *,
    trials: int,
    seed: int,
    randomization: tuple[str, ...],
    baseline_friction: float,
    baseline_mass: float,
    friction_range: tuple[float, float],
    mass_range: tuple[float, float],
) -> tuple[RandomizedTrialSpec, ...]:
    """Sample a reproducible plan once before any MuJoCo trial is created."""

    if trials <= 0:
        raise ValueError("trials must be positive")
    _validate_random_range("friction", friction_range)
    _validate_random_range("mass", mass_range)
    if baseline_friction <= 0 or baseline_mass <= 0:
        raise ValueError("baseline friction and mass must be positive")

    rng = np.random.default_rng(seed)
    specs: list[RandomizedTrialSpec] = []
    for trial_index in range(trials):
        friction = (
            float(rng.uniform(*friction_range))
            if "friction" in randomization
            else float(baseline_friction)
        )
        mass = (
            float(rng.uniform(*mass_range))
            if "mass" in randomization
            else float(baseline_mass)
        )
        specs.append(
            RandomizedTrialSpec(
                trial_index=trial_index,
                seed=seed,
                randomization=randomization,
                sliding_friction=friction,
                bottle_mass=mass,
            )
        )
    return tuple(specs)


def _q_ref_sha256(frames: list[RetargetedFrame]) -> str:
    """Identify the exact retargeted command sequence shared by all trials."""

    if not frames:
        raise ValueError("At least one retargeted frame is required")
    sequence = np.ascontiguousarray(
        np.stack([frame.q_ref for frame in frames]).astype(np.float32, copy=False)
    )
    return hashlib.sha256(sequence.tobytes()).hexdigest()


def _geometry_signature(config: SceneConfig) -> tuple[tuple[float, ...], ...]:
    """Return the physical terms that randomization is forbidden to change."""

    return (
        tuple(float(value) for value in config.hand_position),
        tuple(float(value) for value in config.hand_quaternion),
        tuple(float(value) for value in config.bottle_position),
        tuple(float(value) for value in config.bottle_quaternion),
    )


def _validate_trial_geometry(
    base_scene_config: SceneConfig,
    trial_scene_config: SceneConfig,
) -> None:
    if _geometry_signature(base_scene_config) != _geometry_signature(trial_scene_config):
        raise RuntimeError(
            "Randomization changed fixed hand/bottle geometry; only friction and mass "
            "may vary in this experiment"
        )


def _tactile_trial_metadata(
    *,
    trial_spec: RandomizedTrialSpec,
    scene_config: SceneConfig,
    result: EvaluationResult,
    q_ref_sha256: str,
    source_path: Path,
    retarget_metadata: Mapping[str, object],
) -> dict[str, object]:
    return {
        "global_seed": trial_spec.seed,
        "trial_index": trial_spec.trial_index,
        "trial_seed": None,
        "randomization": list(trial_spec.randomization),
        "friction": trial_spec.sliding_friction,
        "object_mass": trial_spec.bottle_mass,
        "initial_hand_position": scene_config.hand_position,
        "initial_hand_quaternion_wxyz": scene_config.hand_quaternion,
        "initial_bottle_position": scene_config.bottle_position,
        "initial_bottle_quaternion_wxyz": scene_config.bottle_quaternion,
        "q_ref_sha256": q_ref_sha256,
        "q_ref_source": str(source_path),
        "retargeting": dict(retarget_metadata),
        "support_enabled": scene_config.bottle_support,
        "support_released_before_hold": True,
        "grasp_status": result.status,
        "grasp_reason": result.reason,
        "episode_length": result.simulation_time,
    }


def run_randomized_trial(
    trial_spec: RandomizedTrialSpec,
    *,
    retargeted_frames: list[RetargetedFrame],
    base_scene_config: SceneConfig,
    evaluation_kwargs: Mapping[str, object],
    write_trial_outputs: bool,
    trial_output_directory: Path | None,
    source_path: Path,
    retarget_metadata: Mapping[str, object],
    thresholds: SuccessThresholds,
    command_joint_names: list[str],
    tactile_episode_config: TactileEpisodeConfig | None = None,
    viewer: bool = False,
) -> RandomizedTrialResult:
    """Run one fresh physical trial with an unchanged grasp geometry/q_ref."""

    if tactile_episode_config is None:
        tactile_episode_config = TactileEpisodeConfig()
    trial_config = replace(
        base_scene_config,
        bottle_mass=trial_spec.bottle_mass,
        sliding_friction=(
            trial_spec.sliding_friction
            if "friction" in trial_spec.randomization
            else None
        ),
    )
    _validate_trial_geometry(base_scene_config, trial_config)
    q_ref_sha256 = _q_ref_sha256(retargeted_frames)
    tactile_summary: dict[str, object] | None = None
    tactile_artifacts = None

    def run_evaluation(
        scene: Dex5PhysicsScene,
        environment: Dex5GraspEnvironment | None,
    ) -> EvaluationResult:
        if viewer:
            mujoco_viewer = importlib.import_module("mujoco.viewer")
            with mujoco_viewer.launch_passive(scene.model, scene.data) as scene_viewer:
                scene_viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
                scene_viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
                if environment is not None:
                    return environment.run_baseline_episode(
                        retargeted_frames,
                        evaluation_kwargs=evaluation_kwargs,
                        viewer=scene_viewer,
                    )
                return evaluate_grasp(
                    scene,
                    retargeted_frames,
                    viewer=scene_viewer,
                    **dict(evaluation_kwargs),
                )
        if environment is not None:
            return environment.run_baseline_episode(
                retargeted_frames,
                evaluation_kwargs=evaluation_kwargs,
            )
        return evaluate_grasp(scene, retargeted_frames, **dict(evaluation_kwargs))

    if tactile_episode_config is None:
        with Dex5PhysicsScene.create(trial_config) as scene:
            result = run_evaluation(scene, None)
            if write_trial_outputs:
                if trial_output_directory is None:
                    raise ValueError(
                        "trial_output_directory is required when writing trial outputs"
                    )
                _write_outputs(
                    trial_output_directory,
                    retargeted_frames,
                    result,
                    source_path=source_path,
                    retarget_metadata=dict(retarget_metadata),
                    scene_config=trial_config,
                    thresholds=thresholds,
                    command_joint_names=command_joint_names,
                )
    else:
        if trial_output_directory is None:
            raise ValueError(
                "trial_output_directory is required for tactile randomized trials"
            )
        with Dex5GraspEnvironment.create(
            trial_config,
            tactile_config=tactile_episode_config,
            enable_logger=True,
        ) as environment:
            result = run_evaluation(environment.scene, environment)
            _write_outputs(
                trial_output_directory,
                retargeted_frames,
                result,
                source_path=source_path,
                retarget_metadata=dict(retarget_metadata),
                scene_config=trial_config,
                thresholds=thresholds,
                command_joint_names=command_joint_names,
            )
            tactile_artifacts, tactile_summary = environment.save_tactile_artifacts(
                trial_output_directory,
                metadata=_tactile_trial_metadata(
                    trial_spec=trial_spec,
                    scene_config=trial_config,
                    result=result,
                    q_ref_sha256=q_ref_sha256,
                    source_path=source_path,
                    retarget_metadata=retarget_metadata,
                ),
            )

    tactile_dimensions = (
        tactile_summary.get("observation_dimensions", {})
        if tactile_summary is not None
        else {}
    )
    return RandomizedTrialResult(
        trial_index=trial_spec.trial_index,
        seed=trial_spec.seed,
        global_seed=trial_spec.seed,
        trial_seed=None,
        randomization=",".join(trial_spec.randomization) or "none",
        friction=trial_spec.sliding_friction,
        mass=trial_spec.bottle_mass,
        sliding_friction=trial_spec.sliding_friction,
        bottle_mass=trial_spec.bottle_mass,
        success=result.success,
        status=result.status,
        failure_reason="" if result.success else result.reason,
        phase_reached=result.phase_reached,
        stable_hold_time=result.stable_hold_time,
        maximum_stable_hold_time=result.maximum_stable_hold_time,
        maximum_lift_height=result.maximum_lift_height,
        lift_threshold_reached=result.lift_threshold_reached,
        lift_time=result.lift_time,
        grasp_completed=result.grasp_completed,
        base_lift_completed=result.base_lift_completed,
        minimum_contact_points=result.minimum_contact_points,
        minimum_distinct_fingers=result.minimum_distinct_fingers,
        minimum_normal_force=result.minimum_normal_force,
        maximum_normal_force=_maximum_normal_force(result.metrics_rows),
        maximum_tactile_normal_force=(
            float(tactile_summary["maximum_total_normal_force"])
            if tactile_summary is not None
            else 0.0
        ),
        maximum_tangential_force=(
            float(tactile_summary["maximum_total_tangential_force"])
            if tactile_summary is not None
            else _maximum_metric(result.metrics_rows, "total_tangential_force")
        ),
        maximum_friction_ratio=(
            float(tactile_summary["maximum_friction_ratio"])
            if tactile_summary is not None
            else 0.0
        ),
        slip_events=(
            int(tactile_summary["slip_events"])
            if tactile_summary is not None
            else 0
        ),
        maximum_object_velocity=(
            float(tactile_summary["maximum_object_velocity"])
            if tactile_summary is not None
            else result.maximum_linear_speed
        ),
        maximum_object_displacement=(
            float(tactile_summary["maximum_object_displacement"])
            if tactile_summary is not None
            else 0.0
        ),
        maximum_tracking_error=_maximum_metric(
            result.metrics_rows,
            "maximum_tracking_error",
        ),
        maximum_torque=(
            float(tactile_summary["maximum_torque"])
            if tactile_summary is not None
            else 0.0
        ),
        maximum_linear_speed=result.maximum_linear_speed,
        maximum_angular_speed=result.maximum_angular_speed,
        maximum_penetration=result.maximum_penetration,
        floor_contact_detected=result.floor_contact_detected,
        support_contact_detected=result.support_contact_detected,
        episode_length=result.simulation_time,
        q_ref_sha256=q_ref_sha256,
        initial_hand_position=tuple(trial_config.hand_position),
        initial_hand_quaternion_wxyz=tuple(trial_config.hand_quaternion),
        initial_bottle_position=tuple(trial_config.bottle_position),
        initial_bottle_quaternion_wxyz=tuple(trial_config.bottle_quaternion),
        tactile_sample_count=(
            int(tactile_summary["sample_count"])
            if tactile_summary is not None
            else 0
        ),
        tactile_dim=(
            int(tactile_dimensions["tactile"])
            if tactile_dimensions
            else None
        ),
        proprioception_dim=(
            int(tactile_dimensions["proprioception"])
            if tactile_dimensions
            else None
        ),
        retargeting_view_dim=(
            int(tactile_dimensions["retargeting_view"])
            if tactile_dimensions
            else None
        ),
        object_dim=(int(tactile_dimensions["object"]) if tactile_dimensions else None),
        combined_observation_dim=(
            int(tactile_dimensions["combined"])
            if tactile_dimensions
            else None
        ),
        tactile_observation_interval=(
            tactile_episode_config.observation_interval
            if tactile_episode_config is not None
            else None
        ),
        observations_finite=(
            bool(tactile_summary["observations_finite"])
            if tactile_summary is not None
            else None
        ),
        trial_output_directory=trial_output_directory if write_trial_outputs else None,
        tactile_output_directory=(
            trial_output_directory if tactile_summary is not None else None
        ),
        tactile_csv_path=(
            tactile_artifacts.csv_path if tactile_artifacts is not None else None
        ),
        tactile_npz_path=(
            tactile_artifacts.npz_path if tactile_artifacts is not None else None
        ),
        tactile_summary_path=(
            tactile_artifacts.summary_path if tactile_artifacts is not None else None
        ),
        raw_contacts_path=(
            tactile_artifacts.raw_contacts_path if tactile_artifacts is not None else None
        ),
    )


def run_randomized_evaluation(
    *,
    trial_specs: tuple[RandomizedTrialSpec, ...],
    retargeted_frames: list[RetargetedFrame],
    base_scene_config: SceneConfig,
    evaluation_kwargs: Mapping[str, object],
    output_directory: Path,
    write_trial_outputs: bool,
    source_path: Path,
    retarget_metadata: Mapping[str, object],
    thresholds: SuccessThresholds,
    command_joint_names: list[str],
    friction_edges: tuple[float, ...],
    mass_edges: tuple[float, ...],
    tactile_episode_config: TactileEpisodeConfig | None = None,
    progress: Callable[[RandomizedTrialResult], None] | None = None,
    viewer: bool = False,
) -> RandomizedEvaluationResult:
    """Evaluate independent trials and aggregate physical robustness metrics."""

    if not trial_specs:
        raise ValueError("At least one randomized trial specification is required")
    if viewer and len(trial_specs) != 1:
        raise ValueError("Viewer debugging is supported only for one randomized trial")
    if tactile_episode_config is None:
        tactile_episode_config = TactileEpisodeConfig()
    output_directory.mkdir(parents=True, exist_ok=True)
    write_trial_outputs = write_trial_outputs or tactile_episode_config is not None
    results: list[RandomizedTrialResult] = []
    for trial_spec in trial_specs:
        trial_directory = (
            output_directory / "trials" / f"trial_{trial_spec.trial_index + 1:04d}"
            if write_trial_outputs
            else None
        )
        trial_result = run_randomized_trial(
            trial_spec,
            retargeted_frames=retargeted_frames,
            base_scene_config=base_scene_config,
            evaluation_kwargs=evaluation_kwargs,
            write_trial_outputs=write_trial_outputs,
            trial_output_directory=trial_directory,
            source_path=source_path,
            retarget_metadata=retarget_metadata,
            thresholds=thresholds,
            command_joint_names=command_joint_names,
            tactile_episode_config=tactile_episode_config,
            viewer=viewer,
        )
        results.append(trial_result)
        if progress is not None:
            progress(trial_result)

    geometry_signatures = {
        (
            result.initial_hand_position,
            result.initial_hand_quaternion_wxyz,
            result.initial_bottle_position,
            result.initial_bottle_quaternion_wxyz,
        )
        for result in results
    }
    if len(geometry_signatures) != 1:
        raise RuntimeError("Initial hand/bottle geometry changed across randomized trials")
    if next(iter(geometry_signatures)) != _geometry_signature(base_scene_config):
        raise RuntimeError("Trial geometry no longer matches the configured initial geometry")
    if len({result.q_ref_sha256 for result in results}) != 1:
        raise RuntimeError("q_ref sequence changed across randomized trials")
    if tactile_episode_config is not None:
        dimensions = {
            (
                result.tactile_dim,
                result.proprioception_dim,
                result.retargeting_view_dim,
                result.object_dim,
                result.combined_observation_dim,
            )
            for result in results
        }
        if len(dimensions) != 1 or None in next(iter(dimensions)):
            raise RuntimeError("Tactile observation dimensions changed across trials")
        if any(not result.observations_finite for result in results):
            raise RuntimeError("A randomized tactile trial produced a non-finite observation")

    success_count = sum(result.success for result in results)
    failure_count = len(results) - success_count
    failure_reasons = dict(
        sorted(
            Counter(
                result.failure_reason
                for result in results
                if result.failure_reason
            ).items()
        )
    )
    return RandomizedEvaluationResult(
        seed=trial_specs[0].seed,
        randomization=trial_specs[0].randomization,
        trials=tuple(results),
        success_count=success_count,
        failure_count=failure_count,
        success_rate=success_count / len(results),
        failure_rate=failure_count / len(results),
        failure_reasons=failure_reasons,
        friction_bins=tuple(_bin_trial_results(results, "sliding_friction", friction_edges)),
        mass_bins=tuple(_bin_trial_results(results, "bottle_mass", mass_edges)),
    )


def _validate_random_range(name: str, values: tuple[float, float]) -> None:
    lower, upper = values
    if lower <= 0 or upper <= 0 or upper < lower:
        raise ValueError(f"{name} range must contain positive values with min <= max")


def _maximum_normal_force(metrics_rows: list[dict[str, object]]) -> float:
    return _maximum_metric(metrics_rows, "total_normal_force")


def _maximum_metric(metrics_rows: list[dict[str, object]], key: str) -> float:
    return max(
        (float(row.get(key, 0.0)) for row in metrics_rows),
        default=0.0,
    )


def _bin_trial_results(
    results: list[RandomizedTrialResult],
    field_name: str,
    edges: tuple[float, ...],
) -> list[dict[str, object]]:
    if len(edges) < 2 or any(right <= left for left, right in zip(edges, edges[1:])):
        raise ValueError("Bin edges must contain at least two strictly increasing values")
    bins: list[dict[str, object]] = []
    for index, (lower, upper) in enumerate(zip(edges, edges[1:])):
        in_bin = [
            result
            for result in results
            if lower <= float(getattr(result, field_name))
            and (
                float(getattr(result, field_name)) < upper
                or (index == len(edges) - 2 and float(getattr(result, field_name)) <= upper)
            )
        ]
        successes = sum(result.success for result in in_bin)
        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "trials": len(in_bin),
                "successes": successes,
                "failures": len(in_bin) - successes,
                "success_rate": successes / len(in_bin) if in_bin else None,
                "failure_reasons": dict(
                    sorted(
                        Counter(
                            result.failure_reason
                            for result in in_bin
                            if result.failure_reason
                        ).items()
                    )
                ),
            }
        )
    return bins


def _parse_bin_edges(value: str, *, name: str) -> tuple[float, ...]:
    try:
        edges = tuple(float(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"{name} bins must be comma-separated numeric edges"
        ) from error
    if len(edges) < 2 or any(right <= left for left, right in zip(edges, edges[1:])):
        raise argparse.ArgumentTypeError(
            f"{name} bins must contain at least two strictly increasing values"
        )
    return edges


def _write_randomized_outputs(
    output_directory: Path,
    batch_result: RandomizedEvaluationResult,
    *,
    trial_specs: tuple[RandomizedTrialSpec, ...],
    base_scene_config: SceneConfig,
    thresholds: SuccessThresholds,
    retarget_metadata: Mapping[str, object],
    q_ref_path: Path,
    friction_range: tuple[float, float],
    mass_range: tuple[float, float],
) -> tuple[Path, Path, Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    trials_path = output_directory / "randomized_grasp_trials.csv"
    trials_alias_path = output_directory / "trials.csv"
    summary_path = output_directory / "randomized_grasp_summary.json"
    experiment_summary_path = output_directory / "experiment_summary.json"
    bins_path = output_directory / "randomized_grasp_bins.csv"
    rows = [_json_ready(asdict(result)) for result in batch_result.trials]
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with trials_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    shutil.copyfile(trials_path, trials_alias_path)

    bin_rows: list[dict[str, object]] = []
    for parameter, bins in (("friction", batch_result.friction_bins), ("mass", batch_result.mass_bins)):
        for bin_result in bins:
            bin_rows.append(
                {
                    "parameter": parameter,
                    "lower": bin_result["lower"],
                    "upper": bin_result["upper"],
                    "trials": bin_result["trials"],
                    "successes": bin_result["successes"],
                    "failures": bin_result["failures"],
                    "success_rate": bin_result["success_rate"],
                    "failure_reasons": json.dumps(bin_result["failure_reasons"], sort_keys=True),
                }
            )
    with bins_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(bin_rows[0]))
        writer.writeheader()
        writer.writerows(bin_rows)

    observation_interval = batch_result.trials[0].tactile_observation_interval
    summary = {
        "seed": batch_result.seed,
        "trials": len(batch_result.trials),
        "total_trials": len(batch_result.trials),
        "randomization": batch_result.randomization,
        "friction_range": friction_range,
        "mass_range": mass_range,
        "sampled_statistics": {
            "friction": _sampled_statistics(
                [trial.sliding_friction for trial in batch_result.trials]
            ),
            "mass": _sampled_statistics(
                [trial.bottle_mass for trial in batch_result.trials]
            ),
        },
        "initial_hand_position": base_scene_config.hand_position,
        "initial_hand_quaternion_wxyz": base_scene_config.hand_quaternion,
        "initial_bottle_position": base_scene_config.bottle_position,
        "initial_bottle_quaternion_wxyz": base_scene_config.bottle_quaternion,
        "baseline_scene": asdict(base_scene_config),
        "thresholds": asdict(thresholds),
        "retargeting": dict(retarget_metadata),
        "q_ref_sequence": q_ref_path,
        "q_ref_sha256": batch_result.trials[0].q_ref_sha256,
        "geometry_consistent_across_trials": True,
        "q_ref_consistent_across_trials": True,
        "observation_dimensions": {
            "tactile": batch_result.trials[0].tactile_dim,
            "proprioception": batch_result.trials[0].proprioception_dim,
            "retargeting_view": batch_result.trials[0].retargeting_view_dim,
            "object": batch_result.trials[0].object_dim,
            "combined": batch_result.trials[0].combined_observation_dim,
        },
        "tactile_enabled": batch_result.trials[0].tactile_dim is not None,
        "physics_timestep": base_scene_config.timestep,
        "tactile_observation_interval": observation_interval,
        "tactile_observation_hz": (
            1.0 / (base_scene_config.timestep * observation_interval)
            if observation_interval is not None
            else None
        ),
        "observations_finite": all(
            result.observations_finite is not False for result in batch_result.trials
        ),
        "successes": batch_result.success_count,
        "successful_trials": batch_result.success_count,
        "failures": batch_result.failure_count,
        "failed_trials": batch_result.failure_count,
        "success_rate": batch_result.success_rate,
        "failure_rate": batch_result.failure_rate,
        "failure_reasons": batch_result.failure_reasons,
        "friction_bins": batch_result.friction_bins,
        "mass_bins": batch_result.mass_bins,
        "sampled_trials": [asdict(trial_spec) for trial_spec in trial_specs],
        "artifacts": {
            "trial_results_csv": trials_path,
            "trials_csv": trials_alias_path,
            "binned_results_csv": bins_path,
            "experiment_summary_json": experiment_summary_path,
            "trial_directories": [
                result.trial_output_directory
                for result in batch_result.trials
                if result.trial_output_directory is not None
            ],
        },
    }
    summary_text = json.dumps(_json_ready(summary), indent=2)
    summary_path.write_text(summary_text, encoding="utf-8")
    experiment_summary_path.write_text(summary_text, encoding="utf-8")
    return trials_path, summary_path, bins_path


def _sampled_statistics(values: list[float]) -> dict[str, float]:
    values_array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(values_array.min()),
        "maximum": float(values_array.max()),
        "mean": float(values_array.mean()),
    }


def _print_randomized_summary(batch_result: RandomizedEvaluationResult) -> None:
    print("=" * 40)
    print("Randomized Dex5 Grasp Evaluation")
    print("=" * 40)
    print(f"Seed:              {batch_result.seed}")
    print(f"Trials:            {len(batch_result.trials)}")
    print(f"Randomization:     {','.join(batch_result.randomization) or 'none'}")
    print(f"Successful:        {batch_result.success_count}")
    print(f"Failed:            {batch_result.failure_count}")
    print(f"Success rate:      {batch_result.success_rate * 100.0:.1f}%")
    print(f"Failure rate:      {batch_result.failure_rate * 100.0:.1f}%")
    friction_stats = _sampled_statistics(
        [trial.sliding_friction for trial in batch_result.trials]
    )
    mass_stats = _sampled_statistics([trial.bottle_mass for trial in batch_result.trials])
    print(
        "Sampled friction: "
        f"min={friction_stats['minimum']:.4f} "
        f"max={friction_stats['maximum']:.4f} "
        f"mean={friction_stats['mean']:.4f}"
    )
    print(
        "Sampled mass:     "
        f"min={mass_stats['minimum']:.4f}kg "
        f"max={mass_stats['maximum']:.4f}kg "
        f"mean={mass_stats['mean']:.4f}kg"
    )
    print("Failure reasons:")
    if batch_result.failure_reasons:
        for reason, count in batch_result.failure_reasons.items():
            print(f"  {reason}: {count}")
    else:
        print("  none")


def _print_bin_summary(label: str, bins: tuple[dict[str, object], ...]) -> None:
    print(f"{label} ranges:")
    for bin_result in bins:
        rate = bin_result["success_rate"]
        rate_text = "n/a" if rate is None else f"{float(rate) * 100.0:.1f}%"
        print(
            f"  {float(bin_result['lower']):.3f}-{float(bin_result['upper']):.3f}: "
            f"trials={bin_result['trials']} successes={bin_result['successes']} "
            f"rate={rate_text}"
        )


def _write_outputs(
    output_directory: Path,
    frames: list[RetargetedFrame],
    result: EvaluationResult,
    *,
    source_path: Path,
    retarget_metadata: dict[str, object],
    scene_config: SceneConfig,
    thresholds: SuccessThresholds,
    command_joint_names: list[str],
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    q_ref_path = output_directory / "q_ref_sequence.npy"
    metrics_path = output_directory / "grasp_metrics.csv"
    summary_path = output_directory / "grasp_summary.json"
    np.save(q_ref_path, np.stack([frame.q_ref for frame in frames]).astype(np.float32))

    if result.metrics_rows:
        fieldnames = list(
            dict.fromkeys(
                key
                for row in result.metrics_rows
                for key in row
            )
        )
        with metrics_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(result.metrics_rows)

    summary = {
        "success": result.success,
        "status": result.status,
        "reason": result.reason,
        "failure_reason": None if result.success else result.reason,
        "phase_reached": result.phase_reached,
        "grasp_completed": result.grasp_completed,
        "grasp_completed_time": result.grasp_completed_time,
        "lift_started": result.lift_started,
        "lift_started_time": result.lift_started_time,
        "base_lift_completed": result.base_lift_completed,
        "base_lift_completed_time": result.base_lift_completed_time,
        "simulation_time": result.simulation_time,
        "maximum_lift_height": result.maximum_lift_height,
        "final_bottle_height": result.final_bottle_height,
        "lift_threshold_reached": result.lift_threshold_reached,
        "lift_time": result.lift_time,
        "hold_duration": result.stable_hold_time,
        "stable_hold_time": result.stable_hold_time,
        "maximum_stable_hold_time": result.maximum_stable_hold_time,
        "minimum_contact_points": result.minimum_contact_points,
        "minimum_distinct_fingers": result.minimum_distinct_fingers,
        "minimum_normal_force": result.minimum_normal_force,
        "maximum_linear_speed": result.maximum_linear_speed,
        "maximum_angular_speed": result.maximum_angular_speed,
        "maximum_hold_position_drift": result.maximum_hold_position_drift,
        "maximum_orientation_drift": result.maximum_orientation_drift,
        "maximum_penetration": result.maximum_penetration,
        "minimum_retargeting_loss": result.minimum_retargeting_loss,
        "floor_contact_detected": result.floor_contact_detected,
        "support_contact_detected": result.support_contact_detected,
        "warnings": result.warnings,
        "oakink_path": source_path,
        "retargeting": retarget_metadata,
        "retarget_losses": [frame.loss for frame in frames],
        "command_joint_names": command_joint_names,
        "scene": asdict(scene_config),
        "thresholds": asdict(thresholds),
        "final_metrics": result.final_metrics,
        "artifacts": {
            "q_ref_sequence": q_ref_path,
            "metrics_csv": metrics_path,
        },
    }
    summary_path.write_text(json.dumps(_json_ready(summary), indent=2), encoding="utf-8")
    print(f"q_ref sequence: {q_ref_path}")
    print(f"metrics CSV:    {metrics_path}")
    print(f"summary JSON:   {summary_path}")


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an OakInk/MANO grasp on a torque-controlled Dex5 hand in MuJoCo."
    )
    parser.add_argument("--oakink-hand", type=Path, default=Path(r"D:\OakInk\hand_param.pkl"))
    parser.add_argument("--mano-root", type=Path, default=Path(r"D:\MANO"))
    parser.add_argument("--side", choices=("right", "left"), default="right")
    parser.add_argument("--urdf", type=Path, default=None)
    parser.add_argument("--pose-format", choices=("auto", "axis-angle", "quaternion"), default="auto")
    parser.add_argument("--quat-order", choices=("wxyz", "xyzw"), default="wxyz")
    parser.add_argument("--frame-stride", type=_positive_int, default=1)
    parser.add_argument("--max-frames", type=_positive_int, default=None)
    parser.add_argument("--keep-global-orient", action="store_true")
    parser.add_argument(
        "--calibration",
        choices=("neutral", "none"),
        default="none",
        help="none: palm-landmark alignment inside the retargeter. neutral: older fit of neutral-pose fingertips to the open Dex5.",
    )
    parser.add_argument("--retarget-scale", type=_positive_float, default=None)
    parser.add_argument("--retarget-steps", type=_positive_int, default=200)
    parser.add_argument("--retarget-lr", type=_positive_float, default=0.04)
    parser.add_argument("--smooth-weight", type=_nonnegative_float, default=1e-3)

    parser.add_argument("--bottle-position", type=float, nargs=3, default=(0.01, 0.035, 0.01))
    parser.add_argument("--bottle-quaternion", type=float, nargs=4, default=(1.0, 0.0, 0.0, 0.0))
    parser.add_argument("--bottle-radius", type=_positive_float, default=0.024)
    parser.add_argument("--bottle-height", type=_positive_float, default=0.120)
    parser.add_argument("--bottle-mass", type=_positive_float, default=0.060)
    parser.add_argument("--no-bottle-support", dest="bottle_support", action="store_false")
    parser.set_defaults(bottle_support=True)
    parser.add_argument("--support-radius", type=_positive_float, default=0.120)
    parser.add_argument("--support-half-height", type=_positive_float, default=0.005)
    parser.add_argument("--friction", type=_positive_float, nargs=3, default=(1.2, 0.02, 0.001))
    parser.add_argument("--floor-z", type=float, default=-0.180)
    parser.add_argument("--gravity", type=float, default=-9.81)
    parser.add_argument("--timestep", type=_positive_float, default=0.001)
    parser.add_argument("--hand-position", type=float, nargs=3, default=DEFAULT_HAND_POSITION)
    parser.add_argument("--hand-quaternion", type=float, nargs=4, default=DEFAULT_HAND_QUATERNION)
    parser.add_argument("--movable-base", dest="movable_base", action="store_true")
    parser.add_argument("--fixed-base", dest="movable_base", action="store_false")
    parser.set_defaults(movable_base=True)
    parser.add_argument("--base-lift-height", type=_positive_float, default=DEFAULT_BASE_LIFT_HEIGHT)
    parser.add_argument("--base-lift-speed", type=_positive_float, default=DEFAULT_BASE_LIFT_SPEED)
    parser.add_argument("--base-lift-kp", type=_positive_float, default=DEFAULT_BASE_LIFT_KP)
    parser.add_argument("--base-lift-kd", type=_nonnegative_float, default=DEFAULT_BASE_LIFT_KD)
    parser.add_argument("--base-lift-force-limit", type=_positive_float, default=DEFAULT_BASE_LIFT_FORCE_LIMIT)
    parser.add_argument(
        "--base-lift-completion-tolerance",
        type=_nonnegative_float,
        default=DEFAULT_BASE_LIFT_COMPLETION_TOLERANCE,
    )
    parser.add_argument("--torque-limit", type=_positive_float, default=0.1)
    parser.add_argument("--kp", type=_positive_float, default=8.0)
    parser.add_argument("--kd", type=_nonnegative_float, default=0.30)
    parser.add_argument("--joint-damping", type=_nonnegative_float, default=0.05)
    parser.add_argument("--joint-armature", type=_nonnegative_float, default=0.001)
    parser.add_argument("--solver-iterations", type=_positive_int, default=100)
    parser.add_argument("--simplified", action="store_true")

    parser.add_argument("--replay-fps", type=_positive_float, default=20.0)
    parser.add_argument("--single-pose-close-duration", type=_positive_float, default=1.0)
    parser.add_argument("--settle-duration", type=_nonnegative_float, default=0.25)
    parser.add_argument("--minimum-lift-height", type=_positive_float, default=MIN_LIFT_HEIGHT)
    parser.add_argument("--lift-timeout", type=_positive_float, default=7.0)
    parser.add_argument("--hold-duration", type=_positive_float, default=REQUIRED_HOLD_TIME)
    parser.add_argument("--hold-timeout", type=_positive_float, default=10.0)
    parser.add_argument("--min-contacts", type=_positive_int, default=2)
    parser.add_argument("--min-fingers", type=_positive_int, default=2)
    parser.add_argument("--no-require-thumb", dest="require_thumb", action="store_false")
    parser.set_defaults(require_thumb=True)
    parser.add_argument("--min-normal-force", type=_nonnegative_float, default=0.10)
    parser.add_argument("--max-linear-speed", type=_positive_float, default=0.05)
    parser.add_argument("--max-angular-speed", type=_positive_float, default=1.0)
    parser.add_argument("--max-hand-distance", type=_positive_float, default=0.25)
    parser.add_argument("--max-bottle-drift", type=_positive_float, default=0.03)
    parser.add_argument("--max-orientation-drift-deg", type=_positive_float, default=30.0)
    parser.add_argument("--max-penetration", type=_positive_float, default=0.008)
    parser.add_argument("--max-tracking-error", type=_positive_float, default=0.20)
    parser.add_argument("--max-retarget-loss", type=_positive_float, default=0.003)
    parser.add_argument("--target-limit-margin", type=_nonnegative_float, default=0.01)

    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "oakink_dex5_grasp_eval")
    parser.add_argument("--log-hz", type=_positive_float, default=100.0)
    parser.add_argument("--report-hz", type=_positive_float, default=5.0)
    parser.add_argument("--viewer-fps", type=_positive_float, default=60.0)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=_positive_int, default=1)
    parser.add_argument(
        "--randomization",
        default="none",
        help="Comma-separated physical parameters to randomize: none, friction, mass, or friction,mass.",
    )
    parser.add_argument("--friction-min", type=_positive_float, default=0.3)
    parser.add_argument("--friction-max", type=_positive_float, default=1.2)
    parser.add_argument("--mass-min", type=_positive_float, default=0.05)
    parser.add_argument("--mass-max", type=_positive_float, default=0.20)
    parser.add_argument(
        "--friction-bins",
        type=lambda value: _parse_bin_edges(value, name="friction"),
        default=(0.5, 0.7, 0.9, 1.1, 1.2),
    )
    parser.add_argument(
        "--mass-bins",
        type=lambda value: _parse_bin_edges(value, name="mass"),
        default=(0.05, 0.0625, 0.075, 0.0875, 0.10),
    )
    parser.add_argument(
        "--save-trial-details",
        action="store_true",
        help="Save per-step grasp metrics and summaries under output/trials for every randomized trial.",
    )
    parser.add_argument(
        "--tactile-output-dir",
        type=Path,
        default=None,
        help=(
            "Optional tactile CSV/NPZ/JSON output directory. In randomized batch "
            "mode this is the experiment root and each trial receives an isolated "
            "tactile trajectory directory."
        ),
    )
    parser.add_argument(
        "--tactile-observation-interval",
        type=_positive_int,
        default=1,
        help=(
            "MuJoCo physics steps per tactile/proprioceptive observation; 1 preserves "
            "the existing 1 ms tactile sampling."
        ),
    )
    parser.add_argument(
        "--tactile-debug",
        action="store_true",
        help="Print per-finger tactile values during simulation.",
    )
    parser.add_argument(
        "--tactile-debug-hz",
        type=_positive_float,
        default=5.0,
    )
    parser.add_argument(
        "--tactile-raw-contacts",
        action="store_true",
        help="Also save variable-length raw contacts as JSONL.",
    )
    parser.add_argument(
        "--slip-speed-threshold",
        type=_positive_float,
        default=0.05,
    )
    parser.add_argument(
        "--slip-angular-speed-threshold",
        type=_positive_float,
        default=1.0,
    )
    parser.add_argument(
        "--slip-friction-ratio-threshold",
        type=_positive_float,
        default=0.9,
    )
    parser.add_argument(
        "--slip-displacement-threshold",
        type=_positive_float,
        default=0.03,
    )
    args = parser.parse_args()

    if args.gravity >= 0:
        parser.error("--gravity must be negative")
    if args.min_fingers > len(FINGER_NAMES):
        parser.error(f"--min-fingers cannot exceed {len(FINGER_NAMES)}")
    if args.hold_timeout < args.hold_duration:
        parser.error("--hold-timeout must be at least --hold-duration")
    if args.base_lift_height < args.minimum_lift_height:
        parser.error("--base-lift-height must be at least --minimum-lift-height")
    if args.lift_timeout < args.base_lift_height / args.base_lift_speed:
        parser.error(
            "--lift-timeout must be at least --base-lift-height / --base-lift-speed"
        )
    if args.calibration == "neutral" and args.retarget_scale is not None:
        parser.error("--retarget-scale cannot be combined with --calibration neutral")
    try:
        args.randomization_modes = parse_randomization(args.randomization)
        _validate_random_range("friction", (args.friction_min, args.friction_max))
        _validate_random_range("mass", (args.mass_min, args.mass_max))
    except ValueError as error:
        parser.error(str(error))
    if args.trials > 1 and args.viewer:
        parser.error("--viewer is supported only with --trials 1")
    if args.trials > 1 and args.tactile_debug:
        parser.error("--tactile-debug is supported only with --trials 1")
    return args


def main(*, force_tactile: bool = False) -> int:
    args = _parse_args()
    if force_tactile and args.tactile_output_dir is None:
        args.tactile_output_dir = (
            args.output_dir
            if args.trials > 1 or bool(args.randomization_modes)
            else PROJECT_ROOT / "output" / "oakink_dex5_tactile"
        )
    urdf_path = args.urdf
    if urdf_path is None:
        urdf_path = DEFAULT_DEX5_URDF if args.side == "right" else DEFAULT_LEFT_URDF

    payload = load_oakink_hand_param(args.oakink_hand)
    mano_frames = extract_oakink_mano_frames(
        payload,
        pose_format=args.pose_format,
        quat_order=args.quat_order,
        frame_stride=args.frame_stride,
        max_frames=args.max_frames,
    )
    print(
        f"loaded {len(mano_frames)} OakInk MANO frame(s) from {args.oakink_hand}; "
        f"global orientation {'kept' if args.keep_global_orient else 'removed for fixed-base retargeting'}"
    )
    mano, mano_backend = load_mano_model(args.mano_root, side=args.side)
    retargeted_frames, retarget_metadata = retarget_oakink_frames(
        mano_frames,
        mano=mano,
        mano_backend=mano_backend,
        urdf_path=urdf_path,
        calibration=args.calibration,
        keep_global_orient=args.keep_global_orient,
        retarget_scale=args.retarget_scale,
        steps=args.retarget_steps,
        learning_rate=args.retarget_lr,
        smooth_weight=args.smooth_weight,
    )
    retarget_metadata.update(
        {
            "mano_backend": mano_backend,
            "pose_format": args.pose_format,
            "quaternion_order": args.quat_order,
        }
    )

    scene_config = SceneConfig(
        urdf_path=urdf_path,
        simplified=args.simplified,
        hand_position=tuple(args.hand_position),
        hand_quaternion=tuple(args.hand_quaternion),
        movable_base=args.movable_base,
        base_lift_height=args.base_lift_height,
        base_lift_speed=args.base_lift_speed,
        base_lift_kp=args.base_lift_kp,
        base_lift_kd=args.base_lift_kd,
        base_lift_force_limit=args.base_lift_force_limit,
        base_lift_completion_tolerance=args.base_lift_completion_tolerance,
        bottle_position=tuple(args.bottle_position),
        bottle_quaternion=tuple(args.bottle_quaternion),
        bottle_radius=args.bottle_radius,
        bottle_height=args.bottle_height,
        bottle_mass=args.bottle_mass,
        bottle_support=args.bottle_support,
        support_radius=args.support_radius,
        support_half_height=args.support_half_height,
        friction=tuple(args.friction),
        floor_z=args.floor_z,
        gravity=args.gravity,
        timestep=args.timestep,
        torque_limit=args.torque_limit,
        joint_damping=args.joint_damping,
        joint_armature=args.joint_armature,
        solver_iterations=args.solver_iterations,
    )
    thresholds = SuccessThresholds(
        min_contacts=args.min_contacts,
        min_fingers=args.min_fingers,
        require_thumb=args.require_thumb,
        min_normal_force=args.min_normal_force,
        max_linear_speed=args.max_linear_speed,
        max_angular_speed=args.max_angular_speed,
        max_hand_distance=args.max_hand_distance,
        max_bottle_drift=args.max_bottle_drift,
        max_orientation_drift=np.deg2rad(args.max_orientation_drift_deg),
        max_penetration=args.max_penetration,
        max_tracking_error=args.max_tracking_error,
        max_retarget_loss=args.max_retarget_loss,
    )

    evaluation_kwargs = dict(
        thresholds=thresholds,
        kp=args.kp,
        kd=args.kd,
        replay_fps=args.replay_fps,
        single_pose_close_duration=args.single_pose_close_duration,
        settle_duration=args.settle_duration,
        minimum_lift_height=args.minimum_lift_height,
        lift_timeout=args.lift_timeout,
        base_lift_height=args.base_lift_height,
        base_lift_speed=args.base_lift_speed,
        base_lift_completion_tolerance=args.base_lift_completion_tolerance,
        hold_duration=args.hold_duration,
        hold_timeout=args.hold_timeout,
        log_hz=args.log_hz,
        report_hz=args.report_hz,
        target_limit_margin=args.target_limit_margin,
        viewer_fps=args.viewer_fps,
        tactile_sensor=None,
        tactile_logger=None,
        tactile_debug=False,
        tactile_debug_hz=args.tactile_debug_hz,
        tactile_observation_interval=args.tactile_observation_interval,
        verbose=False,
    )

    randomized_mode = args.trials > 1 or bool(args.randomization_modes)
    if randomized_mode:
        batch_tactile_enabled = True
        if args.tactile_output_dir is not None:
            args.output_dir = args.tactile_output_dir
        trial_specs = sample_randomized_trial_specs(
            trials=args.trials,
            seed=args.seed,
            randomization=args.randomization_modes,
            baseline_friction=scene_config.friction[0],
            baseline_mass=scene_config.bottle_mass,
            friction_range=(args.friction_min, args.friction_max),
            mass_range=(args.mass_min, args.mass_max),
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        q_ref_path = args.output_dir / "q_ref_sequence.npy"
        np.save(q_ref_path, np.stack([frame.q_ref for frame in retargeted_frames]).astype(np.float32))

        def report_trial(result: RandomizedTrialResult) -> None:
            outcome = "SUCCESS" if result.success else result.failure_reason
            print(
                f"trial {result.trial_index + 1:04d}/{args.trials}: "
                f"mu={result.sliding_friction:.4f} mass={result.bottle_mass:.4f}kg "
                f"-> {outcome} tactile_samples={result.tactile_sample_count}"
            )

        batch_result = run_randomized_evaluation(
            trial_specs=trial_specs,
            retargeted_frames=retargeted_frames,
            base_scene_config=scene_config,
            evaluation_kwargs=evaluation_kwargs,
            output_directory=args.output_dir,
            write_trial_outputs=args.save_trial_details or batch_tactile_enabled,
            source_path=args.oakink_hand,
            retarget_metadata=retarget_metadata,
            thresholds=thresholds,
            command_joint_names=Dex5Kinematics(urdf_path).command_joint_names,
            friction_edges=args.friction_bins,
            mass_edges=args.mass_bins,
            tactile_episode_config=(
                TactileEpisodeConfig(
                    observation_interval=args.tactile_observation_interval,
                    include_raw_contacts=args.tactile_raw_contacts,
                    slip_speed_threshold=args.slip_speed_threshold,
                    slip_angular_speed_threshold=args.slip_angular_speed_threshold,
                    slip_friction_ratio_threshold=args.slip_friction_ratio_threshold,
                    slip_displacement_threshold=args.slip_displacement_threshold,
                )
                if batch_tactile_enabled
                else None
            ),
            progress=report_trial,
            viewer=args.viewer,
        )
        trials_path, summary_path, bins_path = _write_randomized_outputs(
            args.output_dir,
            batch_result,
            trial_specs=trial_specs,
            base_scene_config=scene_config,
            thresholds=thresholds,
            retarget_metadata=retarget_metadata,
            q_ref_path=q_ref_path,
            friction_range=(args.friction_min, args.friction_max),
            mass_range=(args.mass_min, args.mass_max),
        )
        _print_randomized_summary(batch_result)
        _print_bin_summary("Friction", batch_result.friction_bins)
        _print_bin_summary("Mass", batch_result.mass_bins)
        print(f"Trial CSV:       {trials_path}")
        print(f"Summary JSON:    {summary_path}")
        print(f"Binned CSV:      {bins_path}")
        return 0 if batch_result.failure_count == 0 else 1

    with Dex5PhysicsScene.create(scene_config) as scene:
        if scene.kinematics.side != args.side:
            raise ValueError(
                f"MANO side is {args.side}, but the selected Dex5 URDF is {scene.kinematics.side}"
            )
        print("Dex5 physics scene loaded")
        print("command joints:", scene.kinematics.command_joint_names)
        print("bottle position:", np.asarray(scene_config.bottle_position))
        print("hand position:  ", np.asarray(scene_config.hand_position))
        print(f"movable base:   {scene_config.movable_base}")
        if scene_config.movable_base:
            print(
                "base lift:      "
                f"height={scene_config.base_lift_height:.3f}m "
                f"speed={scene_config.base_lift_speed:.3f}m/s"
            )
        print("final q_ref:    ", np.array2string(retargeted_frames[-1].q_ref, precision=5, separator=", "))
        print("final loss:     ", f"{retargeted_frames[-1].loss:.8f}")

        tactile_output_dir = args.tactile_output_dir
        if force_tactile and tactile_output_dir is None:
            tactile_output_dir = PROJECT_ROOT / "output" / "oakink_dex5_tactile"
        tactile_enabled = tactile_output_dir is not None or args.tactile_debug
        tactile_sensor = None
        tactile_logger = None
        if tactile_enabled:
            tactile_sensor = Dex5TactileSensor.from_scene(
                scene,
                slip_speed_threshold=args.slip_speed_threshold,
                slip_angular_speed_threshold=args.slip_angular_speed_threshold,
                slip_friction_ratio_threshold=args.slip_friction_ratio_threshold,
                slip_displacement_threshold=args.slip_displacement_threshold,
            )
            if tactile_output_dir is not None:
                tactile_logger = TactileLogger(
                    tactile_sensor,
                    include_raw_contacts=args.tactile_raw_contacts,
                )
            print(tactile_sensor.mapping_report())
            print(
                "observation dimensions: "
                f"tactile={tactile_sensor.tactile_dim}, "
                f"proprioception={tactile_sensor.proprioception_dim}, "
                f"object={tactile_sensor.OBJECT_DIM}, "
                f"combined={tactile_sensor.combined_dim}"
            )

        evaluation_kwargs = dict(
            thresholds=thresholds,
            kp=args.kp,
            kd=args.kd,
            replay_fps=args.replay_fps,
            single_pose_close_duration=args.single_pose_close_duration,
            settle_duration=args.settle_duration,
            minimum_lift_height=args.minimum_lift_height,
            lift_timeout=args.lift_timeout,
            base_lift_height=args.base_lift_height,
            base_lift_speed=args.base_lift_speed,
            base_lift_completion_tolerance=args.base_lift_completion_tolerance,
            hold_duration=args.hold_duration,
            hold_timeout=args.hold_timeout,
            log_hz=args.log_hz,
            report_hz=args.report_hz,
            target_limit_margin=args.target_limit_margin,
            viewer_fps=args.viewer_fps,
            tactile_sensor=tactile_sensor,
            tactile_logger=tactile_logger,
            tactile_debug=args.tactile_debug,
            tactile_debug_hz=args.tactile_debug_hz,
            tactile_observation_interval=args.tactile_observation_interval,
            verbose=True,
        )
        if args.viewer:
            mujoco_viewer = importlib.import_module("mujoco.viewer")
            with mujoco_viewer.launch_passive(scene.model, scene.data) as viewer:
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
                result = evaluate_grasp(scene, retargeted_frames, viewer=viewer, **evaluation_kwargs)
        else:
            result = evaluate_grasp(scene, retargeted_frames, **evaluation_kwargs)

        _write_outputs(
            args.output_dir,
            retargeted_frames,
            result,
            source_path=args.oakink_hand,
            retarget_metadata=retarget_metadata,
            scene_config=scene_config,
            thresholds=thresholds,
            command_joint_names=scene.kinematics.command_joint_names,
        )

        if tactile_logger is not None and tactile_output_dir is not None:
            tactile_metadata = {
                "seed": args.seed,
                "mujoco_version": mujoco.mj_versionString(),
                "timestep": scene_config.timestep,
                "friction": scene_config.friction,
                "object_mass": scene_config.bottle_mass,
                "object_initial_position": scene_config.bottle_position,
                "object_initial_quaternion_wxyz": scene_config.bottle_quaternion,
                "hand_position": scene_config.hand_position,
                "hand_quaternion_wxyz": scene_config.hand_quaternion,
                "q_ref_source": str(args.oakink_hand),
                "q_ref_final": retargeted_frames[-1].q_ref,
                "oakink_path": args.oakink_hand,
                "mano_root": args.mano_root,
                "urdf_path": urdf_path,
                "support_enabled": scene_config.bottle_support,
                "support_released_before_hold": True,
                "minimum_lift_height": args.minimum_lift_height,
                "movable_base": args.movable_base,
                "base_lift_height": args.base_lift_height,
                "base_lift_speed": args.base_lift_speed,
                "base_lift_kp": args.base_lift_kp,
                "base_lift_kd": args.base_lift_kd,
                "base_lift_force_limit": args.base_lift_force_limit,
                "base_lift_completion_tolerance": args.base_lift_completion_tolerance,
                "required_hold_duration": args.hold_duration,
                "slip_thresholds": {
                    "linear_speed": args.slip_speed_threshold,
                    "angular_speed": args.slip_angular_speed_threshold,
                    "friction_ratio": args.slip_friction_ratio_threshold,
                    "displacement": args.slip_displacement_threshold,
                },
                "grasp_status": result.status,
                "grasp_reason": result.reason,
            }
            artifacts = tactile_logger.save(
                tactile_output_dir,
                metadata=tactile_metadata,
            )
            tactile_summary = tactile_logger.summary(metadata=tactile_metadata)
            print(f"tactile CSV:    {artifacts.csv_path}")
            print(f"tactile NPZ:    {artifacts.npz_path}")
            print(f"tactile summary:{artifacts.summary_path}")
            print(
                "final tactile summary: "
                f"samples={tactile_summary['sample_count']}, "
                f"max_fingers={tactile_summary['maximum_contacting_fingers']}, "
                f"contact_duration={tactile_summary['total_contact_duration']:.3f}s, "
                f"slip_events={tactile_summary['slip_events']}"
            )

    print(f"{result.status}: {result.reason}")
    print(f"phase reached: {result.phase_reached}")
    print(f"maximum lift height: {result.maximum_lift_height:.5f}m")
    print(f"lift threshold reached: {result.lift_threshold_reached}")
    print(f"lift time: {result.lift_time if result.lift_time is not None else 'not reached'}")
    if result.warnings:
        print("diagnostic warnings:", ", ".join(result.warnings))
    print(f"continuous stable hold: {result.stable_hold_time:.3f}s")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())