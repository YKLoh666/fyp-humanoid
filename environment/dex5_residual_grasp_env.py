from __future__ import annotations

import csv
import hashlib
import importlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Sequence

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from simulation.dex5_grasp_environment import Dex5GraspEnvironment, RLReadyObservation, TactileEpisodeConfig
from simulation.grasp_protocol import (
    GraspProtocolConfig,
    IncrementalGraspEvaluator,
)
from simulation.dex5_physics_scene import ContactMetrics, ControllerTelemetry, SceneConfig
from simulation.oakink_dex5_grasp_eval import (
    MIN_LIFT_HEIGHT,
    PHASE_FAILED,
    PHASE_GRASPING,
    PHASE_HOLDING,
    PHASE_LIFTING,
    PHASE_SUCCESS,
    REQUIRED_HOLD_TIME,
    RetargetedFrame,
    SuccessThresholds,
    _grasp_issues,
    _hard_failure_reason,
    _quaternion_distance,
    _smoothstep,
    _stable_issues,
    sample_randomized_trial_specs,
)
from tactile import CombinedObservation


def _default_thresholds() -> SuccessThresholds:
    """Mirror the existing evaluator's command-line default success criteria."""

    return SuccessThresholds(
        min_contacts=2,
        min_fingers=2,
        require_thumb=True,
        min_normal_force=0.10,
        max_linear_speed=0.05,
        max_angular_speed=1.0,
        max_hand_distance=0.25,
        max_bottle_drift=0.03,
        max_orientation_drift=np.deg2rad(30.0),
        max_penetration=0.008,
        max_tracking_error=0.20,
        max_retarget_loss=0.003,
    )


@dataclass(frozen=True)
class ResidualRewardWeights:
    """Configurable reward terms for contact-aware residual control.

    The reward is built so that finishing the lift and the stable hold is
    always worth more than anything else an episode can collect:

    - ``lift_progress`` and ``hold_progress`` pay for progress only (each is
      paid out once in total over an episode), not for time spent.
    - ``success`` is far larger than the per-step terms can add up to, and
      ``failure`` / ``truncation`` are subtracted when the episode ends
      without success.
    - The per-step contact terms are small hints about grasp quality. They
      must stay small: large per-step bonuses reward long episodes, and an
      episode that never completes the hold is the longest kind.
    """

    contact: float = 0.025
    thumb_contact: float = 0.010
    force_quality: float = 0.020
    stability: float = 0.025
    lift_progress: float = 20.0
    hold_progress: float = 20.0
    success: float = 100.0
    slip_penalty: float = 0.10
    object_motion_penalty: float = 0.20
    tracking_penalty: float = 0.10
    residual_penalty: float = 0.10
    residual_smoothness_penalty: float = 0.05
    torque_penalty: float = 0.05
    joint_limit_penalty: float = 0.20
    penetration_penalty: float = 4.0
    excessive_force_penalty: float = 0.25
    failure: float = 30.0
    truncation: float = 30.0


# Contact penetration up to this fraction of the failure threshold is normal
# soft-contact depth and is not penalised.
PENETRATION_FREE_FRACTION = 0.5


@dataclass(frozen=True)
class Dex5ResidualGraspConfig:
    """Episode, observation, randomization, and reward settings for residual RL.

    All physical geometry defaults to the existing thumb-up, hand-only scene.
    The policy never receives the sampled mass or friction values; they are
    retained in episode information and artifacts for reproducibility only.
    """

    scene_config: SceneConfig = field(
        default_factory=lambda: SceneConfig(movable_base=True)
    )
    tactile_config: TactileEpisodeConfig = field(
        default_factory=lambda: TactileEpisodeConfig(observation_interval=20)
    )
    thresholds: SuccessThresholds = field(default_factory=_default_thresholds)
    reward_weights: ResidualRewardWeights = field(default_factory=ResidualRewardWeights)
    delta_q_scale: float = 0.08
    control_decimation: int = 20
    replay_fps: float = 20.0
    single_pose_close_duration: float = 1.0
    settle_duration: float = 0.25
    minimum_lift_height: float = MIN_LIFT_HEIGHT
    lift_timeout: float = 7.0
    base_lift_height: float = 0.12
    base_lift_speed: float = 0.02
    base_lift_completion_tolerance: float = 0.005
    hold_duration: float = REQUIRED_HOLD_TIME
    hold_timeout: float = 10.0
    kp: float = 8.0
    kd: float = 0.30
    target_limit_margin: float = 0.01
    max_episode_steps: int = 1000
    randomization: tuple[str, ...] = ()
    friction_range: tuple[float, float] = (0.3, 1.2)
    mass_range: tuple[float, float] = (0.05, 0.20)
    observation_mode: Literal["flat", "dict"] = "flat"
    include_tactile: bool = True
    include_proprioception: bool = True
    include_retargeting: bool = True
    include_object: bool = True
    include_controller_telemetry: bool = False
    force_target: float = 5.0
    force_soft_limit: float = 16.0
    joint_limit_margin: float = 0.05
    artifact_root: Path | None = None
    record_episode_artifacts: bool = False
    record_raw_contacts: bool = False

    def __post_init__(self) -> None:
        if not self.scene_config.movable_base:
            raise ValueError("Residual grasp episodes require SceneConfig.movable_base=True")
        if self.delta_q_scale <= 0:
            raise ValueError("delta_q_scale must be positive")
        if self.control_decimation <= 0:
            raise ValueError("control_decimation must be positive")
        if self.replay_fps <= 0 or self.single_pose_close_duration <= 0:
            raise ValueError("replay_fps and single_pose_close_duration must be positive")
        if self.settle_duration < 0 or self.hold_duration <= 0 or self.hold_timeout < self.hold_duration:
            raise ValueError("Invalid settling or holding durations")
        if self.minimum_lift_height <= 0 or self.base_lift_height < self.minimum_lift_height:
            raise ValueError("base_lift_height must satisfy minimum_lift_height")
        if not np.isclose(self.base_lift_height, self.scene_config.base_lift_height):
            raise ValueError("base_lift_height must match scene_config.base_lift_height")
        if not np.isclose(self.base_lift_speed, self.scene_config.base_lift_speed):
            raise ValueError("base_lift_speed must match scene_config.base_lift_speed")
        if not np.isclose(
            self.base_lift_completion_tolerance,
            self.scene_config.base_lift_completion_tolerance,
        ):
            raise ValueError(
                "base_lift_completion_tolerance must match scene_config"
            )
        if self.base_lift_speed <= 0 or self.lift_timeout <= 0:
            raise ValueError("Lift speed and timeout must be positive")
        if self.max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive")
        if self.observation_mode not in {"flat", "dict"}:
            raise ValueError("observation_mode must be 'flat' or 'dict'")
        if not any(
            (
                self.include_tactile,
                self.include_proprioception,
                self.include_retargeting,
                self.include_object,
            )
        ):
            raise ValueError("At least one observation group must be enabled")
        if set(self.randomization) - {"friction", "mass"}:
            raise ValueError("randomization may contain only 'friction' and 'mass'")
        for name, values in (
            ("friction_range", self.friction_range),
            ("mass_range", self.mass_range),
        ):
            if len(values) != 2 or values[0] <= 0 or values[1] < values[0]:
                raise ValueError(f"{name} must contain positive min <= max values")
        if self.force_target <= 0 or self.force_soft_limit <= self.force_target:
            raise ValueError("force_soft_limit must exceed positive force_target")
        if not 0 < self.joint_limit_margin < 0.5:
            raise ValueError("joint_limit_margin must be in (0, 0.5)")


class Dex5ResidualGraspEnv(gym.Env[np.ndarray | dict[str, np.ndarray], np.ndarray]):
    """Gymnasium residual-control adapter for the existing Dex5 grasp protocol.

    The nominal OakInk/MANO/Dex5 retargeting sequence is supplied at
    construction and remains immutable. At each control boundary the action is
    mapped as `q_target = clip(q_ref + action * delta_q_scale, limits)` and
    applied through the existing torque PD controller. Success predicates,
    support release, and physical lift semantics are imported from the current
    evaluator rather than reimplemented with alternate definitions.
    """

    metadata = {"render_modes": ["human"], "render_fps": 60}

    def __init__(
        self,
        frames: Sequence[RetargetedFrame],
        *,
        config: Dex5ResidualGraspConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if not frames:
            raise ValueError("At least one retargeted frame is required")
        if render_mode not in {None, "human"}:
            raise ValueError("Only render_mode='human' is supported")

        self.config = config or Dex5ResidualGraspConfig()
        self.render_mode = render_mode
        self.frames = tuple(frames)
        self.command_joint_count = int(np.asarray(self.frames[0].q_ref).size)
        if self.command_joint_count <= 0:
            raise ValueError("Retargeted q_ref must contain command joints")
        for frame in self.frames:
            q_ref = np.asarray(frame.q_ref, dtype=np.float64).reshape(-1)
            if q_ref.shape != (self.command_joint_count,) or not np.all(np.isfinite(q_ref)):
                raise ValueError("All retargeted frames must share one finite q_ref shape")

        self._q_ref_sequence = np.stack(
            [np.asarray(frame.q_ref, dtype=np.float64) for frame in self.frames]
        )
        self.q_ref_sha256 = hashlib.sha256(
            np.ascontiguousarray(self._q_ref_sequence.astype(np.float32)).tobytes()
        ).hexdigest()
        self._maximum_retarget_loss = max(float(frame.loss) for frame in self.frames)
        self._expected_tactile_dim = 54
        self._expected_proprioception_dim = 5 * self.command_joint_count
        self._expected_object_dim = 14
        self._proprioception_without_retargeting_dim = 3 * self.command_joint_count
        self._retargeting_dim = 2 * self.command_joint_count
        self._controller_telemetry_dim = 2 * self.command_joint_count + 2
        self._build_spaces()

        self._rng = np.random.default_rng()
        self._root_seed: int | None = None
        self._episode_index = 0
        self._episode_env: Dex5GraspEnvironment | None = None
        self._viewer: Any = None
        self._active = False
        self._artifacts_saved = False
        self._last_observation: RLReadyObservation | None = None
        self._last_telemetry: ControllerTelemetry | None = None
        self._last_contacts: ContactMetrics | None = None
        self._q_lower: np.ndarray | None = None
        self._q_upper: np.ndarray | None = None
        self._q_span: np.ndarray | None = None
        self._current_q_ref = np.zeros(self.command_joint_count, dtype=np.float64)
        self._last_applied_q_ref = self._current_q_ref.copy()
        self._last_q_target = self._current_q_ref.copy()
        self._last_delta_q = np.zeros(self.command_joint_count, dtype=np.float64)
        self._physics_steps = 0
        self._last_step_substeps = 0
        self._episode_steps = 0
        self._phase = PHASE_GRASPING
        self._phase_elapsed = 0.0
        self._grasp_elapsed = 0.0
        self._settle_elapsed = 0.0
        self._frame_index = 0
        self._frame_elapsed = 0.0
        self._replay_complete = False
        self._active_q_ref_index = 0
        self._active_q_ref_loss = float(self.frames[0].loss)
        self._protocol: IncrementalGraspEvaluator | None = None
        self._active_q_ref_index = 0
        self._active_q_ref_loss = float(self.frames[0].loss)
        self._z_reference: float | None = None
        self._hold_reference_position: np.ndarray | None = None
        self._hold_reference_quaternion: np.ndarray | None = None
        self._stable_hold_time = 0.0
        self._maximum_stable_hold_time = 0.0
        self._previous_lift_height = 0.0
        self._rewarded_hold_time = 0.0
        self._success = False
        self._failure_reason = ""
        self._episode_seed: int | None = None
        self._sampled_friction = float(self.config.scene_config.friction[0])
        self._sampled_mass = float(self.config.scene_config.bottle_mass)
        self._initial_object_position: np.ndarray | None = None
        self._initial_object_quaternion: np.ndarray | None = None
        self._step_records: list[dict[str, object]] = []
        self._metrics: dict[str, float] = {}

    def _build_spaces(self) -> None:
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.command_joint_count,),
            dtype=np.float32,
        )
        groups = self._observation_group_spaces()
        if self.config.observation_mode == "dict":
            self.observation_space = spaces.Dict(groups)
        else:
            dimension = sum(int(np.prod(space.shape)) for space in groups.values())
            self.observation_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(dimension,),
                dtype=np.float32,
            )

    def _observation_group_spaces(self) -> dict[str, spaces.Box]:
        groups: dict[str, spaces.Box] = {}
        if self.config.include_tactile:
            groups["tactile"] = self._unbounded_box(self._expected_tactile_dim)
        if self.config.include_proprioception:
            groups["proprioception"] = self._unbounded_box(
                self._proprioception_without_retargeting_dim
            )
        if self.config.include_retargeting:
            groups["retargeting"] = self._unbounded_box(self._retargeting_dim)
        if self.config.include_object:
            groups["object"] = self._unbounded_box(self._expected_object_dim)
        if self.config.include_controller_telemetry:
            groups["controller"] = self._unbounded_box(
                self._controller_telemetry_dim
            )
        return groups

    @staticmethod
    def _unbounded_box(dimension: int) -> spaces.Box:
        return spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(dimension,),
            dtype=np.float32,
        )

    @property
    def unwrapped_scene(self):
        """Expose the active scene for visual inspection, not policy inputs."""

        if self._episode_env is None:
            return None
        return self._episode_env.scene

    def interface_spec(self) -> dict[str, object]:
        """Return discovered interfaces used by this adapter and saved experiments."""

        return {
            "command_joint_count": self.command_joint_count,
            "command_joint_order": (
                list(self._episode_env.sensor.command_joint_names)
                if self._episode_env is not None
                else None
            ),
            "q_ref_shape": list(self._q_ref_sequence.shape[1:]),
            "q_ref_units": "radians",
            "tactile_dimension": self._expected_tactile_dim,
            "proprioception_dimension": self._expected_proprioception_dim,
            "retargeting_view_dimension": self._retargeting_dim,
            "object_dimension": self._expected_object_dim,
            "controller_telemetry_dimension": (
                self._controller_telemetry_dim
                if self.config.include_controller_telemetry
                else 0
            ),
            "physics_timestep": self.config.scene_config.timestep,
            "control_decimation": self.config.control_decimation,
            "control_frequency_hz": 1.0
            / (self.config.scene_config.timestep * self.config.control_decimation),
            "q_ref_sha256": self.q_ref_sha256,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, object] | None = None,
    ) -> tuple[np.ndarray | dict[str, np.ndarray], dict[str, object]]:
        super().reset(seed=seed)
        del options
        if seed is not None:
            self._root_seed = int(seed)
            self._rng = np.random.default_rng(seed)
        if self._episode_env is not None:
            self._episode_env.close()
            self._episode_env = None

        self._episode_index += 1
        self._episode_seed = int(
            self._rng.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32)
        )
        scene_config, sampled_friction, sampled_mass = self._sample_scene_config(
            self._episode_seed
        )
        tactile_config = replace(
            self.config.tactile_config,
            observation_interval=self.config.control_decimation,
            include_raw_contacts=self.config.record_raw_contacts,
        )
        self._episode_env = Dex5GraspEnvironment.create(
            scene_config,
            tactile_config=tactile_config,
            enable_logger=self.config.record_episode_artifacts,
        )
        scene = self._episode_env.scene
        if scene.kinematics.side != "right" and scene.kinematics.side != "left":
            raise RuntimeError("Dex5 scene did not resolve a valid hand side")
        self._q_lower = np.asarray(
            scene.kinematics.lower[scene.kinematics.command_indices],
            dtype=np.float64,
        )
        self._q_upper = np.asarray(
            scene.kinematics.upper[scene.kinematics.command_indices],
            dtype=np.float64,
        )
        self._q_span = np.maximum(self._q_upper - self._q_lower, 1e-6)
        if self._q_lower.shape != (self.command_joint_count,):
            raise RuntimeError("Scene command joint limits do not match q_ref dimension")

        self._physics_steps = 0
        self._last_step_substeps = 0
        self._episode_steps = 0
        self._phase = PHASE_GRASPING
        self._phase_elapsed = 0.0
        self._grasp_elapsed = 0.0
        self._settle_elapsed = 0.0
        self._frame_index = 0
        self._frame_elapsed = 0.0
        self._replay_complete = False
        self._active_q_ref_index = self._frame_index
        self._active_q_ref_loss = float(self.frames[self._frame_index].loss)
        self._active_q_ref_index = self._frame_index
        self._active_q_ref_loss = float(self.frames[self._frame_index].loss)
        self._z_reference = None
        self._hold_reference_position = None
        self._hold_reference_quaternion = None
        self._stable_hold_time = 0.0
        self._maximum_stable_hold_time = 0.0
        self._previous_lift_height = 0.0
        self._rewarded_hold_time = 0.0
        self._success = False
        self._failure_reason = ""
        self._sampled_friction = sampled_friction
        self._sampled_mass = sampled_mass
        self._artifacts_saved = False
        self._step_records = []
        self._metrics = self._empty_metrics()

        self._protocol = IncrementalGraspEvaluator(
            GraspProtocolConfig(
                thresholds=self.config.thresholds,
                timestep=float(scene.model.opt.timestep),
                maximum_retarget_loss=self._maximum_retarget_loss,
                settle_duration=self.config.settle_duration,
                minimum_lift_height=self.config.minimum_lift_height,
                lift_timeout=self.config.lift_timeout,
                base_lift_height=self.config.base_lift_height,
                base_lift_speed=self.config.base_lift_speed,
                base_lift_completion_tolerance=self.config.base_lift_completion_tolerance,
                hold_duration=self.config.hold_duration,
                hold_timeout=self.config.hold_timeout,
            )
        )

        self._current_q_ref = self._nominal_q_ref()
        initial = self._episode_env.reset(
            q_ref=self._current_q_ref,
            initial_q_ref=np.zeros(self.command_joint_count, dtype=np.float64),
            frame_index=self._frame_index,
            source_index=self.frames[self._frame_index].source_index,
        )
        self._update_target_sites()
        self._last_observation = initial
        self._last_q_target = self._current_q_ref.copy()
        self._last_applied_q_ref = self._current_q_ref.copy()
        self._last_delta_q = np.zeros(self.command_joint_count, dtype=np.float64)
        bottle = scene.bottle_state()
        self._initial_object_position = bottle.position.copy()
        self._initial_object_quaternion = bottle.quaternion.copy()
        self._active = True
        observation = self._format_observation(initial)
        self._assert_observation(observation)
        info = self._info(
            reward_terms=self._zero_reward_terms(),
            reset=True,
        )
        return observation, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray | dict[str, np.ndarray], float, bool, bool, dict[str, object]]:
        if not self._active_environment:
            raise RuntimeError("Call reset() before step()")
        assert self._episode_env is not None
        assert self._q_lower is not None
        assert self._q_upper is not None
        assert self._q_span is not None

        action_array = np.asarray(action, dtype=np.float64)
        if action_array.ndim != 1:
            raise ValueError(
                f"Expected rank-1 action with shape ({self.command_joint_count},), "
                f"got {action_array.shape}"
            )
        if action_array.shape != (self.command_joint_count,):
            raise ValueError(
                f"Expected action shape ({self.command_joint_count},), got {action_array.shape}"
            )
        if not np.all(np.isfinite(action_array)):
            raise ValueError("Residual action must contain only finite values")
        clipped_action = np.clip(action_array, self.action_space.low, self.action_space.high)
        delta_q = clipped_action * self.config.delta_q_scale
        previous_delta_q = self._last_delta_q.copy()
        self._last_delta_q = delta_q.copy()

        terminated = False
        truncated = False
        executed_substeps = 0
        telemetry: ControllerTelemetry | None = None
        contacts: ContactMetrics | None = None
        applied_q_ref = self._nominal_q_ref()
        self._active_q_ref_index = self._frame_index
        self._active_q_ref_loss = float(self.frames[self._active_q_ref_index].loss)
        q_target = np.clip(applied_q_ref + delta_q, self._q_lower, self._q_upper)
        scene = self._episode_env.scene
        timestep = float(scene.model.opt.timestep)

        for _ in range(self.config.control_decimation):
            base_target, base_velocity = self._base_lift_command()
            telemetry = scene.apply_pd_control(
                q_target,
                kp=self.config.kp,
                kd=self.config.kd,
                base_lift_target=base_target,
                base_lift_velocity=base_velocity,
            )
            scene.step()
            contacts = scene.contact_metrics()
            bottle = scene.bottle_state()
            self._physics_steps += 1
            executed_substeps += 1
            decision = self._advance_protocol(
                contacts,
                bottle,
                timestep=timestep,
            )
            terminated = decision.terminal
            if decision.release_support:
                scene.release_support()
            self._accumulate_physics_metrics(contacts, bottle, telemetry, timestep)
            if terminated:
                break

        assert telemetry is not None
        assert contacts is not None
        self._last_step_substeps = executed_substeps
        if not terminated:
            self._advance_grasp_schedule(executed_substeps * timestep)
            self._update_target_sites()
        self._episode_steps += 1
        self._last_telemetry = telemetry
        self._last_contacts = contacts
        self._current_q_ref = self._nominal_q_ref()
        self._last_applied_q_ref = applied_q_ref
        self._last_q_target = q_target.copy()
        current = self._episode_env.get_observation(
            q_ref=self._current_q_ref,
            telemetry=telemetry,
            frame_index=self._frame_index,
            source_index=self.frames[self._frame_index].source_index,
        )
        self._last_observation = current
        self._record_tactile_observation(current)
        if not terminated and self._episode_steps >= self.config.max_episode_steps:
            truncated = True
            self._failure_reason = "TIME_LIMIT"
        reward_terms = self._reward_terms(
            current,
            contacts,
            delta_q=delta_q,
            q_target=q_target,
            previous_delta_q=previous_delta_q,
            terminated=terminated,
            truncated=truncated,
        )
        reward = float(sum(reward_terms.values()))
        self._metrics["cumulative_reward"] += reward
        self._metrics["control_steps"] += 1.0
        self._metrics["maximum_residual"] = max(
            self._metrics["maximum_residual"],
            float(np.max(np.abs(delta_q))),
        )
        self._metrics["residual_sum"] += float(np.linalg.norm(delta_q))
        self._record_step(
            current,
            reward,
            reward_terms,
            clipped_action,
            delta_q,
            applied_q_ref,
            q_target,
        )

        observation = self._format_observation(current)
        self._assert_observation(observation)
        info = self._info(
            reward_terms=reward_terms,
            action_clipped=bool(not np.allclose(action_array, clipped_action)),
            target_clipped=bool(not np.allclose(q_target, applied_q_ref + delta_q)),
            executed_substeps=executed_substeps,
        )
        if terminated or truncated:
            info["episode_metrics"] = self.episode_metrics()
            self._save_episode_artifacts()
            self._active = False
        self.render()
        return observation, reward, terminated, truncated, info

    def render(self) -> None:
        if self.render_mode != "human" or self._episode_env is None:
            return
        if self._viewer is None:
            mujoco_viewer = importlib.import_module("mujoco.viewer")
            self._viewer = mujoco_viewer.launch_passive(
                self._episode_env.scene.model,
                self._episode_env.scene.data,
            )
            self._viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            self._viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True
        if self._viewer.is_running():
            self._viewer.sync()

    def close(self) -> None:
        if self._viewer is not None:
            close = getattr(self._viewer, "close", None)
            if callable(close):
                close()
            self._viewer = None
        if self._episode_env is not None:
            self._episode_env.close()
            self._episode_env = None
        self._active = False

    def episode_metrics(self) -> dict[str, object]:
        """Return final metrics without exposing physical randomization as observations."""

        steps = max(int(self._metrics.get("control_steps", 0.0)), 1)
        physics_samples = max(int(self._metrics.get("physics_samples", 0.0)), 1)
        duration = max(self._metrics.get("simulated_duration", 0.0), 1e-9)
        bottle = self._episode_env.scene.bottle_state() if self._episode_env else None
        rotation = 0.0
        if bottle is not None and self._initial_object_quaternion is not None:
            rotation = _quaternion_distance(
                bottle.quaternion,
                self._initial_object_quaternion,
            )
        return {
            "episode_id": self._episode_index,
            "global_seed": self._root_seed,
            "episode_seed": self._episode_seed,
            "randomization": list(self.config.randomization),
            "friction": self._sampled_friction,
            "mass": self._sampled_mass,
            "success": self._success,
            "failure_reason": self._failure_reason,
            "phase": self._phase,
            "phase_reached": (
                self._protocol.phase_reached if self._protocol is not None else self._phase
            ),
            "grasp_completed": (
                self._protocol.grasp_completed_time is not None
                if self._protocol is not None
                else False
            ),
            "grasp_completed_time": (
                self._protocol.grasp_completed_time if self._protocol is not None else None
            ),
            "lift_started_time": (
                self._protocol.lift_started_time if self._protocol is not None else None
            ),
            "base_lift_completed": (
                self._protocol.base_lift_completed if self._protocol is not None else False
            ),
            "base_lift_completed_time": (
                self._protocol.base_lift_completed_time
                if self._protocol is not None
                else None
            ),
            "lift_threshold_reached": (
                self._protocol.lift_threshold_reached
                if self._protocol is not None
                else False
            ),
            "lift_time": (
                self._protocol.lift_time if self._protocol is not None else None
            ),
            "episode_length": self._episode_steps,
            "simulation_time": self._metrics.get("simulated_duration", 0.0),
            "total_reward": self._metrics.get("cumulative_reward", 0.0),
            "stable_hold_time": self._stable_hold_time,
            "maximum_stable_hold_time": self._maximum_stable_hold_time,
            "lift_success": self._phase in {PHASE_HOLDING, PHASE_SUCCESS},
            "maximum_lift_height": self._metrics.get("maximum_lift_height", 0.0),
            "slip_rate": self._metrics.get("slip_steps", 0.0) / steps,
            "slip_duration": self._metrics.get("slip_duration", 0.0),
            "object_displacement": (
                0.0 if bottle is None else float(
                    np.linalg.norm(bottle.position - self._initial_object_position)
                )
            ),
            "object_rotation": rotation,
            "maximum_object_velocity": self._metrics.get("maximum_object_velocity", 0.0),
            "maximum_tracking_error": self._metrics.get("maximum_tracking_error", 0.0),
            "mean_tracking_error": self._metrics.get("tracking_error_sum", 0.0) / physics_samples,
            "maximum_residual": self._metrics.get("maximum_residual", 0.0),
            "mean_residual": self._metrics.get("residual_sum", 0.0) / steps,
            "maximum_torque": self._metrics.get("maximum_torque", 0.0),
            "mean_torque": self._metrics.get("torque_sum", 0.0) / physics_samples,
            "joint_limit_events": int(self._metrics.get("joint_limit_events", 0.0)),
            "penetration_events": int(self._metrics.get("penetration_events", 0.0)),
            "maximum_penetration": self._metrics.get("maximum_penetration", 0.0),
            "mean_normal_force": self._metrics.get("normal_force_sum", 0.0) / physics_samples,
            "maximum_normal_force": self._metrics.get("maximum_normal_force", 0.0),
            "mean_tangential_force": self._metrics.get("tangential_force_sum", 0.0) / physics_samples,
            "contact_duration": self._metrics.get("contact_duration", 0.0),
            "finger_contact_count": int(self._metrics.get("maximum_finger_contacts", 0.0)),
            "thumb_contact_duration": self._metrics.get("thumb_contact_duration", 0.0),
            "q_ref_sha256": self.q_ref_sha256,
            "interface": self.interface_spec(),
            "initial_hand_position": self.config.scene_config.hand_position,
            "initial_hand_quaternion_wxyz": self.config.scene_config.hand_quaternion,
            "initial_bottle_position": self.config.scene_config.bottle_position,
            "initial_bottle_quaternion_wxyz": self.config.scene_config.bottle_quaternion,
            "control_frequency_hz": steps / duration,
        }

    @property
    def _active_environment(self) -> bool:
        return self._episode_env is not None and self._active

    def _sample_scene_config(self, episode_seed: int) -> tuple[SceneConfig, float, float]:
        spec = sample_randomized_trial_specs(
            trials=1,
            seed=episode_seed,
            randomization=self.config.randomization,
            baseline_friction=self.config.scene_config.friction[0],
            baseline_mass=self.config.scene_config.bottle_mass,
            friction_range=self.config.friction_range,
            mass_range=self.config.mass_range,
        )[0]
        scene_config = replace(
            self.config.scene_config,
            bottle_mass=spec.bottle_mass,
            sliding_friction=(
                spec.sliding_friction if "friction" in spec.randomization else None
            ),
        )
        return scene_config, spec.sliding_friction, spec.bottle_mass

    def _nominal_q_ref(self) -> np.ndarray:
        if self._phase != PHASE_GRASPING or self._replay_complete:
            return self._q_ref_sequence[-1].copy()
        if len(self.frames) == 1:
            alpha = _smoothstep(
                min(1.0, self._grasp_elapsed / self.config.single_pose_close_duration)
            )
            return alpha * self._q_ref_sequence[0]
        return self._q_ref_sequence[self._frame_index].copy()

    def _advance_grasp_schedule(self, timestep: float) -> None:
        if self._replay_complete:
            return
        if len(self.frames) == 1:
            self._grasp_elapsed += timestep
            self._replay_complete = (
                self._grasp_elapsed >= self.config.single_pose_close_duration
            )
            return
        replay_duration = 1.0 / self.config.replay_fps
        self._grasp_elapsed += timestep
        self._frame_elapsed += timestep
        while self._frame_elapsed >= replay_duration and not self._replay_complete:
            self._frame_elapsed -= replay_duration
            if self._frame_index + 1 < len(self.frames):
                self._frame_index += 1
                self._update_target_sites()
            else:
                self._replay_complete = True

    def _update_target_sites(self) -> None:
        if self._episode_env is None:
            return
        self._episode_env.scene.update_target_sites(
            self.frames[self._frame_index].target_fingertips
        )

    def _base_lift_command(self) -> tuple[float, float]:
        if self._protocol is not None:
            return self._protocol.base_lift_command()
        if self._phase == PHASE_LIFTING:
            target = min(
                self.config.base_lift_height,
                self.config.base_lift_speed * self._phase_elapsed,
            )
            velocity = (
                self.config.base_lift_speed
                if target < self.config.base_lift_height
                else 0.0
            )
            return target, velocity
        if self._phase in {PHASE_HOLDING, PHASE_SUCCESS}:
            return self.config.base_lift_height, 0.0
        return 0.0, 0.0

    def _advance_protocol(
        self,
        contacts: ContactMetrics,
        bottle,
        *,
        timestep: float,
    ):
        if self._protocol is None:
            raise RuntimeError("Grasp protocol is not initialized")
        base_target, _ = self._base_lift_command()
        decision = self._protocol.advance(
            contacts,
            bottle,
            simulation_time=float(self._episode_env.scene.data.time),
            floor_z=self._episode_env.scene.config.floor_z,
            bottle_height=self._episode_env.scene.config.bottle_height,
            replay_complete=self._replay_complete,
            base_lift_target=base_target,
            base_lift_position=self._episode_env.scene.base_lift_position(),
        )
        self._sync_protocol_state(decision)
        return decision

    def _sync_protocol_state(self, decision) -> None:
        self._phase = decision.phase
        self._success = decision.success
        self._failure_reason = decision.reason
        self._z_reference = decision.z_reference
        self._stable_hold_time = decision.stable_hold_time
        self._maximum_stable_hold_time = decision.maximum_stable_hold_time
        self._hold_reference_position = (
            None
            if self._protocol is None
            else self._protocol.hold_reference_position
        )
        self._hold_reference_quaternion = (
            None
            if self._protocol is None
            else self._protocol.hold_reference_quaternion
        )

    def _format_observation(
        self,
        observation: RLReadyObservation,
    ) -> np.ndarray | dict[str, np.ndarray]:
        tactile = np.asarray(
            self._episode_env.sensor.flatten_tactile(observation.tactile),
            dtype=np.float32,
        )
        proprioception = observation.proprioception
        robot = np.concatenate(
            (proprioception.q, proprioception.q_dot, proprioception.torque)
        ).astype(np.float32, copy=False)
        retargeting = np.concatenate(
            (observation.retargeting.q_ref, observation.retargeting.q_error)
        ).astype(np.float32, copy=False)
        object_state = np.asarray(
            self._episode_env.sensor.flatten_object(observation.object),
            dtype=np.float32,
        )
        if (
            self.config.observation_mode == "flat"
            and self.config.include_tactile
            and self.config.include_proprioception
            and self.config.include_retargeting
            and self.config.include_object
            and not self.config.include_controller_telemetry
        ):
            combined = CombinedObservation(
                tactile=observation.tactile,
                proprioception=observation.proprioception,
                object=observation.object,
            )
            return self._episode_env.sensor.flatten_observation(combined).astype(
                np.float32,
                copy=False,
            )
        groups: dict[str, np.ndarray] = {}
        if self.config.include_tactile:
            groups["tactile"] = tactile
        if self.config.include_proprioception:
            groups["proprioception"] = robot
        if self.config.include_retargeting:
            groups["retargeting"] = retargeting
        if self.config.include_object:
            groups["object"] = object_state
        if self.config.include_controller_telemetry:
            groups["controller"] = self._controller_features(
                observation,
                proprioception.q,
            )
        if self.config.observation_mode == "dict":
            return groups
        return np.concatenate(tuple(groups.values())).astype(np.float32, copy=False)

    def _controller_features(
        self,
        observation: RLReadyObservation,
        q: np.ndarray,
    ) -> np.ndarray:
        assert self._q_lower is not None
        assert self._q_upper is not None
        assert self._q_span is not None
        applied_tracking_error = (self._last_q_target - q) / self._q_span
        limit_proximity = 1.0 - np.minimum(
            (q - self._q_lower) / self._q_span,
            (self._q_upper - q) / self._q_span,
        )
        limit_proximity = np.clip(limit_proximity, 0.0, 1.0)
        controller = observation.controller
        saturated = 0.0 if controller is None else float(controller.saturated_actuators)
        limit_hits = 0.0 if controller is None else float(controller.joint_limit_hits)
        return np.concatenate(
            (
                applied_tracking_error,
                limit_proximity,
                np.asarray(
                    [
                        saturated / self.command_joint_count,
                        limit_hits / self.command_joint_count,
                    ],
                    dtype=np.float32,
                ),
            )
        ).astype(np.float32, copy=False)

    def _assert_observation(self, observation: np.ndarray | dict[str, np.ndarray]) -> None:
        if isinstance(observation, dict):
            for name, value in observation.items():
                if not np.all(np.isfinite(value)):
                    raise FloatingPointError(f"Observation group {name} contains NaN or Inf")
        elif not np.all(np.isfinite(observation)):
            raise FloatingPointError("Observation contains NaN or Inf")
        if not self.observation_space.contains(observation):
            raise RuntimeError("Observation does not satisfy the configured Gymnasium space")

    def _reward_terms(
        self,
        observation: RLReadyObservation,
        contacts: ContactMetrics,
        *,
        delta_q: np.ndarray,
        q_target: np.ndarray,
        previous_delta_q: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> dict[str, float]:
        assert self._q_span is not None
        weights = self.config.reward_weights
        aggregate = observation.tactile.aggregate
        bottle = self._episode_env.scene.bottle_state()
        finger_count = sum(count > 0 for count in contacts.finger_contacts.values())
        safe_contact = contacts.maximum_penetration <= self.config.thresholds.max_penetration
        unsupported_contact = not contacts.support_contact and self._phase != PHASE_GRASPING
        contact_fraction = min(finger_count / self.config.thresholds.min_fingers, 1.0)
        contact = (
            weights.contact * contact_fraction
            if safe_contact and unsupported_contact
            else 0.0
        )
        thumb = (
            weights.thumb_contact
            if safe_contact and unsupported_contact and contacts.thumb_contact
            else 0.0
        )
        force_quality = 0.0
        excessive_force = 0.0
        if safe_contact and unsupported_contact and contacts.contact_count > 0:
            normalized_force_error = (
                contacts.total_normal_force - self.config.force_target
            ) / self.config.force_target
            force_quality = weights.force_quality * float(
                np.exp(-(normalized_force_error * normalized_force_error))
            )
            excessive_force = -weights.excessive_force_penalty * max(
                0.0,
                (contacts.total_normal_force - self.config.force_soft_limit)
                / self.config.force_soft_limit,
            )
        linear_speed = float(np.linalg.norm(bottle.linear_velocity))
        angular_speed = float(np.linalg.norm(bottle.angular_velocity))
        stability = 0.0
        if safe_contact and unsupported_contact and contacts.contact_count > 0:
            stability = weights.stability * float(
                np.exp(
                    -linear_speed / self.config.thresholds.max_linear_speed
                    -angular_speed / self.config.thresholds.max_angular_speed
                )
            )
        lift_height = self._lift_height(bottle.position)
        lift_progress = 0.0
        if unsupported_contact and contacts.contact_count > 0:
            lift_progress = weights.lift_progress * max(
                0.0,
                lift_height - self._previous_lift_height,
            ) / self.config.minimum_lift_height
        self._previous_lift_height = max(self._previous_lift_height, lift_height)
        # Pay for new stable-hold time only; the best run so far is remembered,
        # so losing and regaining stability cannot be paid twice.
        hold_progress = weights.hold_progress * max(
            0.0,
            self._maximum_stable_hold_time - self._rewarded_hold_time,
        ) / self.config.hold_duration
        self._rewarded_hold_time = max(self._rewarded_hold_time, self._maximum_stable_hold_time)
        slip_penalty = -weights.slip_penalty * min(float(aggregate.slip_score), 5.0)
        object_motion = 0.0
        if self._phase == PHASE_GRASPING:
            object_motion = -weights.object_motion_penalty * (
                linear_speed / self.config.thresholds.max_linear_speed
                + angular_speed / self.config.thresholds.max_angular_speed
                + observation.object.displacement / self.config.thresholds.max_bottle_drift
            )
        tracking_error = float(np.linalg.norm(observation.proprioception.q_error / self._q_span))
        tracking = -weights.tracking_penalty * tracking_error / np.sqrt(self.command_joint_count)
        residual_norm = float(np.linalg.norm(delta_q / self._q_span))
        residual = -weights.residual_penalty * residual_norm / np.sqrt(self.command_joint_count)
        residual_smoothness = -weights.residual_smoothness_penalty * float(
            np.linalg.norm((delta_q - previous_delta_q) / self._q_span)
        ) / np.sqrt(self.command_joint_count)
        torque_limit = max(float(self.config.scene_config.torque_limit), 1e-9)
        torque_penalty = -weights.torque_penalty * float(
            np.mean(np.abs(observation.proprioception.torque)) / torque_limit
        )
        q = observation.proprioception.q
        lower_distance = (q - self._q_lower) / self._q_span
        upper_distance = (self._q_upper - q) / self._q_span
        target_lower_distance = (q_target - self._q_lower) / self._q_span
        target_upper_distance = (self._q_upper - q_target) / self._q_span
        # Only joints the residual pushes towards a limit count. The reference
        # grasp itself may sit on a limit; that is not something the policy
        # chose and penalising it would only add a constant to every step.
        nominal_target = np.clip(q_target - delta_q, self._q_lower, self._q_upper)
        nominal_limit_distance = np.minimum(
            (nominal_target - self._q_lower) / self._q_span,
            (self._q_upper - nominal_target) / self._q_span,
        )
        target_limit_distance = np.minimum(target_lower_distance, target_upper_distance)
        pushed_towards_limit = target_limit_distance < nominal_limit_distance - 1e-9
        near_limit_fraction = float(
            np.mean(
                (np.minimum(lower_distance, upper_distance) < self.config.joint_limit_margin)
                & pushed_towards_limit
            )
        )
        target_near_limit_fraction = float(
            np.mean((target_limit_distance < self.config.target_limit_margin) & pushed_towards_limit)
        )
        joint_limit = -weights.joint_limit_penalty * (
            near_limit_fraction
            + target_near_limit_fraction
            + (0.0 if observation.controller is None else observation.controller.joint_limit_hits / self.command_joint_count)
        )
        penetration_fraction = contacts.maximum_penetration / self.config.thresholds.max_penetration
        penetration = -weights.penetration_penalty * float(
            np.clip(
                (penetration_fraction - PENETRATION_FREE_FRACTION) / (1.0 - PENETRATION_FREE_FRACTION),
                0.0,
                5.0,
            )
        )
        terminal = 0.0
        if self._success:
            terminal = weights.success
        elif terminated:
            terminal = -weights.failure
        elif truncated:
            terminal = -weights.truncation
        return {
            "contact": float(contact),
            "thumb_contact": float(thumb),
            "force_quality": float(force_quality),
            "stability": float(stability),
            "lift_progress": float(lift_progress),
            "hold_progress": float(hold_progress),
            "slip_penalty": float(slip_penalty),
            "object_motion_penalty": float(object_motion),
            "tracking_penalty": float(tracking),
            "residual_penalty": float(residual),
            "residual_smoothness_penalty": float(residual_smoothness),
            "torque_penalty": float(torque_penalty),
            "joint_limit_penalty": float(joint_limit),
            "penetration_penalty": float(penetration),
            "excessive_force_penalty": float(excessive_force),
            "terminal": float(terminal),
        }

    @staticmethod
    def _zero_reward_terms() -> dict[str, float]:
        return {
            "contact": 0.0,
            "thumb_contact": 0.0,
            "force_quality": 0.0,
            "stability": 0.0,
            "lift_progress": 0.0,
            "hold_progress": 0.0,
            "slip_penalty": 0.0,
            "object_motion_penalty": 0.0,
            "tracking_penalty": 0.0,
            "residual_penalty": 0.0,
            "residual_smoothness_penalty": 0.0,
            "torque_penalty": 0.0,
            "joint_limit_penalty": 0.0,
            "penetration_penalty": 0.0,
            "excessive_force_penalty": 0.0,
            "terminal": 0.0,
        }

    def _lift_height(self, position: np.ndarray) -> float:
        if self._z_reference is None:
            return 0.0
        return float(position[2] - self._z_reference)

    def _empty_metrics(self) -> dict[str, float]:
        return {
            "cumulative_reward": 0.0,
            "control_steps": 0.0,
            "physics_samples": 0.0,
            "simulated_duration": 0.0,
            "normal_force_sum": 0.0,
            "tangential_force_sum": 0.0,
            "maximum_normal_force": 0.0,
            "maximum_object_velocity": 0.0,
            "maximum_tracking_error": 0.0,
            "tracking_error_sum": 0.0,
            "maximum_residual": 0.0,
            "residual_sum": 0.0,
            "maximum_torque": 0.0,
            "torque_sum": 0.0,
            "joint_limit_events": 0.0,
            "penetration_events": 0.0,
            "maximum_penetration": 0.0,
            "slip_steps": 0.0,
            "slip_duration": 0.0,
            "contact_duration": 0.0,
            "thumb_contact_duration": 0.0,
            "maximum_finger_contacts": 0.0,
            "maximum_lift_height": 0.0,
        }

    def _accumulate_physics_metrics(
        self,
        contacts: ContactMetrics,
        bottle,
        telemetry: ControllerTelemetry,
        timestep: float,
    ) -> None:
        assert self._q_span is not None
        self._metrics["simulated_duration"] += timestep
        self._metrics["physics_samples"] += 1.0
        self._metrics["normal_force_sum"] += contacts.total_normal_force
        self._metrics["tangential_force_sum"] += contacts.total_tangential_force
        self._metrics["maximum_normal_force"] = max(
            self._metrics["maximum_normal_force"], contacts.total_normal_force
        )
        self._metrics["maximum_object_velocity"] = max(
            self._metrics["maximum_object_velocity"],
            float(np.linalg.norm(bottle.linear_velocity)),
        )
        tracking = float(np.max(np.abs(telemetry.error)))
        self._metrics["maximum_tracking_error"] = max(
            self._metrics["maximum_tracking_error"], tracking
        )
        self._metrics["tracking_error_sum"] += tracking
        torque = float(np.max(np.abs(telemetry.torque)))
        self._metrics["maximum_torque"] = max(self._metrics["maximum_torque"], torque)
        self._metrics["torque_sum"] += float(np.mean(np.abs(telemetry.torque)))
        self._metrics["joint_limit_events"] += float(telemetry.limit_hit_count)
        if contacts.maximum_penetration > self.config.thresholds.max_penetration:
            self._metrics["penetration_events"] += 1.0
        self._metrics["maximum_penetration"] = max(
            self._metrics["maximum_penetration"], contacts.maximum_penetration
        )
        if contacts.contact_count > 0:
            self._metrics["contact_duration"] += timestep
        if contacts.thumb_contact:
            self._metrics["thumb_contact_duration"] += timestep
        self._metrics["maximum_finger_contacts"] = max(
            self._metrics["maximum_finger_contacts"],
            float(sum(count > 0 for count in contacts.finger_contacts.values())),
        )
        self._metrics["maximum_lift_height"] = max(
            self._metrics["maximum_lift_height"], self._lift_height(bottle.position)
        )

    def _record_tactile_observation(self, observation: RLReadyObservation) -> None:
        if observation.tactile.aggregate.slip_detected:
            self._metrics["slip_steps"] += 1.0
            self._metrics["slip_duration"] += (
                self.config.control_decimation * self.config.scene_config.timestep
            )
        if self._episode_env is None or self._episode_env.logger is None:
            return
        self._episode_env.logger.record(
            CombinedObservation(
                tactile=observation.tactile,
                proprioception=observation.proprioception,
                object=observation.object,
            ),
            frame=self._physics_steps,
            phase=self._phase,
        )

    def _record_step(
        self,
        observation: RLReadyObservation,
        reward: float,
        reward_terms: dict[str, float],
        action: np.ndarray,
        delta_q: np.ndarray,
        applied_q_ref: np.ndarray,
        q_target: np.ndarray,
    ) -> None:
        self._step_records.append(
            {
                "control_step": self._episode_steps,
                "physics_step": self._physics_steps,
                "physics_substeps_executed": self._last_step_substeps,
                "q_ref_index": self._active_q_ref_index,
                "simulation_time": float(self._episode_env.scene.data.time),
                "phase": self._phase,
                "phase_reached": (
                    self._protocol.phase_reached if self._protocol is not None else self._phase
                ),
                "reward": reward,
                "action": json.dumps(action.tolist()),
                "delta_q": json.dumps(delta_q.tolist()),
                "q_ref_applied": json.dumps(applied_q_ref.tolist()),
                "retarget_loss": self._active_q_ref_loss,
                "q_ref_next": json.dumps(observation.retargeting.q_ref.tolist()),
                "q_target": json.dumps(q_target.tolist()),
                "target_clipped": int(
                    not np.allclose(q_target, applied_q_ref + delta_q)
                ),
                "q_error": json.dumps(observation.retargeting.q_error.tolist()),
                "object_position": json.dumps(observation.object.position.tolist()),
                "object_linear_velocity": json.dumps(
                    observation.object.linear_velocity.tolist()
                ),
                "object_angular_velocity": json.dumps(
                    observation.object.angular_velocity.tolist()
                ),
                "contact_count": observation.tactile.aggregate.total_contact_count,
                "contacting_finger_count": observation.tactile.aggregate.contacting_finger_count,
                "total_normal_force": observation.tactile.aggregate.total_normal_force,
                "total_tangential_force": observation.tactile.aggregate.total_tangential_force,
                "slip_detected": int(observation.tactile.aggregate.slip_detected),
                "slip_score": observation.tactile.aggregate.slip_score,
                "maximum_penetration": (
                    0.0 if self._last_contacts is None else self._last_contacts.maximum_penetration
                ),
                **{f"reward_{key}": value for key, value in reward_terms.items()},
            }
        )

    def _info(
        self,
        *,
        reward_terms: dict[str, float],
        reset: bool = False,
        action_clipped: bool = False,
        target_clipped: bool = False,
        executed_substeps: int = 0,
    ) -> dict[str, object]:
        bottle = self._episode_env.scene.bottle_state() if self._episode_env else None
        info: dict[str, object] = {
            "phase": self._phase,
            "success": self._success,
            "failure_reason": self._failure_reason or None,
            "reward_terms": dict(reward_terms),
            "q_ref": self._current_q_ref.copy(),
            "q_ref_applied": self._last_applied_q_ref.copy(),
            "q_ref_index": self._active_q_ref_index,
            "retarget_loss": self._active_q_ref_loss,
            "delta_q": self._last_delta_q.copy(),
            "q_target": self._last_q_target.copy(),
            "stable_hold_time": self._stable_hold_time,
            "maximum_stable_hold_time": self._maximum_stable_hold_time,
            "lift_height": 0.0 if bottle is None else self._lift_height(bottle.position),
            "action_clipped": action_clipped,
            "target_clipped": target_clipped,
            "executed_substeps": executed_substeps,
            "physics_substeps_executed": executed_substeps,
        }
        if reset:
            info.update(
                {
                    "interface": self.interface_spec(),
                    "episode_id": self._episode_index,
                    "episode_seed": self._episode_seed,
                }
            )
        return info

    def _save_episode_artifacts(self) -> None:
        if (
            self._artifacts_saved
            or not self.config.record_episode_artifacts
            or self.config.artifact_root is None
            or self._episode_env is None
        ):
            return
        episode_dir = Path(self.config.artifact_root) / "episodes" / f"episode_{self._episode_index:04d}"
        episode_dir.mkdir(parents=True, exist_ok=True)
        metrics = self.episode_metrics()
        metadata = {
            "environment_config": asdict(self.config),
            "interface": self.interface_spec(),
            "episode_metrics": metrics,
        }
        if self._episode_env.logger is not None and self._episode_env.logger.sample_count:
            self._episode_env.save_tactile_artifacts(episode_dir, metadata=metadata)
        if self._step_records:
            path = episode_dir / "rl_steps.csv"
            fieldnames = list(
                dict.fromkeys(
                    key for row in self._step_records for key in row
                )
            )
            with path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self._step_records)
        (episode_dir / "metrics.json").write_text(
            json.dumps(_json_ready(metrics), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        self._artifacts_saved = True


def _json_ready(value: Any) -> Any:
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