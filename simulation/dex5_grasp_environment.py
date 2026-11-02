from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from simulation.dex5_physics_scene import ControllerTelemetry, Dex5PhysicsScene, SceneConfig
from tactile import CombinedObservation, Dex5TactileSensor, TactileLogArtifacts, TactileLogger


@dataclass(frozen=True)
class TactileEpisodeConfig:
    """Configuration for one scene-owned tactile episode."""

    observation_interval: int = 1
    include_raw_contacts: bool = False
    slip_speed_threshold: float = 0.05
    slip_angular_speed_threshold: float = 1.0
    slip_friction_ratio_threshold: float = 0.9
    slip_displacement_threshold: float = 0.03

    def __post_init__(self) -> None:
        if self.observation_interval <= 0:
            raise ValueError("observation_interval must be positive")
        for name in (
            "slip_speed_threshold",
            "slip_angular_speed_threshold",
            "slip_friction_ratio_threshold",
            "slip_displacement_threshold",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class RetargetingObservation:
    """Desired command-joint pose in the existing Dex5 retargeter ordering."""

    frame_index: int
    source_index: int | None
    q_ref: np.ndarray
    q_error: np.ndarray


@dataclass(frozen=True)
class ControllerObservation:
    """Optional full-joint controller telemetry with explicit joint ordering."""

    joint_names: tuple[str, ...]
    target: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    error: np.ndarray
    torque: np.ndarray
    saturated_actuators: int
    joint_limit_hits: int


@dataclass(frozen=True)
class RLReadyObservation:
    """Structured observation boundary for a future residual controller.

    The numerical vector remains the established 148-value tactile interface.
    `retargeting` is a named view of q_ref/q_error already present in the
    proprioception portion of that vector, so it does not duplicate values.
    """

    tactile: Any
    proprioception: Any
    retargeting: RetargetingObservation
    object: Any
    vector: np.ndarray
    controller: ControllerObservation | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "tactile": self.tactile,
            "proprioception": self.proprioception,
            "retargeting": self.retargeting,
            "object": self.object,
            "controller": self.controller,
        }


@dataclass(frozen=True)
class ObservationDimensions:
    """Fixed vector dimensions, including the non-duplicated retargeting view."""

    tactile: int
    proprioception: int
    retargeting_view: int
    object: int
    combined: int

    def as_dict(self) -> dict[str, int]:
        return {
            "tactile": self.tactile,
            "proprioception": self.proprioception,
            "retargeting_view": self.retargeting_view,
            "object": self.object,
            "combined": self.combined,
        }


class Dex5GraspEnvironment:
    """One isolated Dex5 scene with tactile logging and baseline control.

    This class deliberately does not define rewards, policies, or residual
    commands. It owns the reset/observation/control boundary used by the
    evaluator today and can later be wrapped by Gymnasium without changing the
    retargeter, scene, or tactile representation.
    """

    def __init__(
        self,
        scene: Dex5PhysicsScene,
        *,
        tactile_config: TactileEpisodeConfig,
        enable_logger: bool = True,
    ) -> None:
        self.scene = scene
        self.tactile_config = tactile_config
        self.sensor = Dex5TactileSensor.from_scene(
            scene,
            slip_speed_threshold=tactile_config.slip_speed_threshold,
            slip_angular_speed_threshold=tactile_config.slip_angular_speed_threshold,
            slip_friction_ratio_threshold=tactile_config.slip_friction_ratio_threshold,
            slip_displacement_threshold=tactile_config.slip_displacement_threshold,
        )
        self.logger = (
            TactileLogger(
                self.sensor,
                include_raw_contacts=tactile_config.include_raw_contacts,
            )
            if enable_logger
            else None
        )
        self._last_observation: RLReadyObservation | None = None
        self._physics_steps = 0
        self._closed = False

    @classmethod
    def create(
        cls,
        scene_config: SceneConfig,
        *,
        tactile_config: TactileEpisodeConfig,
        enable_logger: bool = True,
    ) -> Dex5GraspEnvironment:
        return cls(
            Dex5PhysicsScene.create(scene_config),
            tactile_config=tactile_config,
            enable_logger=enable_logger,
        )

    def __enter__(self) -> Dex5GraspEnvironment:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self.scene.close()
            self._closed = True

    @property
    def observation_dimensions(self) -> ObservationDimensions:
        command_joint_count = len(self.sensor.command_joint_names)
        dimensions = ObservationDimensions(
            tactile=self.sensor.tactile_dim,
            proprioception=self.sensor.proprioception_dim,
            retargeting_view=2 * command_joint_count,
            object=self.sensor.OBJECT_DIM,
            combined=self.sensor.combined_dim,
        )
        expected_combined = (
            dimensions.tactile + dimensions.proprioception + dimensions.object
        )
        if dimensions.combined != expected_combined:
            raise RuntimeError(
                "Inconsistent tactile observation dimensions: "
                f"combined={dimensions.combined}, expected={expected_combined}"
            )
        return dimensions

    @property
    def last_observation(self) -> RLReadyObservation | None:
        return self._last_observation

    @property
    def physics_steps(self) -> int:
        return self._physics_steps

    def reset(
        self,
        *,
        q_ref: np.ndarray | None = None,
        initial_q_ref: np.ndarray | None = None,
        frame_index: int = 0,
        source_index: int | None = None,
    ) -> RLReadyObservation:
        """Reset all MuJoCo and tactile state without changing scene geometry."""

        self._ensure_open()
        q_ref_array = self._validated_q_ref(q_ref)
        reset_q_ref = (
            q_ref_array
            if initial_q_ref is None
            else self._validated_q_ref(initial_q_ref)
        )
        self.scene.reset(np.asarray(reset_q_ref, dtype=np.float32))
        self.sensor.reset(self.scene.data)
        if self.logger is not None:
            self.logger.clear()
        self._physics_steps = 0
        return self.get_observation(
            q_ref=q_ref_array,
            frame_index=frame_index,
            source_index=source_index,
        )

    def get_observation(
        self,
        *,
        q_ref: np.ndarray | None = None,
        telemetry: ControllerTelemetry | None = None,
        frame_index: int = 0,
        source_index: int | None = None,
    ) -> RLReadyObservation:
        """Read raw and fixed-length observations from the current MuJoCo state."""

        self._ensure_open()
        q_ref_array = self._validated_q_ref(q_ref)
        combined = self.sensor.observe(
            self.scene.data,
            q_ref=q_ref_array,
            telemetry=telemetry,
        )
        return self._build_observation(
            combined,
            frame_index=frame_index,
            source_index=source_index,
            telemetry=telemetry,
        )

    def step_baseline(
        self,
        q_ref: np.ndarray,
        *,
        kp: float,
        kd: float,
        physics_steps: int | None = None,
        frame_index: int = 0,
        source_index: int | None = None,
        phase: str = "BASELINE",
    ) -> RLReadyObservation:
        """Advance the existing PD baseline for one observation transition."""

        return self.step_target(
            q_ref,
            q_ref=q_ref,
            kp=kp,
            kd=kd,
            physics_steps=physics_steps,
            frame_index=frame_index,
            source_index=source_index,
            phase=phase,
        )

    def step_target(
        self,
        q_target: np.ndarray,
        *,
        q_ref: np.ndarray,
        kp: float,
        kd: float,
        physics_steps: int | None = None,
        base_lift_target: float = 0.0,
        base_lift_velocity: float = 0.0,
        frame_index: int = 0,
        source_index: int | None = None,
        phase: str = "TARGET",
        record_observation: bool = True,
    ) -> RLReadyObservation:
        """Apply one command target while preserving nominal q_ref observations.

        `q_target` is the controller command. `q_ref` remains the retargeted
        nominal pose stored in proprioception, which lets a residual layer
        compare the applied correction with the human-derived trajectory.
        """

        self._ensure_open()
        q_target_array = self._validated_q_ref(q_target)
        q_ref_array = self._validated_q_ref(q_ref)
        substeps = (
            self.tactile_config.observation_interval
            if physics_steps is None
            else physics_steps
        )
        if substeps <= 0:
            raise ValueError("physics_steps must be positive")
        telemetry: ControllerTelemetry | None = None
        for _ in range(substeps):
            telemetry = self.scene.apply_pd_control(
                q_target_array,
                kp=kp,
                kd=kd,
                base_lift_target=base_lift_target,
                base_lift_velocity=base_lift_velocity,
            )
            self.scene.step()
            self._physics_steps += 1
        assert telemetry is not None
        observation = self.get_observation(
            q_ref=q_ref_array,
            telemetry=telemetry,
            frame_index=frame_index,
            source_index=source_index,
        )
        if self.logger is not None and record_observation:
            self.logger.record(
                observation=self._as_combined_observation(observation),
                frame=self._physics_steps,
                phase=phase,
            )
        return observation

    def step(
        self,
        action: np.ndarray | None,
        *,
        q_ref: np.ndarray,
        kp: float,
        kd: float,
        physics_steps: int | None = None,
        frame_index: int = 0,
        source_index: int | None = None,
        phase: str = "BASELINE",
    ) -> RLReadyObservation:
        """Baseline-only step placeholder for a later residual-action wrapper."""

        if action is not None:
            action_array = np.asarray(action, dtype=np.float64).reshape(-1)
            if action_array.size and not np.allclose(action_array, 0.0):
                raise NotImplementedError(
                    "Residual actions are intentionally not implemented; "
                    "use a no-op action or None for the q_ref baseline."
                )
        return self.step_baseline(
            q_ref,
            kp=kp,
            kd=kd,
            physics_steps=physics_steps,
            frame_index=frame_index,
            source_index=source_index,
            phase=phase,
        )

    def observe_from_evaluator(
        self,
        combined: CombinedObservation,
        *,
        frame_index: int,
        source_index: int | None,
        telemetry: ControllerTelemetry | None = None,
    ) -> RLReadyObservation:
        """Capture an evaluator-produced observation without re-reading contacts."""

        self._ensure_open()
        return self._build_observation(
            combined,
            frame_index=frame_index,
            source_index=source_index,
            telemetry=telemetry,
        )

    def run_baseline_episode(
        self,
        frames: Sequence[Any],
        *,
        evaluation_kwargs: Mapping[str, object],
        viewer: Any = None,
    ) -> Any:
        """Delegate success evaluation to the existing state machine unchanged."""

        self._ensure_open()
        if self.logger is not None:
            self.logger.clear()
        self._last_observation = None
        options = dict(evaluation_kwargs)
        for key in (
            "tactile_sensor",
            "tactile_logger",
            "tactile_observation_interval",
            "tactile_observation_callback",
        ):
            options.pop(key, None)
        options.update(
            {
                "tactile_sensor": self.sensor,
                "tactile_logger": self.logger,
                "tactile_observation_interval": self.tactile_config.observation_interval,
                "tactile_observation_callback": self._on_evaluator_observation,
            }
        )
        from simulation.oakink_dex5_grasp_eval import evaluate_grasp

        return evaluate_grasp(self.scene, frames, viewer=viewer, **options)

    def save_tactile_artifacts(
        self,
        output_directory: str | Path,
        *,
        metadata: Mapping[str, object],
    ) -> tuple[TactileLogArtifacts, dict[str, object]]:
        """Persist isolated trajectory data for the active episode."""

        self._ensure_open()
        if self.logger is None:
            raise RuntimeError("This environment was created without a tactile logger")
        metadata_with_dimensions = dict(metadata)
        metadata_with_dimensions.update(
            {
                "observation_dimensions": self.observation_dimensions.as_dict(),
                "observation_interval": self.tactile_config.observation_interval,
                "physics_timestep": float(self.scene.model.opt.timestep),
                "effective_observation_hz": 1.0
                / (
                    self.tactile_config.observation_interval
                    * float(self.scene.model.opt.timestep)
                ),
            }
        )
        artifacts = self.logger.save(output_directory, metadata=metadata_with_dimensions)
        return artifacts, self.logger.summary(metadata=metadata_with_dimensions)

    def _on_evaluator_observation(
        self,
        combined: CombinedObservation,
        q_ref: np.ndarray,
        telemetry: ControllerTelemetry,
        physics_step: int,
        phase: str,
        frame_index: int,
        source_index: int | None,
    ) -> None:
        del q_ref, phase
        self._physics_steps = physics_step + 1
        self.observe_from_evaluator(
            combined,
            frame_index=frame_index,
            source_index=source_index,
            telemetry=telemetry,
        )

    def _build_observation(
        self,
        combined: CombinedObservation,
        *,
        frame_index: int,
        source_index: int | None,
        telemetry: ControllerTelemetry | None = None,
    ) -> RLReadyObservation:
        vector = self.sensor.flatten_observation(combined)
        if vector.shape != (self.observation_dimensions.combined,):
            raise RuntimeError(
                "Unexpected combined observation shape: "
                f"{vector.shape}"
            )
        if not np.all(np.isfinite(vector)):
            raise FloatingPointError("RL-ready observation contains NaN or Inf")
        retargeting = RetargetingObservation(
            frame_index=frame_index,
            source_index=source_index,
            q_ref=combined.proprioception.q_ref.copy(),
            q_error=combined.proprioception.q_error.copy(),
        )
        observation = RLReadyObservation(
            tactile=combined.tactile,
            proprioception=combined.proprioception,
            retargeting=retargeting,
            object=combined.object,
            vector=vector.copy(),
            controller=self._controller_observation(telemetry),
        )
        self._last_observation = observation
        return observation

    @staticmethod
    def _as_combined_observation(observation: RLReadyObservation) -> CombinedObservation:
        return CombinedObservation(
            tactile=observation.tactile,
            proprioception=observation.proprioception,
            object=observation.object,
        )

    def _controller_observation(
        self,
        telemetry: ControllerTelemetry | None,
    ) -> ControllerObservation | None:
        if telemetry is None:
            return None
        return ControllerObservation(
            joint_names=tuple(self.scene.kinematics.joint_names),
            target=np.asarray(telemetry.target, dtype=np.float64).copy(),
            position=np.asarray(telemetry.position, dtype=np.float64).copy(),
            velocity=np.asarray(telemetry.velocity, dtype=np.float64).copy(),
            error=np.asarray(telemetry.error, dtype=np.float64).copy(),
            torque=np.asarray(telemetry.torque, dtype=np.float64).copy(),
            saturated_actuators=int(telemetry.saturated_count),
            joint_limit_hits=int(telemetry.limit_hit_count),
        )

    def _validated_q_ref(self, q_ref: np.ndarray | None) -> np.ndarray:
        joint_count = len(self.sensor.command_joint_names)
        if q_ref is None:
            return np.zeros(joint_count, dtype=np.float64)
        q_ref_array = np.asarray(q_ref, dtype=np.float64).reshape(-1)
        if q_ref_array.shape != (joint_count,):
            raise ValueError(
                f"Expected q_ref shape ({joint_count},), got {q_ref_array.shape}"
            )
        if not np.all(np.isfinite(q_ref_array)):
            raise ValueError("q_ref must contain only finite values")
        return q_ref_array.copy()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Dex5GraspEnvironment is closed")