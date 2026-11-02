from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from simulation.dex5_physics_scene import ContactMetrics


PHASE_GRASPING = "GRASPING"
PHASE_LIFTING = "LIFTING"
PHASE_HOLDING = "HOLDING"
PHASE_SUCCESS = "SUCCESS"
PHASE_FAILED = "FAILED"


class GraspThresholds(Protocol):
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
class GraspProtocolConfig:
    """Fixed physical success criteria for one incremental grasp episode."""

    thresholds: GraspThresholds
    timestep: float
    maximum_retarget_loss: float
    settle_duration: float
    minimum_lift_height: float
    lift_timeout: float
    base_lift_height: float
    base_lift_speed: float
    base_lift_completion_tolerance: float
    hold_duration: float
    hold_timeout: float

    def __post_init__(self) -> None:
        if self.timestep <= 0:
            raise ValueError("timestep must be positive")
        if self.settle_duration < 0:
            raise ValueError("settle_duration must be nonnegative")
        if self.minimum_lift_height <= 0:
            raise ValueError("minimum_lift_height must be positive")
        if self.lift_timeout <= 0:
            raise ValueError("lift_timeout must be positive")
        if self.base_lift_height < self.minimum_lift_height:
            raise ValueError("base_lift_height must be at least minimum_lift_height")
        if self.base_lift_speed <= 0:
            raise ValueError("base_lift_speed must be positive")
        if self.base_lift_completion_tolerance < 0:
            raise ValueError("base_lift_completion_tolerance must be nonnegative")
        if self.hold_duration <= 0 or self.hold_timeout < self.hold_duration:
            raise ValueError("Invalid hold duration or timeout")


@dataclass(frozen=True)
class GraspProtocolDecision:
    """State after one post-physics sample, plus side effects for the caller."""

    phase: str
    phase_reached: str
    success: bool
    terminal: bool
    reason: str
    release_support: bool
    grasp_completed: bool
    grasp_completed_time: float | None
    lift_started: bool
    lift_started_time: float | None
    base_lift_completed: bool
    base_lift_completed_time: float | None
    lift_threshold_reached: bool
    lift_time: float | None
    stable_hold_time: float
    maximum_stable_hold_time: float
    z_reference: float | None
    lift_height: float
    issues: tuple[str, ...]


def quaternion_distance(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first /= max(np.linalg.norm(first), 1e-12)
    second /= max(np.linalg.norm(second), 1e-12)
    return float(2.0 * np.arccos(np.clip(abs(float(np.dot(first, second))), 0.0, 1.0)))


def hard_failure_reason(
    contacts: ContactMetrics,
    bottle,
    *,
    thresholds: GraspThresholds,
    floor_z: float,
    bottle_height: float,
) -> str | None:
    if contacts.floor_contact:
        return "BOTTLE_TOUCHED_FLOOR"
    if bottle.position[2] - bottle_height * 0.5 < floor_z - 0.002:
        return "BOTTLE_FELL_BELOW_FLOOR"
    if bottle.distance_to_hand > thresholds.max_hand_distance:
        return "BOTTLE_ESCAPED_HAND"
    if contacts.maximum_penetration > thresholds.max_penetration:
        return "EXCESSIVE_CONTACT_PENETRATION"
    return None


def grasp_issues(
    contacts: ContactMetrics,
    bottle,
    *,
    thresholds: GraspThresholds,
    maximum_retarget_loss: float,
    allow_support_contact: bool,
) -> list[str]:
    """Return shared contact/grasp validity issues before holding begins."""

    issues: list[str] = []
    distinct_fingers = sum(count > 0 for count in contacts.finger_contacts.values())
    if contacts.contact_count < thresholds.min_contacts:
        issues.append("INSUFFICIENT_HAND_CONTACT")
    if distinct_fingers < thresholds.min_fingers:
        issues.append("INSUFFICIENT_FINGER_CONTACT")
    if thresholds.require_thumb and not contacts.thumb_contact:
        issues.append("NO_THUMB_CONTACT")
    if contacts.total_normal_force < thresholds.min_normal_force:
        issues.append("INSUFFICIENT_NORMAL_FORCE")
    if bottle.distance_to_hand > thresholds.max_hand_distance:
        issues.append("BOTTLE_ESCAPED_HAND")
    if contacts.maximum_penetration > thresholds.max_penetration:
        issues.append("EXCESSIVE_CONTACT_PENETRATION")
    if contacts.support_contact and not allow_support_contact:
        issues.append("SUPPORT_CONTACT_DURING_LIFT")
    if maximum_retarget_loss > thresholds.max_retarget_loss:
        issues.append("RETARGETING_ERROR")
    return issues


def stable_issues(
    contacts: ContactMetrics,
    bottle,
    *,
    thresholds: GraspThresholds,
    bottle_reference_position: np.ndarray,
    bottle_reference_quaternion: np.ndarray,
    maximum_retarget_loss: float,
) -> list[str]:
    """Return shared post-lift stable-hold validity issues."""

    issues = grasp_issues(
        contacts,
        bottle,
        thresholds=thresholds,
        maximum_retarget_loss=maximum_retarget_loss,
        allow_support_contact=False,
    )
    if np.linalg.norm(bottle.linear_velocity) > thresholds.max_linear_speed:
        issues.append("BOTTLE_SLIPPING")
    if np.linalg.norm(bottle.angular_velocity) > thresholds.max_angular_speed:
        issues.append("BOTTLE_ROTATING")
    if np.linalg.norm(bottle.position - bottle_reference_position) > thresholds.max_bottle_drift:
        issues.append("EXCESSIVE_BOTTLE_DRIFT")
    if quaternion_distance(bottle.quaternion, bottle_reference_quaternion) > thresholds.max_orientation_drift:
        issues.append("EXCESSIVE_ORIENTATION_DRIFT")
    return issues


class IncrementalGraspEvaluator:
    """One authoritative post-physics grasp/lift/hold state machine.

    Callers perform control and physics, then call :meth:`advance` once with
    the resulting contact and bottle samples. The returned event tells the
    caller when to release the initial support or stop the episode. This keeps
    the evaluator independent from Gymnasium, viewers, controllers, and
    tactile logging while making its success criteria reusable.
    """

    def __init__(self, config: GraspProtocolConfig) -> None:
        self.config = config
        self._settle_budget = max(1, int(round(config.settle_duration / config.timestep)))
        self._lift_budget = max(1, int(round(config.lift_timeout / config.timestep)))
        required_hold_steps = max(1, int(round(config.hold_duration / config.timestep)))
        self._hold_budget = max(
            required_hold_steps,
            int(round(config.hold_timeout / config.timestep)),
        )
        self._required_hold_steps = required_hold_steps
        self.reset()

    def reset(self) -> None:
        self.phase = PHASE_GRASPING
        self.phase_reached = PHASE_GRASPING
        self.success = False
        self.reason = ""
        self.settle_samples = 0
        self.lift_samples = 0
        self.hold_samples = 0
        self.stable_steps = 0
        self.maximum_stable_steps = 0
        self.z_reference: float | None = None
        self.hold_reference_position: np.ndarray | None = None
        self.hold_reference_quaternion: np.ndarray | None = None
        self.grasp_completed_time: float | None = None
        self.lift_started_time: float | None = None
        self.base_lift_completed = False
        self.base_lift_completed_time: float | None = None
        self.lift_threshold_reached = False
        self.lift_time: float | None = None
        self.last_issues: tuple[str, ...] = ()
        self.last_lift_height = 0.0

    @property
    def terminal(self) -> bool:
        return self.phase in {PHASE_SUCCESS, PHASE_FAILED}

    @property
    def stable_hold_time(self) -> float:
        return self.stable_steps * self.config.timestep

    @property
    def maximum_stable_hold_time(self) -> float:
        return self.maximum_stable_steps * self.config.timestep

    def base_lift_command(self) -> tuple[float, float]:
        """Return the next command using the original evaluator's timing."""

        if self.phase == PHASE_LIFTING:
            target = min(
                self.config.base_lift_height,
                self.config.base_lift_speed
                * (self.lift_samples + 1)
                * self.config.timestep,
            )
            velocity = self.config.base_lift_speed if target < self.config.base_lift_height else 0.0
            return target, velocity
        if self.phase in {PHASE_HOLDING, PHASE_SUCCESS}:
            return self.config.base_lift_height, 0.0
        return 0.0, 0.0

    def advance(
        self,
        contacts: ContactMetrics,
        bottle,
        *,
        simulation_time: float,
        floor_z: float,
        bottle_height: float,
        replay_complete: bool,
        base_lift_target: float,
        base_lift_position: float,
    ) -> GraspProtocolDecision:
        """Consume one post-physics sample and return the authoritative state."""

        release_support = False
        hard_failure = hard_failure_reason(
            contacts,
            bottle,
            thresholds=self.config.thresholds,
            floor_z=floor_z,
            bottle_height=bottle_height,
        )
        if hard_failure is not None:
            self._fail(hard_failure)
            return self._decision(release_support)

        if self.z_reference is not None:
            self.last_lift_height = float(bottle.position[2] - self.z_reference)

        if self.phase == PHASE_GRASPING:
            if not replay_complete:
                self.last_issues = ()
                return self._decision(release_support)
            self.settle_samples += 1
            issues = grasp_issues(
                contacts,
                bottle,
                thresholds=self.config.thresholds,
                maximum_retarget_loss=self.config.maximum_retarget_loss,
                allow_support_contact=True,
            )
            self.last_issues = tuple(issues)
            if not issues:
                self.phase = PHASE_LIFTING
                self.phase_reached = PHASE_LIFTING
                self.z_reference = float(bottle.position[2])
                self.grasp_completed_time = simulation_time
                self.lift_started_time = simulation_time
                release_support = True
            elif self.settle_samples >= self._settle_budget:
                self._fail("GRASP_NOT_ESTABLISHED")
            return self._decision(release_support)

        if self.phase == PHASE_LIFTING:
            self.lift_samples += 1
            issues = grasp_issues(
                contacts,
                bottle,
                thresholds=self.config.thresholds,
                maximum_retarget_loss=self.config.maximum_retarget_loss,
                allow_support_contact=False,
            )
            self.last_issues = tuple(issues)
            if issues:
                self._fail("GRASP_LOST_DURING_LIFT")
                return self._decision(release_support)
            assert self.z_reference is not None
            lift_height = float(bottle.position[2] - self.z_reference)
            if (
                not self.base_lift_completed
                and base_lift_target >= self.config.base_lift_height
                and base_lift_position
                >= self.config.base_lift_height - self.config.base_lift_completion_tolerance
            ):
                self.base_lift_completed = True
                assert self.lift_started_time is not None
                self.base_lift_completed_time = simulation_time - self.lift_started_time
            if self.base_lift_completed and lift_height >= self.config.minimum_lift_height:
                self.lift_threshold_reached = True
                assert self.lift_started_time is not None
                self.lift_time = simulation_time - self.lift_started_time
                self.phase = PHASE_HOLDING
                self.phase_reached = PHASE_HOLDING
                self.hold_reference_position = bottle.position.copy()
                self.hold_reference_quaternion = bottle.quaternion.copy()
                self.stable_steps = 0
            elif self.lift_samples >= self._lift_budget:
                self._fail("LIFT_THRESHOLD_NOT_REACHED")
            return self._decision(release_support)

        if self.phase == PHASE_HOLDING:
            self.hold_samples += 1
            assert self.z_reference is not None
            if self.hold_reference_position is None:
                self.hold_reference_position = bottle.position.copy()
                self.hold_reference_quaternion = bottle.quaternion.copy()
            assert self.hold_reference_quaternion is not None
            issues = stable_issues(
                contacts,
                bottle,
                thresholds=self.config.thresholds,
                bottle_reference_position=self.hold_reference_position,
                bottle_reference_quaternion=self.hold_reference_quaternion,
                maximum_retarget_loss=self.config.maximum_retarget_loss,
            )
            if bottle.position[2] - self.z_reference < self.config.minimum_lift_height:
                issues.append("LIFT_HEIGHT_BELOW_THRESHOLD")
            self.last_issues = tuple(issues)
            if issues:
                self.maximum_stable_steps = max(self.maximum_stable_steps, self.stable_steps)
                self.stable_steps = 0
                self.hold_reference_position = None
                self.hold_reference_quaternion = None
            else:
                self.stable_steps += 1
                self.maximum_stable_steps = max(self.maximum_stable_steps, self.stable_steps)
                if self.stable_steps >= self._required_hold_steps:
                    self.phase = PHASE_SUCCESS
                    self.phase_reached = PHASE_SUCCESS
                    self.success = True
                    self.reason = "LIFT_AND_STABLE_HOLD_COMPLETED"
                    return self._decision(release_support)
            if self.hold_samples >= self._hold_budget:
                self._fail("FIVE_SECOND_HOLD_NOT_ACHIEVED")
            return self._decision(release_support)

        return self._decision(release_support)

    def _fail(self, reason: str) -> None:
        self.phase = PHASE_FAILED
        self.success = False
        self.reason = reason

    def _decision(self, release_support: bool) -> GraspProtocolDecision:
        return GraspProtocolDecision(
            phase=self.phase,
            phase_reached=self.phase_reached,
            success=self.success,
            terminal=self.terminal,
            reason=self.reason,
            release_support=release_support,
            grasp_completed=self.grasp_completed_time is not None,
            grasp_completed_time=self.grasp_completed_time,
            lift_started=self.lift_started_time is not None,
            lift_started_time=self.lift_started_time,
            base_lift_completed=self.base_lift_completed,
            base_lift_completed_time=self.base_lift_completed_time,
            lift_threshold_reached=self.lift_threshold_reached,
            lift_time=self.lift_time,
            stable_hold_time=self.stable_hold_time,
            maximum_stable_hold_time=self.maximum_stable_hold_time,
            z_reference=self.z_reference,
            lift_height=self.last_lift_height,
            issues=self.last_issues,
        )