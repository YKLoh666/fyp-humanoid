from __future__ import annotations

import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from simulation.dex5_physics_scene import ContactMetrics, ControllerTelemetry
from simulation.oakink_dex5_grasp_eval import (
    PHASE_HOLDING,
    PHASE_LIFTING,
    PHASE_SUCCESS,
    RetargetedFrame,
    SuccessThresholds,
    evaluate_grasp,
)


@dataclass(frozen=True)
class _Bottle:
    position: np.ndarray
    quaternion: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    distance_to_hand: float = 0.08


def _contacts(*, valid: bool = True) -> ContactMetrics:
    finger_contacts = {
        "thumb": 1 if valid else 0,
        "index": 1,
        "middle": 0,
        "ring": 0,
        "little": 0,
    }
    return ContactMetrics(
        contact_count=2 if valid else 1,
        finger_contacts=finger_contacts,
        palm_contacts=0,
        thumb_contact=valid,
        total_normal_force=1.0,
        total_tangential_force=0.1,
        maximum_penetration=0.001,
        floor_contact=False,
        support_contact=False,
        locations=(),
    )


class _FakeScene:
    def __init__(self, samples: list[tuple[float, bool]], timestep: float = 1.0):
        self.samples = samples
        self.sample_index = 0
        self.model = SimpleNamespace(opt=SimpleNamespace(timestep=timestep))
        self.data = SimpleNamespace(
            time=0.0,
            qpos=np.zeros(20, dtype=np.float64),
        )
        self.qpos_addresses = np.arange(20, dtype=np.int32)
        self.kinematics = SimpleNamespace(
            command_indices=np.arange(16, dtype=np.int32),
            lower=np.full(20, -2.0, dtype=np.float32),
            upper=np.full(20, 2.0, dtype=np.float32),
        )
        self.config = SimpleNamespace(bottle_height=0.12, floor_z=-1.0)
        self.support_released = False
        self.has_movable_base = True
        self.last_base_lift_telemetry = None
        self._base_lift_position = 0.0
        self._bottle = _Bottle(
            position=np.asarray([0.0, 0.0, 0.0]),
            quaternion=np.asarray([1.0, 0.0, 0.0, 0.0]),
            linear_velocity=np.zeros(3),
            angular_velocity=np.zeros(3),
        )
        self._contacts = _contacts(valid=True)

    def reset(self, initial_q_ref=None) -> None:
        self.sample_index = 0
        self.data.time = 0.0

    def update_target_sites(self, target_fingertips) -> None:
        del target_fingertips

    def release_support(self) -> None:
        self.support_released = True

    def base_lift_position(self) -> float:
        return self._base_lift_position

    def bottle_state(self) -> _Bottle:
        return self._bottle

    def contact_metrics(self) -> ContactMetrics:
        return self._contacts

    def advance(self) -> tuple[ControllerTelemetry, ContactMetrics]:
        if self.sample_index < len(self.samples):
            z_position, valid = self.samples[self.sample_index]
        else:
            z_position, valid = self.samples[-1]
        self.sample_index += 1
        self.data.time += self.model.opt.timestep
        self._bottle = _Bottle(
            position=np.asarray([0.0, 0.0, z_position], dtype=np.float64),
            quaternion=np.asarray([1.0, 0.0, 0.0, 0.0]),
            linear_velocity=np.zeros(3),
            angular_velocity=np.zeros(3),
        )
        self._contacts = _contacts(valid=valid)
        telemetry = ControllerTelemetry(
            target=np.zeros(20),
            position=np.zeros(20),
            velocity=np.zeros(20),
            torque=np.zeros(20),
            error=np.zeros(20),
            saturated_count=0,
            limit_hit_count=0,
        )
        return telemetry, self._contacts


def _thresholds() -> SuccessThresholds:
    return SuccessThresholds(
        min_contacts=2,
        min_fingers=2,
        require_thumb=True,
        min_normal_force=0.1,
        max_linear_speed=0.05,
        max_angular_speed=1.0,
        max_hand_distance=0.25,
        max_bottle_drift=0.03,
        max_orientation_drift=np.deg2rad(30.0),
        max_penetration=0.008,
        max_tracking_error=0.2,
        max_retarget_loss=0.003,
    )


def _frame() -> RetargetedFrame:
    return RetargetedFrame(
        source_index=0,
        q_ref=np.zeros(16, dtype=np.float32),
        loss=0.001,
        target_fingertips={
            finger: np.zeros(3, dtype=np.float32)
            for finger in ("thumb", "index", "middle", "ring", "little")
        },
        robot_fingertips={},
    )


def _evaluate(scene: _FakeScene, *, lift_timeout: float, hold_timeout: float):
    def step_target(fake_scene, q_ref, *, kp, kd, **kwargs):
        del q_ref, kp, kd
        fake_scene._base_lift_position = float(kwargs.get("base_lift_target", 0.0))
        return fake_scene.advance()

    with patch(
        "simulation.oakink_dex5_grasp_eval._step_target",
        side_effect=step_target,
    ):
        return evaluate_grasp(
            scene,
            [_frame()],
            thresholds=_thresholds(),
            kp=8.0,
            kd=0.3,
            replay_fps=1.0,
            single_pose_close_duration=1.0,
            settle_duration=1.0,
            minimum_lift_height=0.10,
            lift_timeout=lift_timeout,
            base_lift_height=0.10,
            base_lift_speed=0.10,
            base_lift_completion_tolerance=0.005,
            hold_duration=5.0,
            hold_timeout=hold_timeout,
            log_hz=1.0,
            report_hz=1.0,
            target_limit_margin=0.01,
        )


class GraspLiftStateMachineTests(unittest.TestCase):
    def test_holding_never_starts_below_ten_centimeters(self) -> None:
        scene = _FakeScene(
            [
                (0.0, True),
                (0.0, True),
                (0.04, True),
                (0.09, True),
                (0.099, True),
            ]
        )
        result = _evaluate(scene, lift_timeout=3.0, hold_timeout=6.0)
        self.assertFalse(result.success)
        self.assertEqual(result.phase_reached, PHASE_LIFTING)
        self.assertEqual(result.reason, "LIFT_THRESHOLD_NOT_REACHED")
        self.assertFalse(result.lift_threshold_reached)
        self.assertAlmostEqual(result.maximum_lift_height, 0.099)
        self.assertIsNone(result.lift_time)
        self.assertEqual(result.stable_hold_time, 0.0)
        self.assertEqual(result.minimum_contact_points, 2)
        self.assertEqual(result.minimum_distinct_fingers, 2)
        self.assertAlmostEqual(result.minimum_normal_force, 1.0)
        self.assertFalse(result.floor_contact_detected)
        self.assertFalse(result.support_contact_detected)

    def test_ten_centimeter_lift_then_five_valid_seconds_succeeds(self) -> None:
        scene = _FakeScene(
            [
                (0.0, True),
                (0.0, True),
                (0.10, True),
                (0.10, True),
                (0.10, True),
                (0.10, True),
                (0.10, True),
                (0.10, True),
            ]
        )
        result = _evaluate(scene, lift_timeout=2.0, hold_timeout=5.0)
        self.assertTrue(result.success)
        self.assertEqual(result.status, PHASE_SUCCESS)
        self.assertEqual(result.phase_reached, PHASE_SUCCESS)
        self.assertTrue(result.lift_threshold_reached)
        self.assertAlmostEqual(result.maximum_lift_height, 0.10)
        self.assertAlmostEqual(result.lift_time or 0.0, 1.0)
        self.assertAlmostEqual(result.stable_hold_time, 5.0)
        self.assertTrue(result.grasp_completed)
        self.assertTrue(result.lift_started)
        self.assertTrue(result.base_lift_completed)
        self.assertAlmostEqual(result.base_lift_completed_time or 0.0, 1.0)

    def test_invalid_hold_step_resets_five_second_timer(self) -> None:
        scene = _FakeScene(
            [
                (0.0, True),
                (0.0, True),
                (0.10, True),
                (0.10, True),
                (0.10, True),
                (0.10, False),
                (0.10, True),
                (0.10, True),
                (0.10, True),
                (0.10, True),
                (0.10, True),
            ]
        )
        result = _evaluate(scene, lift_timeout=2.0, hold_timeout=8.0)
        self.assertTrue(result.success)
        self.assertEqual(result.phase_reached, PHASE_SUCCESS)
        self.assertAlmostEqual(result.stable_hold_time, 5.0)
        self.assertLess(result.maximum_stable_hold_time, 6.0)

    def test_lifted_but_no_fresh_five_second_streak_fails(self) -> None:
        scene = _FakeScene(
            [
                (0.0, True),
                (0.0, True),
                (0.10, True),
                (0.10, True),
                (0.10, True),
                (0.10, False),
                (0.10, True),
                (0.10, True),
                (0.10, True),
            ]
        )
        result = _evaluate(scene, lift_timeout=2.0, hold_timeout=6.0)
        self.assertFalse(result.success)
        self.assertEqual(result.phase_reached, PHASE_HOLDING)
        self.assertEqual(result.reason, "FIVE_SECOND_HOLD_NOT_ACHIEVED")
        self.assertTrue(result.lift_threshold_reached)
        self.assertAlmostEqual(result.maximum_stable_hold_time, 3.0)
        self.assertAlmostEqual(result.stable_hold_time, 3.0)


if __name__ == "__main__":
    unittest.main()