from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from environment.dex5_residual_grasp_env import Dex5ResidualGraspConfig, Dex5ResidualGraspEnv
from simulation.dex5_grasp_environment import TactileEpisodeConfig
from simulation.dex5_physics_scene import SceneConfig
from simulation.oakink_dex5_grasp_eval import (
    RetargetedFrame,
    SuccessThresholds,
    evaluate_grasp,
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
        max_tracking_error=0.20,
        max_retarget_loss=0.003,
    )


def _scene_config() -> SceneConfig:
    return SceneConfig(
        simplified=True,
        movable_base=True,
        floor_z=-0.180,
        timestep=0.001,
        bottle_mass=0.060,
        friction=(1.2, 0.02, 0.001),
    )


class ResidualBaselineParityTests(unittest.TestCase):
    def test_zero_residual_uses_same_initial_scene_and_reports_comparable_outcome(self) -> None:
        frame = _frame()
        scene_config = _scene_config()
        thresholds = _thresholds()
        evaluator_kwargs = {
            "thresholds": thresholds,
            "kp": 8.0,
            "kd": 0.3,
            "replay_fps": 20.0,
            "single_pose_close_duration": 0.02,
            "settle_duration": 0.01,
            "minimum_lift_height": 0.10,
            "lift_timeout": 0.05,
            "base_lift_height": 0.12,
            "base_lift_speed": 0.02,
            "base_lift_completion_tolerance": 0.005,
            "hold_duration": 0.02,
            "hold_timeout": 0.05,
            "log_hz": 100.0,
            "report_hz": 1.0,
            "target_limit_margin": 0.01,
            "verbose": False,
        }

        with __import__("simulation.dex5_physics_scene", fromlist=["Dex5PhysicsScene"]).Dex5PhysicsScene.create(scene_config) as scene:
            baseline = evaluate_grasp(scene, [frame], **evaluator_kwargs)

        environment = Dex5ResidualGraspEnv(
            [frame],
            config=Dex5ResidualGraspConfig(
                scene_config=scene_config,
                thresholds=thresholds,
                tactile_config=TactileEpisodeConfig(observation_interval=20),
                control_decimation=20,
                single_pose_close_duration=0.02,
                settle_duration=0.01,
                minimum_lift_height=0.10,
                lift_timeout=0.05,
                base_lift_height=0.12,
                base_lift_speed=0.02,
                base_lift_completion_tolerance=0.005,
                hold_duration=0.02,
                hold_timeout=0.05,
                max_episode_steps=20,
            ),
        )
        try:
            environment.reset(seed=0)
            terminated = False
            truncated = False
            info = {}
            while not terminated and not truncated:
                _, _, terminated, truncated, info = environment.step(
                    np.zeros(16, dtype=np.float32)
                )
            rl_metrics = info["episode_metrics"]
            self.assertEqual(rl_metrics["initial_hand_position"], scene_config.hand_position)
            self.assertEqual(rl_metrics["initial_bottle_position"], scene_config.bottle_position)
            self.assertEqual(rl_metrics["q_ref_sha256"], environment.q_ref_sha256)
            self.assertEqual(bool(rl_metrics["success"]), baseline.success)
            self.assertLessEqual(
                abs(float(rl_metrics["maximum_penetration"]) - baseline.maximum_penetration),
                0.01,
            )
        finally:
            environment.close()


if __name__ == "__main__":
    unittest.main()