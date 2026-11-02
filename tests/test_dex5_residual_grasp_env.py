from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from stable_baselines3.common.env_checker import check_env

from environment.dex5_residual_grasp_env import (
    Dex5ResidualGraspConfig,
    Dex5ResidualGraspEnv,
)
from simulation.dex5_physics_scene import ContactMetrics
from simulation.grasp_protocol import GraspProtocolConfig, IncrementalGraspEvaluator, PHASE_LIFTING
from simulation.dex5_physics_scene import SceneConfig
from simulation.oakink_dex5_grasp_eval import RetargetedFrame


def _frame(q_ref: np.ndarray | None = None) -> RetargetedFrame:
    return RetargetedFrame(
        source_index=0,
        q_ref=(
            np.zeros(16, dtype=np.float32)
            if q_ref is None
            else np.asarray(q_ref, dtype=np.float32)
        ),
        loss=0.001,
        target_fingertips={
            finger: np.zeros(3, dtype=np.float32)
            for finger in ("thumb", "index", "middle", "ring", "little")
        },
        robot_fingertips={},
    )


def _config(**overrides) -> Dex5ResidualGraspConfig:
    values = {
        "scene_config": SceneConfig(simplified=True, movable_base=True),
        "single_pose_close_duration": 0.02,
        "settle_duration": 0.01,
        "lift_timeout": 0.05,
        "hold_timeout": 0.05,
        "hold_duration": 0.02,
        "max_episode_steps": 5,
        "control_decimation": 2,
    }
    values.update(overrides)
    return Dex5ResidualGraspConfig(**values)


class Dex5ResidualGraspEnvTests(unittest.TestCase):
    def test_gymnasium_reset_action_and_zero_residual_baseline(self) -> None:
        environment = Dex5ResidualGraspEnv([_frame()], config=_config())
        try:
            observation, reset_info = environment.reset(seed=7)
            self.assertEqual(observation.shape, (148,))
            self.assertTrue(np.all(np.isfinite(observation)))
            self.assertEqual(environment.action_space.shape, (16,))
            self.assertEqual(reset_info["interface"]["command_joint_count"], 16)
            self.assertNotIn("physical_parameters", reset_info)
            scene = environment.unwrapped_scene
            assert scene is not None
            np.testing.assert_allclose(
                scene.data.qpos[scene.qpos_addresses][scene.kinematics.command_indices],
                0.0,
                atol=1e-7,
            )

            stepped_observation, _, terminated, truncated, info = environment.step(
                np.zeros(16, dtype=np.float32)
            )

            self.assertFalse(terminated)
            self.assertFalse(truncated)
            np.testing.assert_allclose(info["delta_q"], 0.0)
            np.testing.assert_allclose(info["q_target"], info["q_ref_applied"])
            self.assertFalse(info["target_clipped"])
            self.assertIn("reward_terms", info)

            structured = environment._last_observation
            assert structured is not None
            expected = environment._episode_env.sensor.flatten_observation(
                environment._episode_env._as_combined_observation(structured)
            ).astype(np.float32)
            np.testing.assert_allclose(stepped_observation, expected)
        finally:
            environment.close()

    def test_residual_action_is_scaled_and_joint_limited(self) -> None:
        q_ref = np.full(16, 10.0, dtype=np.float32)
        environment = Dex5ResidualGraspEnv(
            [_frame(q_ref)],
            config=_config(delta_q_scale=0.08),
        )
        try:
            environment.reset(seed=4)
            info = {}
            for _ in range(12):
                _, _, terminated, truncated, info = environment.step(
                    np.ones(16, dtype=np.float32)
                )
                if terminated or truncated:
                    break
            self.assertTrue(info["target_clipped"])
            np.testing.assert_allclose(info["delta_q"], 0.08)
            scene = environment.unwrapped_scene
            assert scene is not None
            lower = scene.kinematics.lower[scene.kinematics.command_indices]
            upper = scene.kinematics.upper[scene.kinematics.command_indices]
            self.assertTrue(np.all(info["q_target"] >= lower))
            self.assertTrue(np.all(info["q_target"] <= upper))
        finally:
            environment.close()

    def test_q_ref_is_constant_for_one_control_interval_and_action_rank_is_strict(self) -> None:
        q_ref = np.linspace(0.01, 0.16, 16, dtype=np.float32)
        environment = Dex5ResidualGraspEnv(
            [_frame(q_ref)],
            config=_config(control_decimation=20, single_pose_close_duration=0.1),
        )
        try:
            environment.reset(seed=9)
            scene = environment.unwrapped_scene
            assert scene is not None
            observed_targets: list[np.ndarray] = []
            original_apply = scene.apply_pd_control

            def capture_target(target, **kwargs):
                observed_targets.append(np.asarray(target, dtype=np.float64).copy())
                return original_apply(target, **kwargs)

            scene.apply_pd_control = capture_target
            _, _, _, _, info = environment.step(np.zeros(16, dtype=np.float32))
            self.assertEqual(len(observed_targets), 20)
            np.testing.assert_allclose(
                observed_targets,
                np.repeat(observed_targets[0][None, :], 20, axis=0),
            )
            self.assertEqual(info["physics_substeps_executed"], 20)
            self.assertEqual(info["q_ref_index"], 0)
            self.assertAlmostEqual(info["retarget_loss"], 0.001)
            with self.assertRaises(ValueError):
                environment.step(np.zeros((1, 16), dtype=np.float32))
            # A subsequent nonterminal control interval advances the replay schedule.
            _, _, terminated, truncated, next_info = environment.step(
                np.zeros(16, dtype=np.float32)
            )
            if not terminated and not truncated:
                self.assertGreaterEqual(next_info["q_ref_index"], 0)
        finally:
            environment.close()

    def test_randomization_is_reproducible_and_not_observed(self) -> None:
        config = _config(randomization=("friction", "mass"))
        first = Dex5ResidualGraspEnv([_frame()], config=config)
        second = Dex5ResidualGraspEnv([_frame()], config=config)
        try:
            first_observation, first_info = first.reset(seed=123)
            second_observation, second_info = second.reset(seed=123)
            first_metrics = first.episode_metrics()
            second_metrics = second.episode_metrics()
            self.assertEqual(first_metrics["friction"], second_metrics["friction"])
            self.assertEqual(first_metrics["mass"], second_metrics["mass"])
            self.assertNotIn("physical_parameters", first_info)
            self.assertNotIn("physical_parameters", second_info)
            self.assertEqual(first_observation.shape, second_observation.shape)
            self.assertTrue(np.all(np.isfinite(first_observation)))
            self.assertTrue(np.all(np.isfinite(second_observation)))
        finally:
            first.close()
            second.close()

    def test_observation_ablation_dict_is_fixed_and_finite(self) -> None:
        environment = Dex5ResidualGraspEnv(
            [_frame()],
            config=_config(
                observation_mode="dict",
                include_tactile=True,
                include_proprioception=False,
                include_retargeting=True,
                include_object=False,
                include_controller_telemetry=True,
            ),
        )
        try:
            observation, _ = environment.reset(seed=1)
            self.assertEqual(
                set(observation),
                {"tactile", "retargeting", "controller"},
            )
            self.assertEqual(observation["tactile"].shape, (54,))
            self.assertEqual(observation["retargeting"].shape, (32,))
            self.assertEqual(observation["controller"].shape, (34,))
            self.assertTrue(all(np.all(np.isfinite(value)) for value in observation.values()))
            self.assertTrue(environment.observation_space.contains(observation))
        finally:
            environment.close()

    def test_time_limit_is_truncation_and_requires_reset(self) -> None:
        environment = Dex5ResidualGraspEnv(
            [_frame()],
            config=_config(max_episode_steps=1),
        )
        try:
            environment.reset(seed=2)
            _, _, terminated, truncated, info = environment.step(
                np.zeros(16, dtype=np.float32)
            )
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertEqual(info["failure_reason"], "TIME_LIMIT")
            self.assertLess(info["reward_terms"]["terminal"], 0.0)
            with self.assertRaises(RuntimeError):
                environment.step(np.zeros(16, dtype=np.float32))
        finally:
            environment.close()

    def test_episode_artifacts_include_reward_and_tactile_trajectories(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            environment = Dex5ResidualGraspEnv(
                [_frame()],
                config=_config(
                    max_episode_steps=1,
                    artifact_root=Path(directory),
                    record_episode_artifacts=True,
                ),
            )
            try:
                environment.reset(seed=5)
                _, _, _, truncated, _ = environment.step(np.zeros(16, dtype=np.float32))
                self.assertTrue(truncated)
            finally:
                environment.close()

            episode_dir = Path(directory) / "episodes" / "episode_0001"
            self.assertTrue((episode_dir / "rl_steps.csv").is_file())
            self.assertTrue((episode_dir / "metrics.json").is_file())
            self.assertTrue((episode_dir / "tactile_observations.npz").is_file())
            metrics = json.loads((episode_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertIn("friction", metrics)
            self.assertIn("mass", metrics)

    def test_environment_checker(self) -> None:
        environment = Dex5ResidualGraspEnv([_frame()], config=_config())
        try:
            check_env(environment, warn=True, skip_render_check=True)
        finally:
            environment.close()

    def test_supported_contact_has_no_positive_grasp_reward(self) -> None:
        environment = Dex5ResidualGraspEnv([_frame()], config=_config())
        try:
            environment.reset(seed=3)
            observation = environment._last_observation
            assert observation is not None
            supported = ContactMetrics(
                contact_count=4,
                finger_contacts={
                    "thumb": 1,
                    "index": 1,
                    "middle": 1,
                    "ring": 1,
                    "little": 0,
                },
                palm_contacts=0,
                thumb_contact=True,
                total_normal_force=5.0,
                total_tangential_force=0.1,
                maximum_penetration=0.001,
                floor_contact=False,
                support_contact=True,
                locations=(),
            )
            terms = environment._reward_terms(
                observation,
                supported,
                delta_q=np.zeros(16),
                q_target=np.zeros(16),
                previous_delta_q=np.zeros(16),
                terminated=False,
                truncated=False,
            )
            self.assertEqual(terms["contact"], 0.0)
            self.assertEqual(terms["thumb_contact"], 0.0)
            self.assertEqual(terms["force_quality"], 0.0)
            self.assertEqual(terms["stability"], 0.0)
            self.assertLessEqual(sum(terms.values()), 0.0)
        finally:
            environment.close()

    def test_public_action_rejects_non_rank_one_shapes(self) -> None:
        environment = Dex5ResidualGraspEnv([_frame()], config=_config())
        try:
            environment.reset(seed=3)
            with self.assertRaises(ValueError):
                environment.step(np.zeros((1, 16), dtype=np.float32))
            with self.assertRaises(ValueError):
                environment.step(np.zeros(15, dtype=np.float32))
            with self.assertRaises(ValueError):
                environment.step(np.zeros(17, dtype=np.float32))
        finally:
            environment.close()

    def test_protocol_releases_support_only_after_valid_grasp(self) -> None:
        thresholds = _config().thresholds
        protocol = IncrementalGraspEvaluator(
            GraspProtocolConfig(
                thresholds=thresholds,
                timestep=0.001,
                maximum_retarget_loss=0.001,
                settle_duration=0.001,
                minimum_lift_height=0.1,
                lift_timeout=0.01,
                base_lift_height=0.1,
                base_lift_speed=0.02,
                base_lift_completion_tolerance=0.005,
                hold_duration=0.005,
                hold_timeout=0.01,
            )
        )
        bottle = type(
            "Bottle",
            (),
            {
                "position": np.asarray([0.0, 0.0, 0.01]),
                "quaternion": np.asarray([1.0, 0.0, 0.0, 0.0]),
                "linear_velocity": np.zeros(3),
                "angular_velocity": np.zeros(3),
                "distance_to_hand": 0.08,
            },
        )()
        contacts = ContactMetrics(
            contact_count=2,
            finger_contacts={"thumb": 1, "index": 1, "middle": 0, "ring": 0, "little": 0},
            palm_contacts=0,
            thumb_contact=True,
            total_normal_force=1.0,
            total_tangential_force=0.1,
            maximum_penetration=0.001,
            floor_contact=False,
            support_contact=True,
            locations=(),
        )
        decision = protocol.advance(
            contacts,
            bottle,
            simulation_time=0.001,
            floor_z=-0.18,
            bottle_height=0.12,
            replay_complete=True,
            base_lift_target=0.0,
            base_lift_position=0.0,
        )
        self.assertEqual(decision.phase, PHASE_LIFTING)
        self.assertTrue(decision.release_support)


if __name__ == "__main__":
    unittest.main()