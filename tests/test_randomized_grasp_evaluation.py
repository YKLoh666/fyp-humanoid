from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from simulation.dex5_physics_scene import Dex5PhysicsScene, SceneConfig
from simulation.oakink_dex5_grasp_eval import (
    EvaluationResult,
    RandomizedTrialResult,
    RetargetedFrame,
    SuccessThresholds,
    _write_randomized_outputs,
    run_randomized_evaluation,
    sample_randomized_trial_specs,
)
from simulation.dex5_grasp_environment import TactileEpisodeConfig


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


def _frames() -> list[RetargetedFrame]:
    return [
        RetargetedFrame(
            source_index=0,
            q_ref=np.zeros(16, dtype=np.float32),
            loss=0.001,
            target_fingertips={
                finger: np.zeros(3, dtype=np.float32)
                for finger in ("thumb", "index", "middle", "ring", "little")
            },
            robot_fingertips={},
        )
    ]


def _result(success: bool, reason: str) -> EvaluationResult:
    return EvaluationResult(
        success=success,
        status="SUCCESS" if success else "FAILED",
        reason="LIFT_AND_STABLE_HOLD_COMPLETED" if success else reason,
        simulation_time=1.0,
        stable_hold_time=5.0 if success else 0.0,
        maximum_stable_hold_time=5.0 if success else 1.0,
        phase_reached="SUCCESS" if success else "LIFTING",
        maximum_lift_height=0.12,
        final_bottle_height=0.12,
        grasp_completed=True,
        grasp_completed_time=0.1,
        lift_started=True,
        lift_started_time=0.1,
        base_lift_completed=True,
        base_lift_completed_time=0.5,
        lift_threshold_reached=True,
        lift_time=0.5,
        minimum_contact_points=2,
        minimum_distinct_fingers=2,
        minimum_normal_force=0.2,
        maximum_linear_speed=0.04,
        maximum_angular_speed=0.5,
        maximum_hold_position_drift=0.01,
        maximum_orientation_drift=0.1,
        maximum_penetration=0.001,
        minimum_retargeting_loss=0.001,
        floor_contact_detected=False,
        support_contact_detected=False,
        warnings=(),
        metrics_rows=[{"total_normal_force": 0.5, "maximum_tracking_error": 0.1}],
        final_metrics={"maximum_tracking_error": 0.1},
    )


class RandomizedGraspEvaluationTests(unittest.TestCase):
    def test_sampling_is_reproducible_and_selective(self) -> None:
        first = sample_randomized_trial_specs(
            trials=5,
            seed=42,
            randomization=("friction", "mass"),
            baseline_friction=1.2,
            baseline_mass=0.06,
            friction_range=(0.5, 1.2),
            mass_range=(0.05, 0.10),
        )
        second = sample_randomized_trial_specs(
            trials=5,
            seed=42,
            randomization=("friction", "mass"),
            baseline_friction=1.2,
            baseline_mass=0.06,
            friction_range=(0.5, 1.2),
            mass_range=(0.05, 0.10),
        )
        self.assertEqual(first, second)
        friction_only = sample_randomized_trial_specs(
            trials=3,
            seed=7,
            randomization=("friction",),
            baseline_friction=1.2,
            baseline_mass=0.06,
            friction_range=(0.5, 1.2),
            mass_range=(0.05, 0.10),
        )
        self.assertTrue(all(spec.bottle_mass == 0.06 for spec in friction_only))

    def test_friction_and_mass_are_compiled_per_scene(self) -> None:
        with Dex5PhysicsScene.create(
            SceneConfig(
                simplified=True,
                bottle_mass=0.09,
                sliding_friction=0.55,
            )
        ) as scene:
            scene.reset(np.zeros(16, dtype=np.float32))
            bottle_body_ids = {
                int(scene.model.geom_bodyid[geom_id])
                for geom_id in scene.object_geom_ids
            }
            masses = [float(scene.model.body_mass[body_id]) for body_id in bottle_body_ids]
            self.assertAlmostEqual(sum(masses), 0.09, places=6)
            # 21 Dex5 collision geoms (palm + 20 finger links) x 4 bottle geoms.
            self.assertEqual(scene.model.npair, 84)
            # Pair friction is [sliding, sliding, torsional, rolling, rolling]:
            # both sliding directions take the override, the rest stay at the
            # scene values.
            np.testing.assert_allclose(
                scene.model.pair_friction,
                np.tile([0.55, 0.55, 0.02, 0.001, 0.001], (scene.model.npair, 1)),
            )
            # Everything else matches what MuJoCo mixes for these geoms.
            self.assertTrue(np.all(scene.model.pair_dim == 4))
            np.testing.assert_allclose(scene.model.pair_solref, np.tile([0.012, 1.0], (scene.model.npair, 1)))
            np.testing.assert_allclose(
                scene.model.pair_solimp,
                np.tile([0.925, 0.97, 0.001, 0.5, 2.0], (scene.model.npair, 1)),
            )
            self.assertEqual(scene.config.bottle_position, (0.01, 0.035, 0.01))
            self.assertEqual(scene.config.hand_position, (-0.080, 0.005, 0.018))

    def test_friction_override_at_scene_value_reproduces_fixed_physics(self) -> None:
        """Randomization must change friction only: pinned to nominal it is the fixed scene."""
        grasp = np.array(
            [0.17, 1.41, 0.83, 1.37, 0.04, 0.51, 0.66, -0.10, 0.42, 0.80, 0.16, 0.29, 0.93, 0.38, 0.0, 1.13],
            dtype=np.float32,
        )

        def rollout(sliding_friction: float | None) -> tuple[np.ndarray, int]:
            config = SceneConfig(sliding_friction=sliding_friction)
            with Dex5PhysicsScene.create(config) as scene:
                scene.reset(np.zeros(16, dtype=np.float32))
                contact_steps = 0
                for step in range(700):
                    scene.apply_pd_control(grasp * min(1.0, step / 500.0), kp=8.0, kd=0.3)
                    scene.step()
                    contact_steps += scene.contact_metrics().contact_count > 0
                return scene.data.qpos.copy(), contact_steps

        nominal = SceneConfig().friction[0]
        fixed_qpos, fixed_contacts = rollout(None)
        pinned_qpos, pinned_contacts = rollout(nominal)
        self.assertGreater(fixed_contacts, 50, "the rollout must actually touch the bottle")
        self.assertEqual(fixed_contacts, pinned_contacts)
        np.testing.assert_array_equal(pinned_qpos, fixed_qpos)
        # A different friction value must change the outcome.
        slippery_qpos, _ = rollout(0.2)
        self.assertGreater(float(np.max(np.abs(slippery_qpos - fixed_qpos))), 1e-6)

    def test_batch_uses_fresh_configs_and_writes_aggregate_outputs(self) -> None:
        specs = sample_randomized_trial_specs(
            trials=3,
            seed=3,
            randomization=("friction", "mass"),
            baseline_friction=1.2,
            baseline_mass=0.06,
            friction_range=(0.5, 1.2),
            mass_range=(0.05, 0.10),
        )
        captured_configs: list[SceneConfig] = []
        captured_frame_ids: list[int] = []
        frames = _frames()

        def fake_evaluate(scene, frames, **kwargs):
            sensor = kwargs["tactile_sensor"]
            logger = kwargs["tactile_logger"]
            sensor.reset(scene.data)
            observation = sensor.observe(scene.data, q_ref=frames[0].q_ref)
            logger.record(observation, frame=0, phase="GRASPING")
            captured_configs.append(scene.config)
            captured_frame_ids.append(id(frames))
            return _result(success=scene.config.bottle_mass < 0.075, reason="BOTTLE_SLIPPING")

        with tempfile.TemporaryDirectory() as directory:
            with patch("simulation.oakink_dex5_grasp_eval.evaluate_grasp", side_effect=fake_evaluate):
                batch = run_randomized_evaluation(
                    trial_specs=specs,
                    retargeted_frames=frames,
                    base_scene_config=SceneConfig(simplified=True),
                    evaluation_kwargs={},
                    output_directory=Path(directory),
                    write_trial_outputs=False,
                    source_path=Path("D:/OakInk/hand_param.pkl"),
                    retarget_metadata={"frame_count": 1},
                    thresholds=_thresholds(),
                    command_joint_names=[],
                    friction_edges=(0.5, 0.8, 1.2),
                    mass_edges=(0.05, 0.075, 0.10),
                )
            self.assertEqual(len(captured_configs), 3)
            self.assertEqual(
                [config.bottle_mass for config in captured_configs],
                [spec.bottle_mass for spec in specs],
            )
            self.assertEqual(
                [config.sliding_friction for config in captured_configs],
                [spec.sliding_friction for spec in specs],
            )
            self.assertTrue(
                all(config.bottle_position == SceneConfig().bottle_position for config in captured_configs)
            )
            self.assertTrue(
                all(
                    config.bottle_quaternion == SceneConfig().bottle_quaternion
                    for config in captured_configs
                )
            )
            self.assertTrue(
                all(config.hand_position == SceneConfig().hand_position for config in captured_configs)
            )
            self.assertTrue(
                all(
                    config.hand_quaternion == SceneConfig().hand_quaternion
                    for config in captured_configs
                )
            )
            self.assertEqual(captured_frame_ids, [id(frames)] * 3)
            q_ref_path = Path(directory) / "q_ref_sequence.npy"
            np.save(q_ref_path, np.stack([frame.q_ref for frame in _frames()]))
            trials_path, summary_path, bins_path = _write_randomized_outputs(
                Path(directory),
                batch,
                trial_specs=specs,
                base_scene_config=SceneConfig(simplified=True),
                thresholds=_thresholds(),
                retarget_metadata={"frame_count": 1},
                q_ref_path=q_ref_path,
                friction_range=(0.5, 1.2),
                mass_range=(0.05, 0.10),
            )
            self.assertTrue(trials_path.is_file())
            self.assertTrue(summary_path.is_file())
            self.assertTrue(bins_path.is_file())
            header = trials_path.read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("friction", header)
            self.assertIn("mass", header)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["trials"], 3)
            self.assertEqual(len(summary["sampled_trials"]), 3)
            self.assertEqual(summary["initial_bottle_position"], [0.01, 0.035, 0.01])
            self.assertEqual(summary["initial_hand_position"], [-0.08, 0.005, 0.018])
            self.assertIn("sampled_statistics", summary)
            self.assertIn("friction", summary["sampled_statistics"])
            self.assertIn("mass", summary["sampled_statistics"])

    def test_tactile_batch_creates_isolated_trial_trajectories(self) -> None:
        specs = sample_randomized_trial_specs(
            trials=3,
            seed=11,
            randomization=("friction", "mass"),
            baseline_friction=1.2,
            baseline_mass=0.06,
            friction_range=(0.5, 1.2),
            mass_range=(0.05, 0.10),
        )

        def fake_evaluate(scene, frames, **kwargs):
            sensor = kwargs["tactile_sensor"]
            logger = kwargs["tactile_logger"]
            sensor.reset(scene.data)
            q_ref = frames[0].q_ref
            observation = sensor.observe(scene.data, q_ref=q_ref)
            logger.record(observation, frame=0, phase="GRASPING")
            return _result(success=False, reason="BOTTLE_SLIPPING")

        with tempfile.TemporaryDirectory() as directory:
            with patch(
                "simulation.oakink_dex5_grasp_eval.evaluate_grasp",
                side_effect=fake_evaluate,
            ):
                batch = run_randomized_evaluation(
                    trial_specs=specs,
                    retargeted_frames=_frames(),
                    base_scene_config=SceneConfig(simplified=True),
                    evaluation_kwargs={},
                    output_directory=Path(directory),
                    write_trial_outputs=False,
                    source_path=Path("D:/OakInk/hand_param.pkl"),
                    retarget_metadata={"frame_count": 1},
                    thresholds=_thresholds(),
                    command_joint_names=[],
                    friction_edges=(0.5, 0.8, 1.2),
                    mass_edges=(0.05, 0.075, 0.10),
                    tactile_episode_config=TactileEpisodeConfig(
                        observation_interval=5,
                    ),
                )

            self.assertEqual(len(batch.trials), 3)
            self.assertEqual({trial.q_ref_sha256 for trial in batch.trials}.__len__(), 1)
            self.assertTrue(all(trial.tactile_sample_count == 1 for trial in batch.trials))
            self.assertTrue(all(trial.tactile_dim == 54 for trial in batch.trials))
            self.assertTrue(all(trial.proprioception_dim == 80 for trial in batch.trials))
            self.assertTrue(all(trial.object_dim == 14 for trial in batch.trials))
            self.assertTrue(
                all(trial.combined_observation_dim == 148 for trial in batch.trials)
            )
            self.assertTrue(all(trial.observations_finite for trial in batch.trials))
            self.assertEqual(
                {trial.initial_hand_position for trial in batch.trials},
                {SceneConfig().hand_position},
            )
            self.assertEqual(
                {trial.initial_bottle_position for trial in batch.trials},
                {SceneConfig().bottle_position},
            )
            for trial in batch.trials:
                self.assertIsNotNone(trial.tactile_csv_path)
                self.assertIsNotNone(trial.tactile_npz_path)
                self.assertIsNotNone(trial.tactile_summary_path)
                assert trial.tactile_csv_path is not None
                assert trial.tactile_npz_path is not None
                assert trial.tactile_summary_path is not None
                self.assertTrue(trial.tactile_csv_path.is_file())
                self.assertTrue(trial.tactile_npz_path.is_file())
                self.assertTrue(trial.tactile_summary_path.is_file())
                self.assertEqual(trial.tactile_csv_path.parent.name, f"trial_{trial.trial_index + 1:04d}")


if __name__ == "__main__":
    unittest.main()