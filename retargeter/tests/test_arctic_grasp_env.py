from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from simulation import arctic_ketchup


def _has_inputs() -> bool:
    folder = arctic_ketchup.RETARGET_DIR / "right"
    return (
        arctic_ketchup.SEQUENCE_PATH.is_file()
        and (arctic_ketchup.KETCHUP_DIR / "bottom.obj").is_file()
        and (folder / "q_ref_sequence.npy").is_file()
        and (folder / "robot_base_pose.npy").is_file()
    )


FLEXION = [2, 3, 5, 6, 8, 9, 11, 12, 14, 15]


@unittest.skipUnless(_has_inputs(), "ketchup_grab_01 data or its power-profile retargeting is missing")
class ArcticGraspEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from environment.arctic_grasp_env import ArcticGraspConfig, ArcticGraspEnv

        cls.Config = ArcticGraspConfig
        cls.Env = ArcticGraspEnv
        cls.env = ArcticGraspEnv(ArcticGraspConfig())

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def _rollout(self, env, seed: int, policy=None, infos=None):
        observation, info = env.reset(seed=seed)
        observations = [observation]
        while True:
            action = np.zeros(env.action_size) if policy is None else policy(env)
            observation, reward, terminated, truncated, info = env.step(action)
            observations.append(observation)
            self.assertTrue(np.all(np.isfinite(observation)))
            self.assertTrue(np.isfinite(reward))
            self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))
            if infos is not None:
                infos.append(info)
            if terminated or truncated:
                return info["episode_metrics"], np.asarray(observations)

    def test_slip_input_is_the_objects_velocity_in_the_hand(self) -> None:
        env = self.env
        slip = slice(82, 85)  # after q, q_dot, q_ref, residual (16 each), shift (3), forces (6), pose (9)
        moving = 0
        for observe_slip in (True, False):
            env.config = replace(env.config, observe_slip=observe_slip)
            try:
                observation, _ = env.reset(seed=0)
                np.testing.assert_array_equal(observation[slip], 0.0)
                for _ in range(15):
                    before = env._relative_pose()[:3, 3]
                    observation, *_ = env.step(np.zeros(env.action_size))
                    velocity = (env._relative_pose()[:3, 3] - before) * env.scene.config.fps * 100.0
                    expected = velocity if observe_slip else np.zeros(3)
                    np.testing.assert_allclose(observation[slip], expected, rtol=1e-5, atol=1e-4)
                    moving += int(observe_slip and np.linalg.norm(velocity) > 0.5)
            finally:
                env.config = replace(env.config, observe_slip=True)
        self.assertGreater(moving, 0)  # the replayed hand moves past the bottle

    def test_spaces_and_environment_checker(self) -> None:
        from stable_baselines3.common.env_checker import check_env

        env = self.env
        self.assertEqual(env.action_space.shape, (19,))
        observation, _ = env.reset(seed=0)
        self.assertEqual(observation.shape, env.observation_space.shape)
        check_env(env, warn=True, skip_render_check=True)
        spec = env.interface_spec()
        self.assertEqual(spec["carrying_frames"][0], 49)

    def test_zero_action_is_the_deterministic_replay_that_fails(self) -> None:
        first, observations_first = self._rollout(self.env, 80)
        second, observations_second = self._rollout(self.env, 80)
        np.testing.assert_allclose(observations_first, observations_second)
        # The retargeted replay touches the bottle but does not carry it.
        self.assertFalse(first["success"])
        self.assertLess(first["lift_ratio"], 0.2)
        self.assertEqual(first["mean_abs_finger_residual_rad"], 0.0)
        self.assertEqual(first["mean_hand_offset_cm"], 0.0)

    def test_randomisation_is_reproducible_and_in_range(self) -> None:
        env = self.env
        _, info_a = env.reset(seed=3)
        _, info_b = env.reset(seed=3)
        _, info_c = env.reset(seed=4)
        self.assertEqual(info_a["conditions"], info_b["conditions"])
        self.assertNotEqual(info_a["conditions"], info_c["conditions"])
        conditions = info_a["conditions"]
        self.assertTrue(0.15 <= conditions["mass"] <= 0.35)
        self.assertTrue(0.8 <= conditions["friction"] <= 1.4)
        self.assertLessEqual(max(abs(conditions["dx"]), abs(conditions["dy"])), 0.005)

    def test_residuals_move_the_fingers_and_the_hand(self) -> None:
        env = self.env
        config = env.config
        env.reset(seed=0)
        start_hand = env.scene.hand_pose(config.side)[:3, 3].copy()
        action = np.zeros(env.action_size)
        action[FLEXION] = 1.0
        action[16] = 1.0
        env.step(action)
        expected = (1.0 - config.residual_smoothing) * config.residual_scale
        np.testing.assert_allclose(env.finger_residual[FLEXION], expected)
        np.testing.assert_allclose(env.hand_offset, [(1.0 - config.residual_smoothing) * config.hand_offset_scale, 0, 0])
        # The hand moved further along its own x than the replay moves it in one frame.
        replay = self.Env(replace(config, hand_offset_scale=0.0))
        try:
            replay.reset(seed=0)
            replay.step(np.zeros(replay.action_size))
            shifted = env.scene.hand_pose(config.side)[:3, 3] - replay.scene.hand_pose(config.side)[:3, 3]
            x_axis = env.scene.hand_poses[config.side][env.frame - 1, :3, 0]
            self.assertGreater(float(shifted @ x_axis), 0.5 * env.hand_offset[0])
        finally:
            replay.close()
        self.assertTrue(np.all(start_hand != env.scene.hand_pose(config.side)[:3, 3]))

    def test_a_lower_firmer_grip_can_succeed(self) -> None:
        """Success is reachable: gripping 6 cm lower and closing the fingers carries the bottle on some seeds."""
        env = self.Env(replace(self.env.config, residual_smoothing=0.0))
        try:

            def low_grip(environment):
                action = np.zeros(environment.action_size)
                action[16:] = np.array([-0.06, 0.0, 0.01]) / environment.config.hand_offset_scale
                if environment.frame >= 42:
                    action[FLEXION] = min(1.0, 0.6 / environment.config.residual_scale)
                return action

            infos: list[dict] = []
            results = [self._rollout(env, seed, low_grip, infos)[0] for seed in range(80, 86)]
            self.assertTrue(any(result["success"] for result in results))
            self.assertGreater(np.mean([result["lift_ratio"] for result in results]), 0.5)
            # The held bonus is paid exactly in the frames counted as held.
            weight = env.config.rewards.held
            for info in infos:
                self.assertEqual(info["reward_terms"]["held"], weight * float(info["held"]))
                self.assertTrue(info["carrying"] or not info["held"])
            self.assertTrue(any(info["held"] for info in infos))
            for result in results:
                # The swing (tilt of the long axis) is part of the rotation in the hand.
                self.assertLessEqual(result["max_swing_deg"], result["max_rotation_drift_deg"] + 1e-6)
                self.assertGreater(result["max_swing_deg"], 0.0)
        finally:
            env.close()


def _has_recorded_inputs() -> bool:
    from simulation.arctic_reference import object_pose_path

    folder = arctic_ketchup.RETARGET_DIR
    return (
        _has_inputs()
        and object_pose_path("ketchup").is_file()
        and (folder / "left" / "q_ref_sequence.npy").is_file()
    )


@unittest.skipUnless(_has_recorded_inputs(), "ARCTIC object.npy or the left hand's retargeting is missing")
class LeftPickupTests(unittest.TestCase):
    def test_left_pickup_starts_where_the_person_left_the_bottle(self) -> None:
        from environment.arctic_grasp_env import ArcticGraspConfig, ArcticGraspEnv
        from rl.residual_rl_utils import load_yaml_config
        from rl.train_grasp import config_from_mapping
        from simulation.arctic_reference import build_reference

        payload = load_yaml_config(Path(__file__).resolve().parents[1] / "configs" / "arctic_left_pickup_sac.yaml")
        config = config_from_mapping("grasp", payload["environment"])
        self.assertEqual((config.side, config.start_frame), ("left", 93))
        self.assertTrue(config.recorded_object and config.replay_other_hand)
        env = ArcticGraspEnv(config)
        try:
            self.assertEqual(env.scene.sides, ("right", "left"))
            env.reset(seed=80)
            # The centre of mass starts at the recorded one, up to the sampled +-5 mm (the yaw turns about it).
            recorded = build_reference("ketchup").poses[93]
            local_com = env.scene.model.body_ipos[env.scene.object_body]
            centre = recorded[:3, :3] @ local_com + recorded[:3, 3]
            self.assertLess(float(np.linalg.norm(env.scene.object_pose()[:3, 3] - centre)), 0.008)

            def rollout(seed, policy):
                env.reset(seed=seed)
                while True:
                    _, _, terminated, truncated, info = env.step(policy())
                    if terminated or truncated:
                        return info["episode_metrics"]

            replay = rollout(80, lambda: np.zeros(env.action_size))
            self.assertFalse(replay["success"])
            self.assertLess(replay["lift_ratio"], 0.2)

            def low_closed():
                # Found by a grid over constant actions: a lower, closed grip.
                action = np.zeros(env.action_size)
                action[16:] = (-1.0, -0.5, -1.0)
                action[FLEXION] = 1.0
                return action

            self.assertTrue(any(rollout(seed, low_closed)["success"] for seed in (80, 81, 82)))
        finally:
            env.close()


class GraspConfigTests(unittest.TestCase):
    def test_yaml_config_parses(self) -> None:
        from rl.residual_rl_utils import load_yaml_config
        from rl.train_grasp import grasp_config_from_mapping

        payload = load_yaml_config(Path(__file__).resolve().parents[1] / "configs" / "arctic_grasp_sac.yaml")
        config = grasp_config_from_mapping(payload["environment"])
        self.assertEqual(config.mass_range, (0.15, 0.35))
        self.assertEqual(config.rewards.success, 20.0)
        self.assertGreater(config.rewards.held, 0.0)
        with self.assertRaises(ValueError):
            grasp_config_from_mapping({"unknown_key": 1})
        with self.assertRaises(ValueError):
            grasp_config_from_mapping({"rewards": {"bogus": 1.0}})
        self.assertTrue(config.observe_slip)  # new runs observe the slip

    def test_runs_from_before_the_slip_fix_keep_observing_none(self) -> None:
        import json
        import tempfile

        from rl.train_grasp import config_from_mapping, load_experiment, resumed_environment

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            for environment, stored in (({}, False), ({"observe_slip": True}, True), ({"observe_slip": False}, False)):
                (run / "config.json").write_text(json.dumps({"task": "grasp", "environment": environment}), encoding="utf-8")
                self.assertIs(load_experiment(run)[1].observe_slip, stored)
                # --resume keeps the run's own observation, whatever the YAML's default.
                self.assertIs(resumed_environment(run, {}, config_from_mapping("grasp", {})).observe_slip, stored)
            with self.assertRaises(ValueError):
                resumed_environment(run, {"observe_slip": True}, config_from_mapping("grasp", {"observe_slip": True}))


class CheckpointSelectionTests(unittest.TestCase):
    def test_names_resolution_and_ties(self) -> None:
        import json
        import tempfile

        from rl.select_grasp_checkpoint import checkpoint_names, score
        from rl.train_grasp import SELECTED_CHECKPOINT, resolve_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "model").mkdir()
            (run / "normalization").mkdir()
            for step in (20000, 40000, 60000):
                (run / "model" / f"sac_step_{step:09d}.zip").write_bytes(b"")
            # A checkpoint without its normalisation cannot be evaluated.
            for step in (20000, 40000):
                (run / "normalization" / f"vecnormalize_step_{step:09d}.pkl").write_bytes(b"")
            self.assertEqual(checkpoint_names(run), ["step_000020000", "step_000040000"])

            self.assertEqual(resolve_checkpoint(run, "final"), "final")
            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint(run, "selected")
            (run / "model" / SELECTED_CHECKPOINT).write_text(json.dumps({"checkpoint": "step_000040000"}))
            self.assertEqual(resolve_checkpoint(run, "selected"), "step_000040000")

        self.assertAlmostEqual(score({"success_rate": 0.9, "mean_held_fraction": 0.8}), 1.7)
        rows = [{"checkpoint": "a", "score": 1.5}, {"checkpoint": "b", "score": 1.5}, {"checkpoint": "c", "score": 1.0}]
        # The same rule as select_grasp_checkpoint.main: ties go to the later checkpoint.
        self.assertEqual(max(reversed(rows), key=lambda row: row["score"])["checkpoint"], "b")


class ResumedLogTests(unittest.TestCase):
    def test_append_keeps_the_earlier_columns(self) -> None:
        import csv
        import tempfile

        from rl.callbacks import ResidualTrainingCallback

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episodes.csv"
            path.write_text("timesteps,success\n10,True\n", encoding="utf-8")
            callback = ResidualTrainingCallback(directory, checkpoint_frequency=10, append=True)
            callback._episode_file, callback._episode_writer = callback._open_log(path)
            # A metric added since the first run is dropped, the earlier ones continue.
            callback._write_episode_row({"timesteps": 20, "success": False, "max_swing_deg": 3.0})
            callback._episode_file.close()
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.reader(handle))
            self.assertEqual(rows, [["timesteps", "success"], ["10", "True"], ["20", "False"]])

            fresh = ResidualTrainingCallback(directory, checkpoint_frequency=10)
            handle, writer = fresh._open_log(path)
            handle.close()
            self.assertIsNone(writer)
            self.assertEqual(path.read_text(encoding="utf-8"), "")

    def test_resume_after_a_reboot_uses_the_newest_checkpoint(self) -> None:
        import os
        import tempfile

        from rl.train_grasp import _truncate_logs, resume_files

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model").mkdir()
            (root / "normalization").mkdir()
            (root / "training").mkdir()
            with self.assertRaises(FileNotFoundError):
                resume_files(root)
            for index, name in enumerate(("step_000050000", "step_000100000")):
                (root / "model" / f"sac_{name}.zip").write_bytes(b"")
                (root / "normalization" / f"vecnormalize_{name}.pkl").write_bytes(b"")
                os.utime(root / "model" / f"sac_{name}.zip", (1000 + index, 1000 + index))
            (root / "model" / "sac_step_000150000.zip").write_bytes(b"")  # its normalisation was never written
            os.utime(root / "model" / "sac_step_000150000.zip", (2000, 2000))
            model_path, normalizer_path = resume_files(root)
            self.assertEqual(model_path.name, "sac_step_000100000.zip")
            self.assertEqual(normalizer_path.name, "vecnormalize_step_000100000.pkl")

            log = root / "training" / "episodes.csv"
            log.write_text("timesteps,success\n90000,True\n100000,False\n120000,True\n", encoding="utf-8")
            _truncate_logs(root, 100000)
            self.assertEqual(log.read_text(encoding="utf-8").split(), ["timesteps,success", "90000,True", "100000,False"])
            moved = root / "training" / "episodes_after_100000.csv"
            self.assertEqual(moved.read_text(encoding="utf-8").split(), ["timesteps,success", "120000,True"])
            # Resumed from the same checkpoint again: the second stopped tail is added, not overwritten.
            with log.open("a", encoding="utf-8") as handle:
                handle.write("110000,False\n")
            _truncate_logs(root, 100000)
            self.assertEqual(moved.read_text(encoding="utf-8").split(), ["timesteps,success", "120000,True", "110000,False"])
            self.assertEqual(log.read_text(encoding="utf-8").split(), ["timesteps,success", "90000,True", "100000,False"])


if __name__ == "__main__":
    unittest.main()
