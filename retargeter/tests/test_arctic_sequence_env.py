from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from simulation import arctic_ketchup
from simulation.arctic_reference import object_pose_path


def _has_inputs() -> bool:
    folder = arctic_ketchup.RETARGET_DIR
    return (
        arctic_ketchup.SEQUENCE_PATH.is_file()
        and object_pose_path("ketchup").is_file()
        and all((folder / side / "q_ref_sequence.npy").is_file() for side in ("right", "left"))
    )


@unittest.skipUnless(_has_inputs(), "ketchup_grab_01 data, ARCTIC object.npy or the two-hand retargeting is missing")
class ArcticSequenceEnvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from environment.arctic_sequence_env import ArcticSequenceConfig, ArcticSequenceEnv

        cls.Config = ArcticSequenceConfig
        cls.env = ArcticSequenceEnv(ArcticSequenceConfig())

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def _rollout(self, env, seed: int, options=None):
        observation, _ = env.reset(seed=seed, options=options)
        observations = [observation]
        while True:
            observation, reward, terminated, truncated, info = env.step(np.zeros(env.action_size))
            observations.append(observation)
            self.assertTrue(np.all(np.isfinite(observation)))
            self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))
            if terminated or truncated:
                return info["episode_metrics"], np.asarray(observations)

    def test_spaces_and_environment_checker(self) -> None:
        from stable_baselines3.common.env_checker import check_env

        env = self.env
        self.assertEqual(env.action_space.shape, (38,))
        self.assertEqual(env.observation_space.shape, (207,))
        self.assertEqual((env.start_frame, env.end_frame), (31, 653))
        check_env(env, warn=True, skip_render_check=True)
        spec = env.interface_spec()
        self.assertEqual(spec["stage_ends"][-1], 653)
        self.assertEqual(spec["start_frames"], [93, 497])

    def test_slip_input_is_the_objects_velocity_in_each_hand(self) -> None:
        env = self.env
        per_hand = 88  # q, q_dot, q_ref, residual (16 each), shift (3), forces (6), pose (9), slip (3), gravity (3)
        slips = {"right": slice(82, 85), "left": slice(per_hand + 82, per_hand + 85)}
        moving = 0
        for observe_slip in (True, False):
            env.config = replace(env.config, observe_slip=observe_slip)
            try:
                observation, _ = env.reset(seed=0)
                for _ in range(15):
                    before = {side: env._relative_pose(side)[:3, 3] for side in slips}
                    observation, *_ = env.step(np.zeros(env.action_size))
                    for side, slip in slips.items():
                        velocity = (env._relative_pose(side)[:3, 3] - before[side]) * env.scene.config.fps * 100.0
                        expected = velocity if observe_slip else np.zeros(3)
                        np.testing.assert_allclose(observation[slip], expected, rtol=1e-5, atol=1e-4)
                        moving += int(observe_slip and np.linalg.norm(velocity) > 0.5)
            finally:
                env.config = replace(env.config, observe_slip=True)
        self.assertGreater(moving, 0)

    def test_zero_action_is_the_replay_and_loses_the_bottle(self) -> None:
        first, observations_first = self._rollout(self.env, 80)
        second, observations_second = self._rollout(self.env, 80)
        np.testing.assert_allclose(observations_first, observations_second)
        self.assertTrue(first["lost"])
        self.assertFalse(first["success"])
        self.assertLess(first["lost_frame"], 70)  # on the first lift
        self.assertEqual(first["segments_completed"], 0)
        # The person lifted it; the replayed hand barely did.
        self.assertGreater(self.env.carry_rise[0][1], 0.05)
        self.assertLess(first["first_carry_rise_ratio"], 0.2)
        self.assertEqual(first["first_carry_rise_ratio"], first["last_carry_rise_ratio"])

    def test_horizon_and_mid_sequence_start(self) -> None:
        env = self.env
        try:
            self.assertEqual(env.set_horizon(91), 91)
            metrics, _ = self._rollout(env, 3)
            self.assertLessEqual(metrics["start_frame"] + metrics["frames"], 91)
            observation, info = env.reset(seed=5, options={"start_frame": 93})
            self.assertEqual(env.frame, 93)
            self.assertEqual(info["conditions"]["start_frame"], 93)
            # The bottle starts where the person left it (plus the sampled pose error).
            self.assertLess(env._tracking_error()[0], 1e-6)
            centre = env.scene.object_pose()[:3, 3]
            self.assertLess(np.linalg.norm(centre - env.reference_com[93]), 0.015)
        finally:
            env.set_horizon(None)
        self.assertEqual(env.horizon, 653)

    def test_position_error_allows_for_the_gripping_hand_shift(self) -> None:
        import mujoco

        from environment.arctic_sequence_env import _closest_on_segment

        env = self.env
        env.reset(seed=1)
        before, _, _, _ = env._tracking_error()
        # A grip begins with the hand shifted but the bottle still standing: no extra error.
        env.grip_reference["right"] = np.eye(4)
        env.grip_base["right"] = env.compensation.copy()
        env.hand_offset["right"] = np.array([0.05, -0.02, 0.01])
        gripped, _, _, _ = env._tracking_error()
        self.assertLessEqual(gripped, before + 1e-12)
        # The shifted hand pushes the bottle along by its shift: still following exactly.
        raw = env.scene.object_pose()[:3, 3] - env.reference_com[env.frame]
        address = env.scene.object_qpos
        env.scene.data.qpos[address : address + 3] += env._hand_shift("right") - raw
        mujoco.mj_kinematics(env.scene.model, env.scene.data)
        pushed, _, pushed_cm, _ = env._tracking_error()
        self.assertLess(pushed, 1e-9)
        # When the grip ends, the allowance is kept: the error stays continuous.
        env.grip_reference["right"] = None
        _, _, released_cm, _ = env._tracking_error()
        np.testing.assert_allclose(released_cm, pushed_cm, atol=1e-9)
        # Only displacements along the shift are excused.
        np.testing.assert_allclose(_closest_on_segment(np.array([2.0, 1.0, 0.0]), np.zeros(3), np.array([1.0, 0, 0])), [1, 0, 0])
        np.testing.assert_allclose(_closest_on_segment(np.array([-1.0, 1.0, 0.0]), np.zeros(3), np.array([1.0, 0, 0])), [0, 0, 0])

    def test_randomisation_and_evaluation_config(self) -> None:
        from environment.arctic_sequence_env import evaluation_config

        env = self.env
        _, a = env.reset(seed=3)
        _, b = env.reset(seed=3)
        self.assertEqual(a["conditions"], b["conditions"])
        config = evaluation_config(replace(env.config, horizon_frame=91, random_start_probability=0.3))
        self.assertIsNone(config.horizon_frame)
        self.assertEqual(config.random_start_probability, 0.0)


class SequenceConfigTests(unittest.TestCase):
    def test_yaml_config_parses(self) -> None:
        from rl.residual_rl_utils import load_yaml_config
        from rl.train_grasp import config_from_mapping

        payload = load_yaml_config(Path(__file__).resolve().parents[1] / "configs" / "arctic_sequence_sac.yaml")
        self.assertEqual(payload["task"], "sequence")
        config = config_from_mapping("sequence", payload["environment"])
        self.assertEqual(config.mass_range, (0.15, 0.35))
        self.assertLess(config.follow_position, config.lost_position)
        with self.assertRaises(ValueError):
            config_from_mapping("sequence", {"lift_ratio": 1})
        with self.assertRaises(ValueError):
            config_from_mapping("bogus", {})

    def test_summary_leaves_out_undefined_metrics(self) -> None:
        from rl.evaluate_grasp import TASKS, summarize

        keys = TASKS["sequence"]["summary"]
        row = {key: 1.0 for key in keys} | {"success": False, "lost": True}
        rows = [row | {"first_carry_rise_ratio": 0.5}, row | {"first_carry_rise_ratio": float("nan")}]
        rows = [entry | {"last_carry_rise_ratio": float("nan")} for entry in rows]
        summary = summarize(rows, "sequence")
        self.assertEqual(summary["mean_first_carry_rise_ratio"], 0.5)
        self.assertIsNone(summary["mean_last_carry_rise_ratio"])
        self.assertEqual(summary["mean_held_fraction"], 1.0)

    def test_reset_hand_restores_only_that_hands_actions(self) -> None:
        import gymnasium as gym
        import torch
        from stable_baselines3 import SAC

        from rl.train_grasp import hand_outputs
        from rl.train_sac import initialise_residual_policy

        class TwoHands(gym.Env):
            observation_space = gym.spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
            action_space = gym.spaces.Box(-1.0, 1.0, (38,), dtype=np.float32)

            def reset(self, *, seed=None, options=None):
                return np.zeros(3, dtype=np.float32), {}

            def step(self, action):
                return np.zeros(3, dtype=np.float32), 0.0, True, False, {}

        self.assertEqual(hand_outputs(38, "right"), slice(0, 19))
        self.assertEqual(hand_outputs(38, "left"), slice(19, 38))
        model = SAC("MlpPolicy", TwoHands(), buffer_size=10, device="cpu")
        mean_before = model.actor.mu.weight.detach().clone()
        std_before = model.actor.log_std.bias.detach().clone()
        initialise_residual_policy(model, zero_mean=True, log_std=-1.5, outputs=hand_outputs(38, "left"))
        mean, bias = model.actor.mu.weight.detach(), model.actor.mu.bias.detach()
        log_std = model.actor.log_std.bias.detach()
        self.assertTrue(torch.equal(mean[:19], mean_before[:19]))
        self.assertTrue(torch.equal(log_std[:19], std_before[:19]))
        self.assertEqual(float(mean[19:].abs().sum() + bias[19:].abs().sum()), 0.0)
        self.assertTrue(torch.all(log_std[19:] == -1.5))

    def test_curriculum_advances_on_successes_from_the_start(self) -> None:
        import json
        import tempfile

        from rl.train_grasp import CurriculumCallback

        calls = []
        with tempfile.TemporaryDirectory() as directory:
            callback = CurriculumCallback([91, 239, 653], 31, Path(directory), stage_success=0.5, window=4)
            environment = SimpleNamespace(env_method=lambda *args: calls.append(args))
            callback.model = SimpleNamespace(
                get_env=lambda: environment,
                logger=SimpleNamespace(record=lambda *args, **kwargs: None),
                num_timesteps=0,
            )
            if "logger" in vars(callback):  # older Stable-Baselines3 keeps it as an attribute
                callback.logger = callback.model.logger
            callback._on_training_start()

            def episode(success, start=31, horizon=91):
                metrics = {"success": success, "start_frame": start, "horizon": horizon}
                callback.locals = {"infos": [{"episode_metrics": metrics}]}
                callback._on_step()

            for success in (True, False, True):
                episode(success)
            episode(True, start=93)  # a mid-sequence start does not count
            self.assertEqual(callback.horizon, 91)
            episode(False)  # 2 of the last 4 from the start: advance
            self.assertEqual(callback.horizon, 239)
            self.assertEqual(calls, [("set_horizon", 91), ("set_horizon", 239)])
            state = json.loads((Path(directory) / "training" / "curriculum.json").read_text())
            self.assertEqual(state["stage"], 1)
            # A resumed run picks the stage up again.
            resumed = CurriculumCallback([91, 239, 653], 31, Path(directory), stage_success=0.5, window=4)
            self.assertEqual(resumed.horizon, 239)
            # Finer stages on resume: continue at the first new end after the last one passed (91).
            finer = CurriculumCallback([61, 91, 121, 150, 239, 653], 31, Path(directory), stage_success=0.5, window=4)
            self.assertEqual(finer.horizon, 121)

    def test_split_stage_ends(self) -> None:
        from rl.train_grasp import split_stage_ends

        ends = [91, 239, 318, 392, 483, 653]
        self.assertEqual(split_stage_ends(ends, 31, None), ends)
        finer = split_stage_ends(ends, 31, 35)
        self.assertEqual(finer[:7], [61, 91, 121, 150, 180, 209, 239])
        self.assertTrue(set(ends) <= set(finer))
        self.assertLessEqual(max(b - a for a, b in zip([31, *finer], finer)), 35)


if __name__ == "__main__":
    unittest.main()
