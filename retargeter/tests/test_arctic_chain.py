"""The skill-chain options of the sequence environment and the chain tooling (rl/chain.py, rl/train_chain.py)."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from environment.arctic_sequence_env import ArcticSequenceConfig, ArcticSequenceEnv, playback_rates
from rl.chain import (
    DEFAULT_CONFIG,
    Skill,
    build_envs,
    close_envs,
    load_bank,
    load_chain,
    parse_skills,
    run_chain,
    save_bank,
    skill_config,
    skill_training_payload,
)
from rl.train_chain import training_state
from rl.train_grasp import config_from_mapping
from simulation.arctic_grab import FLEXION_COMMAND_INDICES

CHAIN = dict(
    playback_max_speed=0.5,
    playback_max_turn_deg=120.0,
    playback_min_rate=0.3,
    anchor_hands=True,
    follow_mode="displacement",
    grip_scale=1.8,
    finger_torque_limit=0.93,
    forward_each_frame=True,
)


class ChainEnvironmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = ArcticSequenceEnv(ArcticSequenceConfig(start_frame=31, end_frame=150, **CHAIN))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def test_actions_wait_for_the_grasp_with_act_from_grasp(self) -> None:
        """act_from_grasp: before the active hand's first hold (s01's right hand: frame 41) less the lead,
        the hands replay the person's approach whatever the policy does; then its actions act."""
        env = ArcticSequenceEnv(ArcticSequenceConfig(
            start_frame=31, end_frame=96, active_sides=("right",), act_from_grasp=3, **CHAIN
        ))
        try:
            self.assertEqual(env.act_frame, 38)
            traces = []
            for value in (0.0, 0.8):
                env.reset(seed=4)
                trace = []
                while env.frame < 45:
                    observation, *_ = env.step(np.full(env.action_size, value))
                    trace.append((env.frame, observation))
                traces.append(trace)
            before = [i for i, (frame, _) in enumerate(traces[0]) if frame < 38]
            self.assertTrue(before)
            for i in before:  # identical while waiting
                np.testing.assert_array_equal(traces[0][i][1], traces[1][i][1])
            self.assertFalse(np.array_equal(traces[0][-1][1], traces[1][-1][1]))  # then the actions act
        finally:
            env.close()
        with self.assertRaises(ValueError):
            ArcticSequenceConfig(act_from_grasp=-1)

    def test_playback_slows_where_the_person_is_fast(self) -> None:
        env = self.env
        rates = env.rates
        self.assertTrue(np.all((rates >= 0.3 - 1e-12) & (rates <= 1.0)))
        self.assertTrue(np.allclose(rates[5:30], 1.0))  # the bottle stands still
        self.assertLess(rates[150:210].min(), 0.6)  # the first turn upside down
        # The legacy table is unchanged by the lead: a faster limit never slows more.
        faster = playback_rates(env.reference, env.reference_com, 30.0, 1.0, 400.0, 0.3)
        self.assertTrue(np.all(faster >= rates - 1e-12))

    def test_each_step_advances_the_recording_by_the_rate(self) -> None:
        env = self.env
        env.reset(seed=1)
        for _ in range(20):
            clock, rate = env.scene.clock, env._rate()
            env.step(np.zeros(env.action_size))
            self.assertAlmostEqual(env.scene.clock - clock, rate, places=9)
            self.assertEqual(env.frame, int(np.floor(env.scene.clock + 1e-9)))

    def test_observation_has_the_squeeze_and_the_rate(self) -> None:
        env = self.env
        observation, _ = env.reset(seed=2)
        self.assertEqual(env.action_size, 40)  # 16 + 3 + 1 per hand
        self.assertEqual(observation.shape, (207 + 2 + 1,))
        self.assertAlmostEqual(float(observation[-1]), env._rate())

    def test_state_restores_exactly(self) -> None:
        env = self.env
        env.reset(seed=3)
        rng = np.random.default_rng(0)
        for _ in range(12):
            env.step(rng.uniform(-0.5, 0.5, env.action_size))
        state = env.get_state()
        actions = rng.uniform(-0.5, 0.5, (15, env.action_size))
        first = [np.append(*env.step(action)[:2]) for action in actions]
        observation, _ = env.reset(options={"state": state})
        self.assertEqual(env.episode_start, state["frame"])
        second = [np.append(*env.step(action)[:2]) for action in actions]
        for a, b in zip(first, second):  # observations and rewards
            np.testing.assert_array_equal(a, b)

    def test_squeeze_closes_every_flexion_joint(self) -> None:
        env = self.env
        env.reset(seed=4)
        action = np.zeros(env.action_size)
        action[19] = 1.0  # right squeeze, full
        action[39] = -1.0  # left: negative is no squeeze
        env.step(action)
        self.assertAlmostEqual(env.grip["right"], 0.5 * 1.8)
        self.assertEqual(env.grip["left"], 0.0)
        kinematics = env.scene.scenes["right"].kinematics
        command = env.scene.command_offset["right"][kinematics.command_indices]
        flexion = list(FLEXION_COMMAND_INDICES)
        np.testing.assert_allclose(command[flexion], 0.9)
        np.testing.assert_allclose(np.delete(command, flexion), 0.0)

    def test_squeeze_dead_zone(self) -> None:
        env = ArcticSequenceEnv(replace(self.env.config, grip_deadzone=0.3), scene=self.env.scene)
        try:
            env.reset(seed=4)
            action = np.zeros(env.action_size)
            action[19] = 0.29  # inside the dead zone: exploration noise around 0 does nothing
            env.step(action)
            self.assertEqual(env.grip["right"], 0.0)
            action[19] = 1.0  # full squeeze is still grip_scale
            env.step(action)
            self.assertAlmostEqual(env.grip["right"], 0.5 * 1.8)
            action[19] = 0.65  # half way through the rest of the range
            env.reset(seed=4)
            env.step(action)
            self.assertAlmostEqual(env.grip["right"], 0.5 * 0.5 * 1.8)
        finally:
            env.close()

    def test_tracking_reward_is_positive_and_largest_when_following_exactly(self) -> None:
        env = self.env
        env.reset(seed=6)
        _, _, _, _, info = env.step(np.zeros(env.action_size))
        self.assertNotIn("tracking", info["reward_terms"])  # off by default
        rewards = replace(env.config.rewards, tracking=2.0)
        tracked = ArcticSequenceEnv(replace(env.config, rewards=rewards), scene=env.scene)
        try:
            tracked.reset(seed=6)
            while True:  # from the person's first contact on
                rate = tracked._rate()
                _, _, _, _, info = tracked.step(np.zeros(tracked.action_size))
                if tracked.frame >= tracked.reference.first_contact:
                    break
                self.assertEqual(info["reward_terms"]["tracking"], 0.0)
            position, rotation, _, _ = tracked._tracking_error()
            expected = rate * 2.0 * (1 - position / 0.12) * (1 - rotation / np.radians(90.0))
            self.assertGreater(info["reward_terms"]["tracking"], 0.0)
            self.assertAlmostEqual(info["reward_terms"]["tracking"], expected)
        finally:
            tracked.close()

    def test_finger_torque_limit(self) -> None:
        env = self.env
        for side in ("right", "left"):
            ranges = env.scene.model.actuator_ctrlrange[env.scene.finger_actuators[side]]
            np.testing.assert_allclose(ranges, [[-0.93, 0.93]] * len(ranges))

    def test_displacement_error_compares_motion_since_the_segment_began(self) -> None:
        env = self.env
        env.reset(seed=5)
        pose = env.scene.object_pose()
        com, rotation = env._reference_at(env._clock())
        env.segment_base = {
            "robot_com": pose[:3, 3] - np.array([0.0, 0.0, 0.10]),  # the robot's rose 10 cm
            "robot_rotation": pose[:3, :3],
            "person_com": com - np.array([0.0, 0.0, 0.07]),  # the person's 7 cm
            "person_rotation": rotation,
        }
        position, angle, vector, _ = env._tracking_error()
        self.assertAlmostEqual(position, 0.03)
        np.testing.assert_allclose(vector, [0.0, 0.0, 3.0], atol=1e-9)
        self.assertAlmostEqual(angle, 0.0)

    def test_hands_move_to_the_robots_bottle_before_the_persons_grasp(self) -> None:
        env = ArcticSequenceEnv(
            ArcticSequenceConfig(start_frame=93, end_frame=110, active_sides=("left",), **{**CHAIN, "grip_scale": 0.0}),
            scene=self.env.scene,
        )
        try:
            env.reset(seed=6)
            env.scene.data.qpos[env.scene.object_qpos] += 0.04  # the robot's bottle 4 cm off the person's
            env.scene.refresh()
            env.step(np.zeros(env.action_size))
            # The left grasps at 100 (within 8 frames): 1.5 cm toward it; the right let go at 91: stays.
            self.assertAlmostEqual(float(np.linalg.norm(env.scene.hand_anchor["left"])), 0.015, places=6)
            self.assertGreater(env.scene.hand_anchor["left"][0], 0.01)
            np.testing.assert_array_equal(env.scene.hand_anchor["right"], 0.0)
            self.assertEqual(env.action_size, 19)
        finally:
            env.close()

    def test_rest_ends_need_the_bottle_upright_and_air_ends_only_following(self) -> None:
        env = self.env
        env.reset(seed=7)
        env.set_horizon(38)  # the bottle stands on the block (frames 0-40)
        self.assertTrue(env._succeeded(True))
        env.config = replace(env.config, upright_tilt_deg=-1.0)  # nothing counts as upright
        try:
            self.assertFalse(env._succeeded(True))
            env.set_horizon(60)  # the first carry: in the air
            self.assertTrue(env._succeeded(True))
        finally:
            env.config = replace(env.config, upright_tilt_deg=15.0)
            env.set_horizon(None)


class ChainToolingTest(unittest.TestCase):
    def test_config_skills_are_contiguous_and_train_per_skill(self) -> None:
        payload, skills = load_chain(DEFAULT_CONFIG)
        self.assertEqual((skills[0].start, skills[-1].end), (31, 653))
        self.assertEqual(len(skills), 9)
        training = skill_training_payload(payload, skills[1], "output/chain/skill_2_left_pickup/bank.pkl")
        self.assertEqual(training["curriculum"], {"enabled": False})
        config = config_from_mapping("sequence", training["environment"])
        self.assertEqual(config.active_sides, ("left",))
        self.assertEqual((config.start_frame, config.end_frame), (96, 150))
        self.assertTrue(config.observe_slip)
        self.assertEqual(config.follow_mode, "displacement")
        with self.assertRaises(ValueError):
            parse_skills({"skills": [{"name": "a", "start": 31, "end": 60}, {"name": "b", "start": 61, "end": 90}]})

    def test_clip_skills_name_their_segment(self) -> None:
        """A clip's skills (simulation.demos chain) are segments of its demo set's recording."""
        payload = {"environment": {"object_name": "ketchup"}, "skills": [
            {"name": "right_pickup", "start": 33, "end": 112, "sides": ["right"], "segment": 0},
            {"name": "left_receive", "start": 112, "end": 178, "sides": ["left"], "segment": 1},
        ]}
        skills = parse_skills(payload)
        self.assertEqual([skill.segment for skill in skills], [0, 1])
        self.assertEqual(skill_training_payload(payload, skills[1], None)["environment"]["segment"], 1)
        legacy = skill_training_payload(payload, replace(skills[1], segment=None), None)["environment"]
        self.assertNotIn("segment", legacy)

    def test_runs_and_states_carry_over_between_skills(self) -> None:
        payload, _ = load_chain(DEFAULT_CONFIG)
        skills = [Skill(0, "wait", 31, 35, ("right",)), Skill(1, "approach", 35, 39, ("right", "left"))]
        envs = build_envs(payload, skills)
        try:
            self.assertIs(envs[1].scene, envs[0].scene)
            starts = []
            result = run_chain(envs, [None, None], 11, on_frame=lambda i, env, info: starts.append((i, env.frame)) if info is None else None)
            self.assertTrue(result.success, result.skills)
            self.assertEqual([metrics["start_frame"] for metrics in result.skills], [31, 35])
            self.assertEqual(starts, [(0, 31), (1, 35)])
            self.assertEqual(result.state["frame"], 39)

            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "bank.pkl"
                envs[0].reset(seed=12)
                early = envs[0].get_state()
                save_bank(path, [early], {70: result.state}, {"note": "test"})
                self.assertEqual(load_bank(path)["info"], {"note": "test"})
                banked = ArcticSequenceEnv(
                    skill_config(payload, skills[1], str(path)), scene=envs[0].scene
                )
                try:
                    banked.reset(seed=70)  # a seed with its own state
                    self.assertEqual(banked.frame, 39)
                    banked.reset(seed=3)  # any other: a training state
                    self.assertEqual(banked.frame, 31)
                    self.assertEqual(banked._episode_conditions["mass"], early["conditions"]["mass"])
                finally:
                    banked.close()
        finally:
            close_envs(envs)

    def test_training_state_of_a_run_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            self.assertEqual(training_state(run, 1000), "new")
            (run / "model").mkdir()
            (run / "normalization").mkdir()
            (run / "model" / "sac_step_000000500.zip").write_bytes(b"")
            self.assertEqual(training_state(run, 1000), "new")  # no normalisation saved with it
            (run / "normalization" / "vecnormalize_step_000000500.pkl").write_bytes(b"")
            self.assertEqual(training_state(run, 1000), "resume")
            self.assertEqual(training_state(run, 500), "done")
            (run / "trained.json").write_text("{}")
            self.assertEqual(training_state(run, 1000), "done")

    def test_defaults_keep_the_legacy_sequence_task(self) -> None:
        config = config_from_mapping("sequence", {})
        self.assertIsNone(config.playback_max_speed)
        self.assertFalse(config.anchor_hands or config.forward_each_frame)
        self.assertEqual((config.follow_mode, config.grip_scale, config.active_sides), ("allowance", 0.0, ("right", "left")))
        self.assertEqual((config.grip_deadzone, config.rewards.tracking), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
