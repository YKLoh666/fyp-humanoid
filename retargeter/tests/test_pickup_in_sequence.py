from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from simulation import arctic_ketchup
from simulation.arctic_reference import object_pose_path

ROOT = Path(__file__).resolve().parents[1]
FLEXION = [2, 3, 5, 6, 8, 9, 11, 12, 14, 15]  # as tests/test_arctic_grasp_env.py


def _has_inputs() -> bool:
    folder = arctic_ketchup.RETARGET_DIR
    return (
        arctic_ketchup.SEQUENCE_PATH.is_file()
        and object_pose_path("ketchup").is_file()
        and all((folder / side / "q_ref_sequence.npy").is_file() for side in ("right", "left"))
    )


@unittest.skipUnless(_has_inputs(), "ketchup_grab_01 data, ARCTIC object.npy or the two-hand retargeting is missing")
class PickupInSequenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from environment.arctic_grasp_env import ArcticGraspEnv
        from environment.arctic_sequence_env import ArcticSequenceConfig, ArcticSequenceEnv
        from rl.residual_rl_utils import load_yaml_config
        from rl.train_grasp import config_from_mapping

        payload = load_yaml_config(ROOT / "configs" / "arctic_left_pickup_sac.yaml")
        quiet = {"mass_range": None, "friction_range": None, "position_noise": 0.0, "yaw_noise_deg": 0.0}
        cls.pickup_config = replace(config_from_mapping("grasp", payload["environment"]), **quiet)
        cls.grasp = ArcticGraspEnv(cls.pickup_config)
        cls.sequence = ArcticSequenceEnv(replace(ArcticSequenceConfig(), **quiet))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.grasp.close()
        cls.sequence.close()

    def test_observation_matches_the_grasp_env(self) -> None:
        from rl.evaluate_pickup_in_sequence import GraspObservation
        from rl.train_grasp import hand_outputs

        # The lower, closed grip that carries the bottle (tests/test_arctic_grasp_env.py): drift is observed too.
        action = np.zeros(self.grasp.action_size)
        action[16:] = (-1.0, -0.5, -1.0)
        action[FLEXION] = 1.0
        both = np.zeros(self.sequence.action_size)
        both[hand_outputs(self.sequence.action_size, self.pickup_config.side)] = action
        for observe_slip in (True, False):  # new runs, and runs from before the slip input was fixed
            config = replace(self.pickup_config, observe_slip=observe_slip)
            self.grasp.config = config
            try:
                observe = GraspObservation(config, self.sequence.scene)
                expected, _ = self.grasp.reset(seed=0)
                self.sequence.reset(seed=0, options={"start_frame": config.start_frame})
                np.testing.assert_allclose(observe(self.sequence), expected, atol=1e-5)
                drifted = slipped = 0
                for _ in range(config.end_frame - config.start_frame):
                    expected, _, done, _, _ = self.grasp.step(action)
                    self.sequence.step(both)
                    self.assertEqual(self.sequence.frame, self.grasp.frame)
                    observed = observe(self.sequence)
                    np.testing.assert_allclose(observed, expected, atol=1e-4, err_msg=f"frame {self.grasp.frame}")
                    drifted += int(np.any(observed[-7:-4] != 0.0))
                    slipped += int(np.any(observed[82:85] != 0.0))
                    if done:
                        break
            finally:
                self.grasp.config = self.pickup_config
            self.assertGreater(drifted, 0)
            self.assertEqual(slipped > 0, observe_slip)

    def test_pickup_policy_drives_its_hand_only_in_its_window(self) -> None:
        from rl.evaluate_pickup_in_sequence import check_compatible, with_pickup
        from rl.train_grasp import hand_outputs

        env, config = self.sequence, self.pickup_config
        check_compatible(env.config, config)
        with self.assertRaises(ValueError):
            check_compatible(env.config, replace(config, residual_scale=0.25))
        hand = hand_outputs(env.action_size, config.side)
        other = hand_outputs(env.action_size, "right")
        shapes = set()

        def pickup(observation):
            shapes.add(observation.shape)
            return np.full(self.grasp.action_size, -0.25)

        frames = set()
        for other_hand, other_value in (("policy", 0.1), ("replay", 0.0)):
            policy = with_pickup(env, lambda _: np.full(env.action_size, 0.1), pickup, config, other_hand=other_hand)
            for start in (config.start_frame - 3, config.end_frame - 3):  # across both ends of the window
                observation, _ = env.reset(seed=0, options={"start_frame": start})
                for _ in range(6):
                    inside = config.start_frame <= env.frame < config.end_frame
                    frames.add((env.frame, inside))
                    action = policy(observation)
                    np.testing.assert_allclose(action[hand], -0.25 if inside else 0.1)
                    np.testing.assert_allclose(action[other], other_value if inside else 0.1)
                    observation, *_ = env.step(action)
        self.assertIn((config.start_frame, True), frames)
        self.assertIn((config.end_frame, False), frames)
        self.assertEqual(shapes, {self.grasp.observation_space.shape})

    def test_anchor_moves_the_whole_hand_until_reset(self) -> None:
        env, scene = self.sequence, self.sequence.scene

        def left_hand_after(anchor):
            env.reset(seed=0, options={"start_frame": 60})  # the left hand is free until frame 100
            if anchor is not None:
                scene.set_hand_anchor("left", anchor)
            for _ in range(5):
                env.step(np.zeros(env.action_size))
            return scene.hand_pose("left")

        plain = left_hand_after(None)
        moved = left_hand_after((0.03, -0.02, 0.0))
        np.testing.assert_allclose(moved[:3, 3] - plain[:3, 3], (0.03, -0.02, 0.0), atol=0.005)
        np.testing.assert_allclose(moved[:3, :3], plain[:3, :3], atol=0.02)
        env.reset(seed=0)
        self.assertFalse(np.any(scene.hand_anchor["left"]))

    def test_anchored_pickup_hand_moves_to_the_robots_object_before_the_pickup(self) -> None:
        from rl.evaluate_pickup_in_sequence import ANCHOR_FRAMES, ANCHOR_SPEED, with_pickup

        env, config = self.sequence, self.pickup_config
        start = config.start_frame
        # The person's object 4 cm away along -x around the pickup: the robot's then lies at +4 cm.
        recorded = env.reference_com.copy()
        env.reference_com[start - ANCHOR_FRAMES - 2 : start + 5, 0] -= 0.04
        try:
            policy = with_pickup(env, lambda _: np.zeros(env.action_size), lambda _: np.zeros(19), config, anchor=True)
            observation, _ = env.reset(seed=0, options={"start_frame": start - ANCHOR_FRAMES - 2})
            anchors, targets = [], []
            while env.frame <= start + 3:
                targets.append(env.scene.object_pose()[:3, 3] - env.reference_com[env.frame])
                policy(observation)
                anchors.append(env.scene.hand_anchor[config.side].copy())
                observation, *_ = env.step(np.zeros(env.action_size))
        finally:
            env.reference_com[:] = recorded
        anchors, targets = np.asarray(anchors), np.asarray(targets)
        at_start = ANCHOR_FRAMES + 2  # the frame-93 call
        self.assertFalse(np.any(anchors[:2]))  # nothing before the anchor's frames
        self.assertFalse(np.any(anchors[:, 2]))  # horizontal only
        self.assertLessEqual(float(np.abs(np.diff(anchors, axis=0)).max()), ANCHOR_SPEED + 1e-12)
        self.assertGreater(float(anchors[at_start, 0]), 0.025)
        self.assertLess(float(np.linalg.norm(anchors[at_start, :2] - targets[at_start, :2])), 0.01)
        np.testing.assert_array_equal(anchors[-1], anchors[at_start])  # held after the pickup's start


if __name__ == "__main__":
    unittest.main()
