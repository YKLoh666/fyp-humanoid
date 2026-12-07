"""The bottle set (simulation/bottles.py) and the sequence environment on other bottles."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from environment.arctic_sequence_env import ArcticSequenceConfig, ArcticSequenceEnv, SequenceRewardWeights
from rl.chain import load_chain, run_chains, skill_config
from simulation.arctic_object import object_vertices
from simulation.arctic_reference import build_reference
from simulation.bottles import (
    BOTTLE_SET,
    DESCRIPTOR_SIZE,
    KETCHUP_ID,
    bottle_ids,
    load_bottle_set,
    object_config,
    orient_scan,
    profile_bottle,
    rest_pose,
    shape_descriptor,
)

BOTTLE_CHAIN = "configs/bottle_chain_sac.yaml"


def signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


class BottleShapeTest(unittest.TestCase):
    params = {"height": 0.22, "width": 0.06, "depth": 0.08, "exponent": 4.0, "shoulder": 0.7,
              "neck_radius": 0.015, "neck_length": 0.03, "cap_length": 0.02}

    def test_generated_bottle_has_its_parameters(self) -> None:
        (body, faces), (cap, cap_faces) = profile_bottle(self.params)
        self.assertAlmostEqual(body[:, 0].min(), -0.22, places=6)  # base at -height, top of the neck at 0
        self.assertAlmostEqual(body[:, 0].max(), 0.0, places=6)
        middle = body[np.abs(body[:, 0] + 0.11) < 0.02]
        self.assertAlmostEqual(np.ptp(middle[:, 1]), 0.06, places=3)
        self.assertAlmostEqual(np.ptp(middle[:, 2]), 0.08, places=3)
        top = body[body[:, 0] > -0.01]
        self.assertAlmostEqual(np.ptp(top[:, 1]), 0.03, places=3)  # the neck
        self.assertGreater(signed_volume(body, faces), 0.0)  # closed and facing outwards
        self.assertGreater(signed_volume(cap, cap_faces), 0.0)
        descriptor = shape_descriptor(body)
        self.assertEqual(len(descriptor), DESCRIPTOR_SIZE)
        self.assertAlmostEqual(descriptor[0], 22.0, places=3)
        self.assertAlmostEqual(descriptor[5], 6.0, places=1)  # width at half height, cm
        self.assertAlmostEqual(descriptor[6], 8.0, places=1)

    def test_scan_is_turned_into_the_convention(self) -> None:
        (body, faces), _ = profile_bottle(self.params)
        # As a scanner gives it: standing on z = 0, the wide direction along x.
        scan = np.column_stack([body[:, 2], body[:, 1], body[:, 0] + 0.22])
        flipped = np.column_stack([scan[:, 0], -scan[:, 1], scan[:, 2]])  # right-handed again: (z, -y, x)
        oriented = orient_scan(flipped)
        self.assertAlmostEqual(oriented[:, 0].min(), -0.22, places=6)
        self.assertAlmostEqual(oriented[:, 0].max(), 0.0, places=6)
        self.assertLess(np.ptp(oriented[:, 1]), np.ptp(oriented[:, 2]))  # thinner along y
        np.testing.assert_allclose(shape_descriptor(oriented)[[0, 5, 6]], [22.0, 6.0, 8.0], atol=0.1)
        self.assertGreater(signed_volume(oriented, faces), 0.0)  # not turned inside out
        upside_down = flipped * np.array([1.0, -1.0, -1.0])  # standing on its neck
        self.assertGreater(signed_volume(orient_scan(upside_down), faces), 0.0)
        np.testing.assert_allclose(shape_descriptor(orient_scan(upside_down)), shape_descriptor(oriented), atol=0.05)


class BottleSetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bottles = load_bottle_set(BOTTLE_SET)
        cls.reference = build_reference("ketchup")

    def test_splits_and_families(self) -> None:
        bottles = self.bottles
        self.assertEqual(len(bottle_ids(bottles, "train")), 60)
        self.assertEqual(len(bottle_ids(bottles, "validation")), 12)
        test = bottle_ids(bottles, "test")
        self.assertIn(KETCHUP_ID, test)
        self.assertTrue({"ycb_mustard_bottle", "ycb_bleach_cleanser", "ycb_windex_bottle"} <= set(test))
        for spec in bottles.values():
            self.assertEqual(len(spec.descriptor), DESCRIPTOR_SIZE)
            height, widths, depths = spec.descriptor[0], spec.descriptor[1::2], spec.descriptor[2::2]
            self.assertTrue(14.0 <= height <= 28.0, spec.id)
            self.assertTrue(max(max(widths), max(depths)) <= 10.5, spec.id)

    def test_every_bottle_stands_where_the_ketchup_stood(self) -> None:
        reference = self.reference
        person = object_vertices(reference.object_config) @ reference.poses[0][:3, :3].T + reference.poses[0][:3, 3]
        low = person[:, 2] <= person[:, 2].min() + 0.005
        base_centre = person[low].mean(axis=0)
        for bottle_id in ("round_00", "oval_20", "square_10", "scaled_ketchup_05", "ycb_bleach_cleanser"):
            config = object_config(self.bottles[bottle_id], reference.object_config)
            pose = rest_pose(config, reference.poses[0], reference.object_config)
            world = object_vertices(config) @ pose[:3, :3].T + pose[:3, 3]
            self.assertAlmostEqual(world[:, 2].min(), person[:, 2].min(), places=9, msg=bottle_id)  # on the block top
            bottom = world[world[:, 2] <= world[:, 2].min() + 0.005]
            np.testing.assert_allclose(bottom.mean(axis=0)[:2], base_centre[:2], atol=1e-6, err_msg=bottle_id)
            if not bottle_id.startswith("scaled_ketchup"):
                np.testing.assert_allclose(pose[:3, 0], [0.0, 0.0, 1.0], atol=1e-9)  # standing upright
        # The ketchup itself stands exactly as recorded.
        ketchup = object_config(self.bottles[KETCHUP_ID], reference.object_config)
        np.testing.assert_allclose(rest_pose(ketchup, reference.poses[0], reference.object_config), reference.poses[0], atol=1e-9)

    def test_the_persons_motion_carries_over_rigidly(self) -> None:
        reference = self.reference
        config = object_config(self.bottles["oval_04"], reference.object_config)
        pose = rest_pose(config, reference.poses[0], reference.object_config)
        moved = reference.for_object(config, pose)
        np.testing.assert_allclose(moved.poses[0], pose, atol=1e-9)
        for frame in (60, 175, 400):
            turn = reference.poses[frame, :3, :3] @ reference.poses[0, :3, :3].T
            np.testing.assert_allclose(moved.poses[frame, :3, :3] @ moved.poses[0, :3, :3].T, turn, atol=1e-9)
        self.assertIs(moved.held, reference.held)
        self.assertEqual(moved.carry_segments, reference.carry_segments)


class BottleEnvironmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload, cls.skills = load_chain(BOTTLE_CHAIN)
        cls.env = ArcticSequenceEnv(skill_config(cls.payload, cls.skills[0]))
        cls.second = ArcticSequenceEnv(skill_config(cls.payload, cls.skills[1]), scene=cls.env.scene)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.second.close()
        cls.env.close()

    def test_seeds_draw_from_their_split(self) -> None:
        env, bottles = self.env, load_bottle_set(BOTTLE_SET)
        drawn = {}
        for seed in (3, 4, 61, 62, 85, 86):
            _, info = env.reset(seed=seed)
            drawn[seed] = info["conditions"]["bottle"]
            self.assertEqual(env.scene.bottle_id, None if drawn[seed] == KETCHUP_ID else drawn[seed])
        self.assertEqual({bottles[drawn[s]].split for s in (3, 4)}, {"train"})
        self.assertEqual({bottles[drawn[s]].split for s in (61, 62)}, {"validation"})
        self.assertEqual({bottles[drawn[s]].split for s in (85, 86)}, {"test"})
        _, info = env.reset(seed=61)
        self.assertEqual(info["conditions"]["bottle"], drawn[61])  # the same seed, the same bottle
        _, info = env.reset(seed=3, options={"bottle": "square_02"})
        self.assertEqual((info["conditions"]["bottle"], info["conditions"]["bottle_family"]), ("square_02", "square"))

    def test_observation_ends_with_the_shape(self) -> None:
        env = self.env
        observation, _ = env.reset(seed=3, options={"bottle": "round_07"})
        self.assertEqual(observation.shape, env.observation_space.shape)
        np.testing.assert_allclose(
            observation[-DESCRIPTOR_SIZE:], np.asarray(load_bottle_set(BOTTLE_SET)["round_07"].descriptor) / 10.0, atol=1e-3
        )

    def test_snapshot_restores_exactly_after_the_scene_switched_bottle(self) -> None:
        env = self.env
        env.reset(seed=5, options={"bottle": "oval_02"})
        action = np.full(env.action_size, 0.1)
        for _ in range(8):
            env.step(action)
        state = env.get_state()
        self.assertEqual(state["bottle"], "oval_02")
        continued = [env.step(action)[0] for _ in range(5)]
        env.reset(seed=6, options={"bottle": "square_01"})  # the shared scene now holds another bottle
        self.second.reset(seed=1)  # and the other skill's environment has used it
        env.reset(options={"state": state})
        self.assertEqual(env.scene.bottle_id, "oval_02")
        replayed = [env.step(action)[0] for _ in range(5)]
        np.testing.assert_array_equal(np.asarray(replayed), np.asarray(continued))

    def test_next_skill_continues_on_the_same_bottle(self) -> None:
        env, second = self.env, self.second
        env.reset(seed=7, options={"bottle": "round_03"})
        for _ in range(3):
            env.step(np.zeros(env.action_size))
        state = env.get_state()
        env.reset(seed=8, options={"bottle": "oval_05"})
        _, info = second.reset(options={"state": state})
        self.assertEqual((second.scene.bottle_id, info["conditions"]["bottle"]), ("round_03", "round_03"))
        np.testing.assert_allclose(second.reference.poses[0], second.scene.config.rest_pose, atol=1e-9)

    def test_in_hand_reward_is_positive_and_only_for_a_followed_carry(self) -> None:
        self.assertEqual(SequenceRewardWeights().in_hand, 0.0)
        env = self.env
        env.reset(seed=9, options={"bottle": "round_01"})
        values = []
        while True:
            _, _, done, _, info = env.step(np.zeros(env.action_size))
            terms = info["reward_terms"]
            values.append(terms["in_hand"])
            self.assertGreaterEqual(terms["in_hand"], 0.0)
            self.assertLessEqual(terms["in_hand"], 1.0 + 1e-9)
            if not (info["carrying"] and info["following"]):
                self.assertEqual(terms["in_hand"], 0.0)
            if done:
                break
        self.assertIn("in_hand", info["reward_terms"])

    def test_ketchup_in_the_set_is_the_ketchup_chain(self) -> None:
        """The bottle-set ketchup (no shape input) behaves exactly as the ketchup chain's environment."""
        payload, skills = load_chain("configs/arctic_chain_sac.yaml")
        plain = ArcticSequenceEnv(skill_config(payload, skills[0]))
        with_set = ArcticSequenceEnv(skill_config(payload, skills[0], bottles=str(BOTTLE_SET), bottle_id=KETCHUP_ID))
        try:
            first, _ = plain.reset(seed=12)
            second, info = with_set.reset(seed=12)
            self.assertEqual(info["conditions"]["bottle"], KETCHUP_ID)
            np.testing.assert_array_equal(first, second)
            action = np.linspace(-0.3, 0.3, plain.action_size)
            for _ in range(6):
                a, ra, *_ = plain.step(action)
                b, rb, *_ = with_set.step(action)
                np.testing.assert_array_equal(a, b)
                self.assertEqual(ra, rb)
        finally:
            with_set.close()
            plain.close()

    def test_legacy_defaults(self) -> None:
        config = ArcticSequenceConfig()
        self.assertEqual((config.bottles, config.bottle_id, config.observe_shape), (None, None, False))
        with self.assertRaises(ValueError):
            ArcticSequenceConfig(bottle_id="round_00")
        with self.assertRaises(ValueError):
            ArcticSequenceConfig(bottles=str(BOTTLE_SET), bottle_split_seeds={"holdout": [1, 2]})


class BottleChainTest(unittest.TestCase):
    def test_chain_episodes_keyed_by_bottle(self) -> None:
        payload, skills = load_chain(BOTTLE_CHAIN)
        results = run_chains(payload, skills[:1], [None], [81], workers=1, keep_states=False,
                             bottles=["round_18", "ycb_mustard_bottle"])
        self.assertEqual(set(results), {("round_18", 81), ("ycb_mustard_bottle", 81)})
        for (bottle, _), result in results.items():
            self.assertEqual(result.skills[0]["condition_bottle"], bottle)


if __name__ == "__main__":
    unittest.main()
