"""Many demonstrations: the demo set (simulation/demos.py), video hands (from_video/) and the sequence
environment's demo mode (one segment of one person's recording per episode)."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from environment.arctic_sequence_env import ArcticSequenceConfig, ArcticSequenceEnv
from from_video.clean import fill_gaps, reliable_window
from from_video.world import cam_to_world, world_to_cam
from rl.chain import build_envs, close_envs, load_chain, save_bank, skill_config
from rl.residual_rl_utils import PROJECT_ROOT, load_yaml_config
from rl.train_general import DEFAULT_CONFIG, chosen_run, side_payload
from rl.train_grasp import config_from_mapping, warm_start_source
from simulation.arctic_reference import build_reference
from simulation.demos import (
    DEMO_SET,
    SegmentRules,
    chain_windows,
    demo_reference,
    find_segments,
    load_demo_set,
    write_clip,
)

S01 = "s01_ketchup_grab_01"
S05 = "s05_ketchup_grab_01"
S10 = "s10_ketchup_grab_01"
SEQUENCE = PROJECT_ROOT / "data" / "ketchup_grab_01.npz"
V2_CHAIN = "configs/bottle_chain_v2_sac.yaml"
V2_SKILLS = {
    "right": PROJECT_ROOT / "output" / "bottle_chain_v2" / "skill_1_first_carry",
    "left": PROJECT_ROOT / "output" / "bottle_chain_v2" / "skill_2_left_pickup",
}


class SegmentRulesTest(unittest.TestCase):
    def test_s01_gives_the_chain_windows(self) -> None:
        """The rules find v2's hand-picked skills: the right hand's first carry (31-96) and the
        left hand's pickup before the right joins (96-150)."""
        segments = find_segments(build_reference("ketchup"), SegmentRules())
        found = [(s.side, s.kind, s.start, s.end) for s in segments]
        self.assertIn(("right", "carry", 31, 96), found)
        self.assertIn(("left", "pickup", 96, 150), found)
        for segment in segments:
            self.assertLess(segment.start, segment.end)
        for before, after in zip(segments, segments[1:]):
            self.assertLessEqual(before.end, after.start)  # windows never overlap


@unittest.skipUnless(SEQUENCE.is_file(), "needs data/ketchup_grab_01.npz")
class WorldTransformTest(unittest.TestCase):
    def test_camera_keypoints_go_to_the_world(self) -> None:
        with np.load(SEQUENCE) as archive:
            for side in ("right", "left"):
                cam, world = archive[f"{side}_gt_cam"], archive[f"{side}_gt_world"]
                rotation, translation = archive["cam_R"], archive["cam_T"]
                moved = cam_to_world(cam, rotation, translation)
                finite = np.isfinite(world).all(axis=(1, 2)) & np.isfinite(cam).all(axis=(1, 2))
                self.assertGreater(finite.mean(), 0.9)
                np.testing.assert_allclose(moved[finite], world[finite], atol=1e-5)  # 0.01 mm
                np.testing.assert_allclose(world_to_cam(moved, rotation, translation)[finite], cam[finite], atol=1e-5)

    def test_one_pose_broadcasts(self) -> None:
        rng = np.random.default_rng(0)
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        translation = rng.normal(size=3)
        points = rng.normal(size=(4, 21, 3))
        per_frame = cam_to_world(points, np.repeat(rotation[None], 4, axis=0), np.repeat(translation[None], 4, axis=0))
        np.testing.assert_allclose(cam_to_world(points, rotation, translation), per_frame)
        c2w = cam_to_world(points, rotation, translation, mode="c2w")
        np.testing.assert_allclose(world_to_cam(c2w, rotation, translation, mode="c2w"), points, atol=1e-12)


class GapFillTest(unittest.TestCase):
    def test_short_gaps_are_filled_long_ones_marked(self) -> None:
        frames = 40
        points = np.repeat(np.arange(frames, dtype=float)[:, None, None], 21, axis=1).repeat(3, axis=2)
        points[0:2] = np.nan  # before the first detection: held, unreliable
        points[10:13] = np.nan  # short: interpolated, reliable
        points[20:28] = np.nan  # long: interpolated, unreliable
        valid = np.ones(frames, dtype=bool)
        valid[35] = False  # the estimate's own mask also counts
        filled, reliable, report = fill_gaps(points, valid, max_gap=5)
        self.assertTrue(np.isfinite(filled).all())
        np.testing.assert_allclose(filled[10:13, 0, 0], [10, 11, 12])
        np.testing.assert_allclose(filled[20:28, 0, 0], np.arange(20, 28))
        np.testing.assert_allclose(filled[0:2, 0, 0], [2, 2])
        self.assertTrue(reliable[10:13].all() and reliable[35])
        self.assertFalse(reliable[0:2].any() or reliable[20:28].any())
        self.assertEqual((report.detected, report.interpolated, report.unreliable), (frames - 13 - 1, 4, 10))
        self.assertTrue(reliable_window(reliable, 3, 19))
        self.assertFalse(reliable_window(reliable, 15, 25))

    def test_never_detected(self) -> None:
        with self.assertRaises(ValueError):
            fill_gaps(np.full((5, 21, 3), np.nan))


@unittest.skipUnless((PROJECT_ROOT / DEMO_SET).is_file(), "needs the demo set: python -m simulation.demos build")
class DemoEnvironmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.demos = load_demo_set()
        cls.payload = load_yaml_config(DEFAULT_CONFIG)
        cls.config = config_from_mapping("sequence", side_payload(cls.payload, "right")["environment"])
        cls.env = ArcticSequenceEnv(cls.config)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.env.close()

    def test_s01_is_in_the_set(self) -> None:
        demo = self.demos[S01]
        self.assertEqual((demo.subject, demo.split), ("s01", "train"))
        windows = [(s.side, s.kind, s.start, s.end) for s in demo.segments]
        self.assertIn(("right", "carry", 31, 96), windows)
        self.assertEqual(set(demo.sources), {"exact", "estimated"})

    def test_seeds_draw_from_their_split(self) -> None:
        env = self.env
        splits = {demo.split for demo in self.demos.values()}
        expected = {3: "train", 4: "train", 61: "validation", 85: "test"}
        drawn = {}
        for seed, split in expected.items():
            if split not in splits or not env._demo_choices(split):
                continue
            _, info = env.reset(seed=seed)
            conditions = info["conditions"]
            drawn[seed] = (conditions["demo"], conditions["segment"], conditions["hand_source"], conditions["bottle"])
            self.assertEqual(self.demos[conditions["demo"]].split, split)
            segment = self.demos[conditions["demo"]].segments[conditions["segment"]]
            self.assertEqual(segment.side, "right")
            self.assertEqual((env.start_frame, env.end_frame), (segment.start, segment.end))
            if conditions["hand_source"] == "estimated":
                self.assertTrue(segment.estimated)
        for seed, values in drawn.items():  # the same seed, the same episode
            _, info = env.reset(seed=seed)
            conditions = info["conditions"]
            self.assertEqual((conditions["demo"], conditions["segment"], conditions["hand_source"], conditions["bottle"]), values)

    def test_snapshot_restores_exactly_after_switching_recording(self) -> None:
        env = self.env
        choices = env._demo_choices("train")
        others = [choice for choice in choices if choice[0] != S01]
        if not others:
            self.skipTest("needs a second training recording")
        env.reset(seed=5, options={"demo": S01, "segment": 0, "hand_source": "estimated", "bottle": "oval_02"})
        action = np.full(env.action_size, 0.1)
        for _ in range(6):
            env.step(action)
        state = env.get_state()
        self.assertEqual(state["demo"], (S01, 0, "estimated"))
        continued = [env.step(action)[0] for _ in range(5)]
        demo_id, index = others[0]
        env.reset(seed=6, options={"demo": demo_id, "segment": index, "hand_source": "exact", "bottle": "square_01"})
        env.step(action)
        env.reset(options={"state": state})
        self.assertEqual(env._demo, (S01, 0, "estimated"))
        self.assertEqual(env.scene.bottle_id, "oval_02")
        replayed = [env.step(action)[0] for _ in range(5)]
        np.testing.assert_array_equal(np.asarray(replayed), np.asarray(continued))

    def test_s01_exact_is_the_v2_first_carry(self) -> None:
        """Demo mode fixed on s01's first right carry with the exact hands plays exactly v2's skill 1."""
        payload, skills = load_chain(V2_CHAIN)
        legacy = ArcticSequenceEnv(skill_config(payload, skills[0]))
        demo = ArcticSequenceEnv(skill_config(
            payload, skills[0], demos=str(DEMO_SET), demo_id=S01, segment=0, hand_source="exact"
        ))
        try:
            first, _ = legacy.reset(seed=12, options={"bottle": "round_04"})
            second, info = demo.reset(seed=12, options={"bottle": "round_04"})
            self.assertEqual((info["conditions"]["demo"], info["conditions"]["hand_source"]), (S01, "exact"))
            np.testing.assert_array_equal(first, second)
            action = np.linspace(-0.3, 0.3, legacy.action_size)
            for _ in range(8):
                a, ra, *_ = legacy.step(action)
                b, rb, *_ = demo.step(action)
                np.testing.assert_array_equal(a, b)
                self.assertEqual(ra, rb)
        finally:
            demo.close()
            legacy.close()

    def test_v2_policies_warm_start_the_general_ones(self) -> None:
        for side, folder in V2_SKILLS.items():
            if not (folder / "done.json").is_file():
                self.skipTest(f"needs {folder}")
            config = config_from_mapping("sequence", side_payload(self.payload, side)["environment"])
            model, normalizer = warm_start_source(str(chosen_run(folder)), "sequence", config)
            self.assertTrue(model.is_file() and normalizer.is_file())
            self.assertEqual(side_payload(self.payload, side)["sac"]["init_from"], Path(
                chosen_run(folder)).relative_to(PROJECT_ROOT).as_posix())


@unittest.skipUnless((PROJECT_ROOT / DEMO_SET).is_file(), "needs the demo set: python -m simulation.demos build")
class ClipChainTest(unittest.TestCase):
    """A clip as a chain of one-hand skills: its windows (chain_windows), its config (write_clip) and the
    state banks that carry each skill's end states into the next one's window."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.demos = load_demo_set()

    def reference(self, demo_id: str):
        if demo_id not in self.demos:
            self.skipTest(f"needs {demo_id} in the demo set")
        return demo_reference(self.demos[demo_id])

    def test_windows_follow_one_another_and_change_hands_at_handovers(self) -> None:
        reference = self.reference(S05)
        windows = chain_windows(reference, span=(269, 676))
        self.assertEqual([(w.side, w.kind) for w in windows], [
            ("left", "pickup"), ("right", "receive"), ("left", "receive"), ("right", "receive"), ("left", "receive"),
        ])
        self.assertTrue(reference.resting[windows[0].start])
        for before, after in zip(windows, windows[1:]):
            self.assertEqual(before.end, after.start)  # a chain: each starts where the previous ends
            self.assertNotEqual(before.side, after.side)
            boundary = after.start  # the giver holds just before the handover, the receiver just after
            self.assertTrue(reference.held[before.side][boundary - 10 : boundary + 1].any())
            self.assertTrue(reference.held[after.side][boundary : boundary + 11].any())
        self.assertGreaterEqual(windows[0].tilt, 170)  # one hand turns it upside down
        self.assertTrue(reference.resting[windows[-1].end])  # and the last one puts it down

    def test_put_downs_split_carries(self) -> None:
        """s01 frames 26-244: v2's first carry (31-96), then the left hand's carry with a turn."""
        windows = chain_windows(self.reference(S01), span=(26, 244))
        self.assertEqual([(w.side, w.kind, w.start, w.end) for w in windows], [
            ("right", "carry", 31, 96), ("left", "carry", 96, 244),
        ])
        self.assertGreater(windows[1].tilt, 150)

    def test_two_hand_holds_and_spans_starting_mid_carry_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "568-621"):  # both hands for 54 frames
            chain_windows(self.reference(S10), span=(500, 640))
        with self.assertRaisesRegex(ValueError, "at rest"):
            chain_windows(self.reference(S05), span=(110, 280))

    def test_the_next_skill_continues_the_previous_ones_end_state(self) -> None:
        """A clip skill's state bank (demo mode with demo_id and segment) continues a state of the
        previous skill's window in its own window, exactly as the state itself."""
        demo = self.demos.get(S10)
        if demo is None or not all((folder / "done.json").is_file() for folder in V2_SKILLS.values()):
            self.skipTest("needs s10 in the demo set and the v2 skills")
        windows = chain_windows(demo_reference(demo), span=(33, 280))
        with tempfile.TemporaryDirectory() as folder:
            _, config_path = write_clip(demo, windows, Path(folder), "exact", span=(33, 280))
            payload, skills = load_chain(config_path)
            self.assertEqual([(s.segment, s.sides, s.start) for s in skills], [
                (0, ("right",), 33), (1, ("left",), 112), (2, ("right",), 178),
            ])
            self.assertTrue(all(s.init_from and s.init_from.startswith("output/bottle_chain_v2/") for s in skills))
            bank = Path(folder) / "bank.pkl"
            envs = build_envs(payload, skills[:2])
            # (built before the scene takes another bottle; the bank is read at the first reset)
            banked = ArcticSequenceEnv(skill_config(payload, skills[1], str(bank)), scene=envs[0].scene)
            try:
                first, second = envs
                first.reset(seed=7, options={"bottle": "round_04"})
                for _ in range(10):
                    first.step(np.zeros(first.action_size))
                state = first.get_state()
                self.assertEqual(state["demo"], (S10, 0, "exact"))
                save_bank(bank, [state], {70: state}, {})
                try:
                    action = np.linspace(-0.2, 0.2, second.action_size)
                    observation, info = second.reset(options={"state": state})
                    self.assertEqual((second._demo, second.start_frame, second.end_frame), ((S10, 1, "exact"), 112, 178))
                    self.assertEqual(info["conditions"]["segment_kind"], "receive")
                    expected = [observation] + [second.step(action)[0] for _ in range(5)]
                    observation, _ = banked.reset(seed=70)
                    self.assertEqual(banked._demo, (S10, 1, "exact"))
                    replayed = [observation] + [banked.step(action)[0] for _ in range(5)]
                    np.testing.assert_array_equal(np.asarray(replayed), np.asarray(expected))
                finally:
                    banked.close()
            finally:
                close_envs(envs)


class DemoConfigTest(unittest.TestCase):
    def test_legacy_defaults_and_checks(self) -> None:
        config = ArcticSequenceConfig()
        self.assertEqual((config.demos, config.demo_id, config.hand_sources), (None, None, None))
        with self.assertRaises(ValueError):
            ArcticSequenceConfig(demo_id=S01)  # needs a demo set
        with self.assertRaises(ValueError):
            ArcticSequenceConfig(demos=str(DEMO_SET))  # two active hands
        with self.assertRaises(ValueError):
            ArcticSequenceConfig(demos=str(DEMO_SET), active_sides=("right",), segment=0)  # segment needs demo_id
        with self.assertRaises(ValueError):
            ArcticSequenceConfig(demos=str(DEMO_SET), active_sides=("right",), hand_sources={"video": 1.0})
        replace(ArcticSequenceConfig(demos=str(DEMO_SET), active_sides=("right",)), hand_source="estimated")
        with self.assertRaises(ValueError):  # a state bank needs one recording's segment (a clip's skill)
            ArcticSequenceConfig(demos=str(DEMO_SET), active_sides=("right",), start_states="bank.pkl")
        ArcticSequenceConfig(demos=str(DEMO_SET), active_sides=("right",), demo_id=S01, segment=0, start_states="bank.pkl")


if __name__ == "__main__":
    unittest.main()
