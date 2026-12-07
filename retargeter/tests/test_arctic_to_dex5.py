from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from retargeter.arctic_to_dex5 import (
    PROFILES,
    RetargetSettings,
    _kabsch,
    add_wrist,
    load_saved,
    load_sequence,
    retarget_hand,
    save,
    summarize,
)
from retargeter.dex5_hand import PASSIVE_RATIO, TIP_KEYPOINTS, Dex5Hand, finger_samples
from retargeter.h2_wrist import H2WristKinematics, h2_wrist_model


SAMPLE = Path(__file__).resolve().parents[1] / "data" / "ketchup_grab_01.npz"
# Worst fingertip per frame, median, precision profile (old palm-fit retargeter: 24-31 mm).
TIP_LIMIT_MM = 10.0


def _rotation(rng: np.random.Generator) -> np.ndarray:
    left, _, right = np.linalg.svd(rng.normal(size=(3, 3)))
    return left @ np.diag([1.0, 1.0, np.sign(np.linalg.det(left @ right))]) @ right


class Dex5HandTests(unittest.TestCase):
    def test_velocity_and_effort_limits_from_the_unitree_urdf(self) -> None:
        right, left = Dex5Hand("right"), Dex5Hand("left")
        # The right URDF leaves the ring and little spread velocity at 0; the left one has them.
        np.testing.assert_allclose(right.command_velocity, left.command_velocity, atol=1e-4)
        np.testing.assert_allclose(right.command_velocity[[4, 7, 10, 13]], 0.76794, atol=1e-5)
        np.testing.assert_allclose(right.command_velocity[:4], 4.18)
        np.testing.assert_allclose(right.command_velocity[[5, 8, 11, 14]], 3.1416, atol=1e-4)
        np.testing.assert_allclose(right.command_velocity[[6, 9, 12, 15]], 3.3685, atol=1e-4)
        np.testing.assert_allclose(right.effort, 0.93)
        self.assertTrue(np.all(right.velocity > 0))

    def test_finger_width_and_mesh_overlap_check(self) -> None:
        for side in ("right", "left"):
            hand = Dex5Hand(side)
            self.assertAlmostEqual(hand.finger_radius, 0.0082, delta=0.0005)
            open_hand, deepest = hand.self_overlap(np.zeros((1, 16)))
            self.assertFalse(open_hand[0])
            self.assertEqual(deepest, 0.0)
            squeezed = np.zeros(16)
            squeezed[4], squeezed[7] = 0.38, -0.38  # index and middle spread towards each other
            overlapping, deepest = hand.self_overlap(squeezed[None])
            self.assertTrue(overlapping[0])
            self.assertGreater(deepest, 0.01)

    def test_finger_samples_follow_the_fingers(self) -> None:
        import torch

        hand = Dex5Hand("right")
        points = hand.keypoints(torch.full((2, 16), 0.4, dtype=torch.float64))
        samples = finger_samples(points)
        self.assertEqual(tuple(samples.shape), (2, 4, 13, 3))
        for finger, base in enumerate((5, 9, 13, 17)):
            np.testing.assert_allclose(samples[:, finger, 0].numpy(), points[:, base].numpy())
            np.testing.assert_allclose(samples[:, finger, -1].numpy(), points[:, base + 3].numpy())

    def test_both_hands_have_sixteen_commands_and_coupled_distal_joints(self) -> None:
        for side in ("right", "left"):
            hand = Dex5Hand(side)
            self.assertEqual(len(hand.joint_names), 20)
            self.assertEqual(len(hand.command_joint_names), 16)
            q_ref = np.full(16, 0.6)
            qpos = hand.full_qpos(q_ref).numpy()
            for passive, active in hand.passive_pairs:
                self.assertAlmostEqual(qpos[passive], PASSIVE_RATIO * qpos[active], places=9)

    def test_keypoints_of_the_open_hand(self) -> None:
        hand = Dex5Hand("right")
        points = hand.keypoints(np.zeros(16))
        self.assertEqual(points.shape, (21, 3))
        # Fingers point along +y: every fingertip lies beyond its knuckle.
        for tip in TIP_KEYPOINTS[1:]:
            self.assertGreater(points[tip, 1] - points[tip - 3, 1], 0.08)
        # The wrist point is wrist_distance behind the knuckle row.
        self.assertAlmostEqual(points[[5, 9, 13, 17], 1].mean() - points[0, 1], hand.wrist_distance, places=9)

    def test_open_left_hand_mirrors_the_right(self) -> None:
        # Only at q = 0: the left URDF's thumb and spread joints have mirrored limits.
        right = Dex5Hand("right").keypoints(np.zeros(16))
        left = Dex5Hand("left").keypoints(np.zeros(16))
        np.testing.assert_allclose(left[:, [0, 1]], right[:, [0, 1]], atol=2e-3)
        np.testing.assert_allclose(left[:, 2], -right[:, 2], atol=2e-3)

    def test_batched_keypoints_match_single_frames(self) -> None:
        hand = Dex5Hand("left")
        rng = np.random.default_rng(1)
        q = rng.uniform(hand.command_lower, hand.command_upper, size=(4, 16))
        batch = hand.keypoints(q)
        for frame in range(4):
            np.testing.assert_allclose(batch[frame], hand.keypoints(q[frame]), atol=1e-12)


class RetargetingTests(unittest.TestCase):
    def test_kabsch_recovers_a_rigid_motion(self) -> None:
        rng = np.random.default_rng(2)
        source = rng.normal(size=(6, 3))
        rotation, translation = _rotation(rng), rng.normal(size=3)
        found_rotation, found_translation = _kabsch(source, source @ rotation.T + translation)
        np.testing.assert_allclose(found_rotation, rotation, atol=1e-9)
        np.testing.assert_allclose(found_translation, translation, atol=1e-9)

    def test_recovers_a_robot_motion_used_as_the_human(self) -> None:
        # The "person" is the Dex5 itself, moving and closing its fingers:
        # every keypoint is reachable, so the fingertips must come back exactly.
        hand = Dex5Hand("right")
        frames = 30
        phase = np.linspace(0.0, 1.0, frames)[:, None]
        q = hand.clamp(
            __import__("torch").as_tensor(0.2 + 0.8 * phase * np.ones((frames, 16)))
        ).numpy()
        q[:, [4, 7, 10, 13]] = 0.0
        rotation = _rotation(np.random.default_rng(3))
        human = hand.keypoints(q) @ rotation.T + np.array([0.1, -0.2, 1.0]) + 0.05 * phase[:, None]
        result = retarget_hand(human, Dex5Hand("right"), RetargetSettings(iterations=400))
        error = result.keypoint_error
        self.assertLess(float(np.median(error[:, list(TIP_KEYPOINTS)])), 0.002)
        self.assertTrue(np.all(result.q_ref >= hand.command_lower - 1e-9))
        self.assertTrue(np.all(result.q_ref <= hand.command_upper + 1e-9))
        np.testing.assert_allclose(np.linalg.det(result.base_pose[:, :3, :3]), 1.0, atol=1e-9)

    def test_rejects_other_formats(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.npz"
            np.savez(path, right_pose_local=np.zeros((3, 21, 3)))
            with self.assertRaises(ValueError):
                load_sequence(path)
            keypoints = np.zeros((3, 21, 3))
            keypoints[1, 4] = np.nan
            np.savez(path, right_gt_world=keypoints, left_gt_world=np.zeros((3, 21, 3)))
            with self.assertRaises(ValueError):
                load_sequence(path)


@unittest.skipUnless(SAMPLE.is_file(), "data/ketchup_grab_01.npz is missing")
class SampleSequenceTests(unittest.TestCase):
    def test_fingertips_land_on_the_persons(self) -> None:
        sequence = load_sequence(SAMPLE)
        results = {}
        for side in ("right", "left"):
            result = retarget_hand(sequence[side][40:100], Dex5Hand(side), RetargetSettings())
            add_wrist(result)
            summary = summarize(result)
            # The old palm-fit retargeter missed the worst fingertip by 24-31 mm (median).
            self.assertLess(summary["worst_tip_mm_median"], TIP_LIMIT_MM)
            # No command faster than the URDF allows; fingers do not pass through each other.
            self.assertEqual(summary["over_speed_frames"], 0)
            self.assertLessEqual(summary["finger_overlap_frames"], 1)
            # The H2 wrist carries the hand exactly, within its limits.
            kinematics = H2WristKinematics(h2_wrist_model(side))
            self.assertEqual(result.q_wrist.shape, (60, 3))
            self.assertTrue(np.all(result.q_wrist >= kinematics.lower) and np.all(result.q_wrist <= kinematics.upper))
            rebuilt = np.stack([f @ kinematics.hand_transform(q) for f, q in zip(result.forearm_pose, result.q_wrist)])
            np.testing.assert_allclose(rebuilt, result.base_pose, atol=1e-9)
            results[side] = result
        with tempfile.TemporaryDirectory() as directory:
            save(results, Path(directory), SAMPLE, RetargetSettings())
            sliced = {side: keypoints[40:100] for side, keypoints in sequence.items()}
            loaded = load_saved(Path(directory), sliced)
            np.testing.assert_allclose(loaded["left"].robot_keypoints, results["left"].robot_keypoints)
            for name in ("q_ref_sequence", "robot_base_pose", "q_wrist_ref_sequence", "forearm_pose", "keypoint_error"):
                self.assertTrue((Path(directory) / "right" / f"{name}.npy").is_file())

    def test_power_profile_keeps_the_palm_like_the_persons(self) -> None:
        human = load_sequence(SAMPLE)["right"][40:100]
        summaries = {}
        for name in ("precision", "power"):
            result = retarget_hand(human, Dex5Hand("right"), PROFILES[name])
            summaries[name] = summarize(result, check_meshes=False)
        self.assertLess(summaries["power"]["palm_angle_deg_median"], 4.0)
        self.assertLess(summaries["power"]["palm_angle_deg_median"], summaries["precision"]["palm_angle_deg_median"])
        self.assertLess(summaries["power"]["knuckle_offset_mm_median"], summaries["precision"]["knuckle_offset_mm_median"])
        self.assertLess(summaries["precision"]["worst_tip_mm_median"], summaries["power"]["worst_tip_mm_median"])


if __name__ == "__main__":
    unittest.main()
