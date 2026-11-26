from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from retargeter.dex5_retargeting import Dex5Retargeter
from retargeter.keypoints_to_dex5 import (
    KEYPOINT_PALM_IDS,
    KEYPOINT_TIP_IDS,
    default_urdf,
    hand_state_from_keypoints,
    load_hand_pose_sequence,
    retarget_keypoint_sequence,
    save_result,
    smooth_keypoints,
)


def _keypoints_from_robot(retargeter: Dex5Retargeter, q_ref: np.ndarray, human_size: float = 0.9) -> np.ndarray:
    """21 keypoints whose palm and fingertip points are a resized copy of the robot hand."""
    kinematics = retargeter.kinematics
    keypoints = np.zeros((21, 3), dtype=np.float32)
    for finger, index in KEYPOINT_PALM_IDS.items():
        keypoints[index] = human_size * kinematics.palm_landmarks[finger]
    tips = kinematics.fingertip_positions(q_ref)
    for finger, index in KEYPOINT_TIP_IDS.items():
        keypoints[index] = human_size * tips[finger].numpy()
    return keypoints


class KeypointsToDex5Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.retargeter = Dex5Retargeter(default_urdf("right"))
        start = np.array(
            [0.2, 0.9, 0.4, 0.4, 0.0, 0.5, 0.5, 0.0, 0.5, 0.5, 0.0, 0.5, 0.5, 0.0, 0.5, 0.5], dtype=np.float32
        )
        end = np.array(
            [0.3, 1.1, 0.6, 0.6, 0.1, 0.9, 0.8, 0.0, 0.9, 0.8, -0.1, 0.9, 0.8, 0.1, 0.9, 0.8], dtype=np.float32
        )
        self.q_true = np.stack([start + (end - start) * alpha for alpha in np.linspace(0.0, 1.0, 8)])
        self.poses = np.stack([_keypoints_from_robot(self.retargeter, q_ref) for q_ref in self.q_true])

    def test_single_frame_state_uses_palm_and_tip_keypoints(self) -> None:
        state = hand_state_from_keypoints(self.poses[0], "right")
        result = self.retargeter.retarget(state)
        self.assertAlmostEqual(result.scale, 1.0 / 0.9, places=3)
        self.assertLess(result.alignment_rmse, 1e-5)
        self.assertLess(max(result.tip_errors.values()), 2e-3)
        with self.assertRaises(ValueError):
            hand_state_from_keypoints(np.full((21, 3), np.nan), "right")

    def test_sequence_fills_missing_frames_and_tracks_targets(self) -> None:
        poses = self.poses.copy()
        valid = np.ones(len(poses), dtype=bool)
        valid[3:5] = False
        poses[3:5] = np.nan
        result = retarget_keypoint_sequence(
            poses, valid, self.retargeter, steps=250, warm_steps=120, smooth_weight=1e-3, filter_window=1
        )
        self.assertEqual(result.q_ref.shape, (8, 16))
        self.assertTrue(np.all(np.isfinite(result.q_ref)))
        np.testing.assert_array_equal(result.valid, valid)
        self.assertLess(np.nanmax(result.tip_errors), 3e-3)
        # Missing frames lie on the line between their detected neighbours.
        np.testing.assert_allclose(
            result.q_ref[3], result.q_ref[2] + (result.q_ref[5] - result.q_ref[2]) / 3.0, atol=1e-5
        )
        dropped = retarget_keypoint_sequence(
            poses, valid, self.retargeter, steps=60, warm_steps=20, filter_window=1, missing="drop"
        )
        self.assertEqual(dropped.q_ref.shape, (6, 16))
        np.testing.assert_array_equal(dropped.source_frames, [0, 1, 2, 5, 6, 7])

    def test_smoothing_ignores_missing_frames(self) -> None:
        poses = self.poses.copy()
        valid = np.ones(len(poses), dtype=bool)
        valid[4] = False
        poses[4] = np.nan
        smoothed = smooth_keypoints(poses, valid, 3)
        self.assertTrue(np.all(np.isfinite(smoothed[valid])))
        np.testing.assert_allclose(smoothed[3], (poses[2] + poses[3]) / 2.0, atol=1e-7)

    def test_saved_sequence_loads_back(self) -> None:
        result = retarget_keypoint_sequence(self.poses[:2], None, self.retargeter, steps=30, warm_steps=10)
        with tempfile.TemporaryDirectory() as directory:
            path = save_result(result, Path(directory))
            self.assertEqual(np.load(path).shape, (2, 16))
            self.assertEqual(np.load(path.with_name("retarget_losses.npy")).shape, (2,))
            archive = Path(directory) / "pose.npz"
            np.savez(archive, right_pose_local=self.poses, right_valid=np.ones(len(self.poses), dtype=bool))
            self.assertEqual(load_hand_pose_sequence(archive)["right_pose_local"].shape, (8, 21, 3))
            np.savez(archive, right_pose_local=self.poses[:, :20])
            with self.assertRaises(ValueError):
                load_hand_pose_sequence(archive)


if __name__ == "__main__":
    unittest.main()
