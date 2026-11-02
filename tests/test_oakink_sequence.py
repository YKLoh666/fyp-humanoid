from __future__ import annotations

import unittest

import numpy as np

from retargeter.oakink_to_dex5 import extract_oakink_mano_frames


class OakInkSequenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.shape = np.zeros(10, dtype=np.float32)
        self.translation = np.zeros(3, dtype=np.float32)

    def test_axis_angle_frame_and_shared_parameters(self) -> None:
        frames = extract_oakink_mano_frames(
            {
                "pose": np.zeros(48, dtype=np.float32),
                "shape": self.shape,
                "tsl": self.translation,
            }
        )
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].pose_axis_angle.shape, (48,))
        np.testing.assert_array_equal(frames[0].shape, self.shape)
        np.testing.assert_array_equal(frames[0].translation, self.translation)

    def test_sequence_broadcast_stride_and_limit(self) -> None:
        frames = extract_oakink_mano_frames(
            {
                "pose": np.zeros((5, 16, 3), dtype=np.float32),
                "shape": self.shape,
                "tsl": self.translation,
            },
            frame_stride=2,
            max_frames=2,
        )
        self.assertEqual([frame.index for frame in frames], [0, 2])
        self.assertTrue(all(frame.shape.shape == (10,) for frame in frames))

    def test_wxyz_and_xyzw_identity_quaternions(self) -> None:
        for order, identity in (
            ("wxyz", [1.0, 0.0, 0.0, 0.0]),
            ("xyzw", [0.0, 0.0, 0.0, 1.0]),
        ):
            with self.subTest(order=order):
                pose = np.tile(np.asarray(identity, dtype=np.float32), (16, 1))
                frames = extract_oakink_mano_frames(
                    {"pose": pose, "shape": self.shape, "tsl": self.translation},
                    pose_format="quaternion",
                    quat_order=order,
                )
                np.testing.assert_allclose(frames[0].pose_axis_angle, 0.0)

    def test_rejects_48_values_labeled_as_quaternions(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires 64 values"):
            extract_oakink_mano_frames(
                {
                    "pose": np.zeros(48, dtype=np.float32),
                    "shape": self.shape,
                    "tsl": self.translation,
                },
                pose_format="quaternion",
            )

    def test_rejects_mismatched_per_frame_translation(self) -> None:
        with self.assertRaisesRegex(ValueError, "MANO translation"):
            extract_oakink_mano_frames(
                {
                    "pose": np.zeros((3, 48), dtype=np.float32),
                    "shape": self.shape,
                    "tsl": np.zeros((2, 3), dtype=np.float32),
                }
            )


if __name__ == "__main__":
    unittest.main()