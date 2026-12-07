from __future__ import annotations

import unittest

import numpy as np

from simulation import arctic_ketchup
from simulation.arctic_reference import object_pose_path


def _has_inputs() -> bool:
    return arctic_ketchup.SEQUENCE_PATH.is_file() and object_pose_path("ketchup").is_file()


@unittest.skipUnless(_has_inputs(), "ketchup_grab_01 npz or ARCTIC object.npy is missing")
class KetchupReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from simulation.arctic_reference import build_reference

        cls.reference = build_reference("ketchup")

    def test_aligned_with_the_hands_and_the_fitted_pose(self) -> None:
        from simulation.arctic_reference import contact_distance

        reference = self.reference
        self.assertEqual(reference.frame_count, 654)
        distances = {offset: contact_distance(reference, offset) for offset in (-2, 0, 2)}
        # Fingertip keypoints sit about a finger pad's radius off the surface while holding.
        self.assertLess(distances[0], 0.012)
        self.assertLess(distances[0] - min(distances.values()), 0.0005)
        rest = arctic_ketchup.rest_pose()
        self.assertLess(np.linalg.norm(reference.poses[0, :3, 3] - rest[:3, 3]), 0.03)
        angle = np.degrees(np.arccos(np.clip((np.trace(rest[:3, :3].T @ reference.poses[0, :3, :3]) - 1) / 2, -1, 1)))
        self.assertLess(angle, 10.0)
        self.assertAlmostEqual(reference.support_top, 0.9526, delta=0.002)
        self.assertAlmostEqual(reference.object_config.initial_angle, 2.40, delta=0.05)

    def test_phases_match_the_recording(self) -> None:
        reference = self.reference
        self.assertEqual(reference.first_contact, 41)
        self.assertEqual(reference.final_release, 589)
        self.assertTrue(reference.held["right"][45:85].all())
        self.assertTrue(reference.held["left"][110:180].all())
        self.assertTrue(reference.resting[0] and reference.resting[620])
        self.assertEqual(len(reference.carry_segments), 6)
        first, last = reference.carry_segments[1]
        self.assertGreater(reference.tilt_deg[first : last + 1].max(), 150.0)  # turned upside down
        carrying = reference.carrying()
        for first, last in reference.carry_segments:
            self.assertFalse(reference.resting[first] or reference.resting[last])
        # Segments absorb rests under 5 frames (a brief touch-down within a carry).
        self.assertLess(np.count_nonzero(carrying & reference.resting), 0.05 * np.count_nonzero(carrying))

    def test_curriculum_frames(self) -> None:
        reference = self.reference
        ends = reference.stage_ends()
        self.assertEqual(ends, sorted(ends))
        self.assertEqual(ends[-1], reference.frame_count - 1)
        for end in ends[:-1]:
            self.assertTrue(reference.resting[end])
        starts = reference.start_candidates(31)
        self.assertEqual(starts[0], 31)
        for frame in starts[1:]:
            self.assertTrue(reference.free[frame])


if __name__ == "__main__":
    unittest.main()
