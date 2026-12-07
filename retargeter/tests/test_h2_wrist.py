from __future__ import annotations

import unittest

import numpy as np

from retargeter.arctic_to_dex5 import RetargetSettings, add_wrist, retarget_hand
from retargeter.dex5_hand import Dex5Hand
from retargeter.h2_wrist import (
    H2_LEFT_WRIST,
    H2_RIGHT_WRIST,
    H2WristKinematics,
    decompose_hand_poses,
    decomposition_cost,
    h2_wrist_model,
    matrix_to_quat_wxyz,
    project_to_rotation,
    quat_wxyz_to_matrix,
    rotation_angle,
    summarize_decomposition,
)
from simulation.dex5_physics_scene import DEFAULT_DEX5_URDF, DEFAULT_HAND_POSITION, DEFAULT_HAND_QUATERNION
from simulation.dex5_physics_scene import DEFAULT_LEFT_URDF


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    return project_to_rotation(rng.normal(size=(3, 3)))


def _hand_poses(kinematics: H2WristKinematics, forearm: np.ndarray, q_wrist: np.ndarray) -> np.ndarray:
    """Dex5 base poses carried by a forearm (4x4, or (T, 4, 4)) at wrist angles q_wrist (T, 3)."""
    forearms = np.broadcast_to(forearm, (len(q_wrist), 4, 4))
    return np.stack([pose @ kinematics.hand_transform(q) for pose, q in zip(forearms, q_wrist)])


def _assert_at_least_as_good(test: unittest.TestCase, side: str, hand_poses, result, q_true, forearm) -> None:
    """The split found is no worse than the one the poses were made from, and its forearm turns less than the hand."""
    test.assertLessEqual(
        decomposition_cost(hand_poses, result.q_wrist, side), decomposition_cost(hand_poses, q_true, side) + 1e-9
    )
    forearm_turn = max(rotation_angle(forearm[:3, :3].T @ pose[:3, :3]) for pose in result.forearm_poses)
    hand_turn = max(rotation_angle(hand_poses[0, :3, :3].T @ pose[:3, :3]) for pose in hand_poses)
    test.assertLess(forearm_turn, 0.5 * hand_turn)


def _assert_carried_exactly(test: unittest.TestCase, side: str, hand_poses: np.ndarray, result) -> None:
    kinematics = H2WristKinematics(h2_wrist_model(side))
    test.assertTrue(np.all(result.q_wrist >= kinematics.lower - 1e-12))
    test.assertTrue(np.all(result.q_wrist <= kinematics.upper + 1e-12))
    rebuilt = _hand_poses(kinematics, result.forearm_poses, result.q_wrist)
    np.testing.assert_allclose(rebuilt, hand_poses, atol=1e-9)


class H2WristModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.kinematics = H2WristKinematics()

    def test_mount_continues_the_forearm_with_thumb_up_and_palm_medial(self) -> None:
        mount = self.kinematics.mount_rotation
        self.assertAlmostEqual(float(np.linalg.det(mount)), 1.0, places=12)
        np.testing.assert_allclose(mount @ [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], atol=1e-12)  # fingers -> forearm
        np.testing.assert_allclose(mount @ [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], atol=1e-12)  # thumb -> up
        np.testing.assert_allclose(mount @ [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], atol=1e-12)  # palm -> medial

    def test_chain_matches_the_h2_urdf(self) -> None:
        self.assertEqual(
            H2_RIGHT_WRIST.joint_names,
            ("right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"),
        )
        np.testing.assert_allclose(H2_RIGHT_WRIST.upper, [2.618, 0.576, 1.22])
        np.testing.assert_allclose(H2_RIGHT_WRIST.effort, [60.0, 10.0, 10.0])
        self.assertAlmostEqual(H2_RIGHT_WRIST.mass, 1.58732647, places=8)
        for link in H2_RIGHT_WRIST.links:
            self.assertTrue((H2_RIGHT_WRIST.mesh_dir / link.mesh_file).is_file(), link.mesh_file)

    def test_default_hand_pose_gives_a_world_aligned_forearm(self) -> None:
        position, quaternion = self.kinematics.forearm_pose_for_hand(DEFAULT_HAND_POSITION, DEFAULT_HAND_QUATERNION)
        np.testing.assert_allclose(quaternion, [1.0, 0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(position, [-0.281577, -0.008551, -0.004826], atol=1e-6)

    def test_forearm_pose_puts_the_hand_back_at_zero_wrist_angles(self) -> None:
        rng = np.random.default_rng(3)
        for _ in range(50):
            hand_position = rng.uniform(-0.5, 0.5, size=3)
            hand_quaternion = matrix_to_quat_wxyz(_random_rotation(rng))
            stub_position, stub_quaternion = self.kinematics.forearm_pose_for_hand(hand_position, hand_quaternion)
            stub = np.eye(4)
            stub[:3, :3] = quat_wxyz_to_matrix(stub_quaternion)
            stub[:3, 3] = stub_position
            hand = stub @ self.kinematics.hand_transform((0.0, 0.0, 0.0))
            np.testing.assert_allclose(hand[:3, 3], hand_position, atol=1e-12)
            np.testing.assert_allclose(hand[:3, :3], quat_wxyz_to_matrix(hand_quaternion), atol=1e-12)

    def test_quaternion_round_trip(self) -> None:
        rng = np.random.default_rng(4)
        for _ in range(100):
            rotation = _random_rotation(rng)
            np.testing.assert_allclose(quat_wxyz_to_matrix(matrix_to_quat_wxyz(rotation)), rotation, atol=1e-12)


class H2WristSolverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.kinematics = H2WristKinematics()

    def test_in_limit_angles_round_trip(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(200):
            q = rng.uniform(self.kinematics.lower, self.kinematics.upper)
            solution = self.kinematics.solve(self.kinematics.joint_rotation(q))
            self.assertFalse(solution.clamped)
            np.testing.assert_allclose(solution.q, q, atol=1e-9)
            self.assertLess(solution.error_rad, 1e-9)

    def test_out_of_range_pitch_is_clamped_with_the_smallest_error(self) -> None:
        solution = self.kinematics.solve(self.kinematics.joint_rotation((0.1, 0.8, 0.2)))
        self.assertTrue(solution.clamped)
        np.testing.assert_allclose(solution.q, [0.1, 0.576, 0.2], atol=1e-6)
        self.assertAlmostEqual(solution.error_rad, 0.8 - 0.576, places=6)
        np.testing.assert_allclose(solution.unclamped_q, [0.1, 0.8, 0.2], atol=1e-9)

    def test_refined_solution_is_never_worse_than_clamping_the_euler_angles(self) -> None:
        rng = np.random.default_rng(1)
        for _ in range(200):
            target = _random_rotation(rng)
            solution = self.kinematics.solve(target)
            naive = np.clip(self.kinematics.euler_xyz(target)[0], self.kinematics.lower, self.kinematics.upper)
            self.assertLessEqual(solution.error_rad, self.kinematics.orientation_error(naive, target) + 1e-9)
            self.assertTrue(np.all(solution.q >= self.kinematics.lower - 1e-12))
            self.assertTrue(np.all(solution.q <= self.kinematics.upper + 1e-12))
            self.assertAlmostEqual(solution.error_rad, self.kinematics.orientation_error(solution.q, target), places=9)


class WristDecompositionTests(unittest.TestCase):
    """A free forearm carries the H2 wrist; the wrist stays within its limits."""

    def setUp(self) -> None:
        self.kinematics = H2WristKinematics()
        frames = 60
        phase = np.linspace(0.0, 2.0 * np.pi, frames)
        self.q_true = np.stack([0.8 * np.sin(phase), 0.3 * np.sin(2 * phase), 0.6 * np.cos(phase)], axis=1)
        self.forearm = np.eye(4)
        self.forearm[:3, :3] = _random_rotation(np.random.default_rng(5))
        self.forearm[:3, 3] = (0.1, -0.2, 1.0)

    def test_still_forearm_gives_back_the_wrist_motion(self) -> None:
        hand_poses = _hand_poses(self.kinematics, self.forearm, self.q_true)
        result = decompose_hand_poses(hand_poses, "right")
        _assert_carried_exactly(self, "right", hand_poses, result)
        # The wrist does most of the turning; the pull towards mid-range may move the forearm a little.
        _assert_at_least_as_good(self, "right", hand_poses, result, self.q_true, self.forearm)

    def test_turns_beyond_the_wrist_go_to_the_forearm(self) -> None:
        # The hand rolls through 4 rad, far beyond the pitch and yaw limits on other axes.
        frames = 80
        angles = np.linspace(0.0, 4.0, frames)
        hand_poses = np.tile(np.eye(4), (frames, 1, 1))
        for frame, angle in enumerate(angles):
            hand_poses[frame, :3, :3] = self.forearm[:3, :3] @ self.kinematics.joint_rotation((0.0, 0.0, angle))
        result = decompose_hand_poses(hand_poses, "right")
        _assert_carried_exactly(self, "right", hand_poses, result)
        summary = summarize_decomposition(result)
        self.assertGreater(summary["forearm_turn_deg_per_s_p99"], 0.0)

    def test_does_not_depend_on_the_world_frame(self) -> None:
        hand_poses = _hand_poses(self.kinematics, self.forearm, self.q_true)
        moved = np.eye(4)
        moved[:3, :3] = _random_rotation(np.random.default_rng(6))
        moved[:3, 3] = (0.5, 0.2, -0.3)
        first = decompose_hand_poses(hand_poses, "right")
        second = decompose_hand_poses(np.einsum("ij,tjk->tik", moved, hand_poses), "right")
        np.testing.assert_allclose(second.q_wrist, first.q_wrist, atol=5e-3)

    def test_rejects_bad_poses(self) -> None:
        with self.assertRaises(ValueError):
            decompose_hand_poses(np.zeros((3, 3, 3)), "right")
        poses = np.tile(np.eye(4), (3, 1, 1))
        poses[1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            decompose_hand_poses(poses, "right")

    def test_retargeted_hand_is_carried_exactly(self) -> None:
        """The retargeter's add_wrist puts the Dex5 base exactly where the retargeting placed it."""
        hand = Dex5Hand("right")
        q_ref = np.full(16, 0.3)
        q_ref[[4, 7, 10, 13]] = 0.0  # finger spread
        points = hand.keypoints(q_ref)
        rotations = [_random_rotation(np.random.default_rng(seed)) for seed in (10, 11)]
        human = np.stack([points @ rotation.T + np.array([0.2, -0.1, 0.4]) for rotation in rotations])
        settings = RetargetSettings(smooth_joints=0.0, smooth_position=0.0, smooth_rotation=0.0, iterations=300)
        result = retarget_hand(human, Dex5Hand("right"), settings)
        add_wrist(result)
        _assert_carried_exactly(self, "right", result.base_pose, type("R", (), {"q_wrist": result.q_wrist, "forearm_poses": result.forearm_pose})())


class H2LeftWristTests(unittest.TestCase):
    def test_left_chain_mirrors_the_right_chain(self) -> None:
        self.assertIs(h2_wrist_model("left"), H2_LEFT_WRIST)
        self.assertIs(h2_wrist_model("right"), H2_RIGHT_WRIST)
        with self.assertRaises(ValueError):
            h2_wrist_model("middle")
        self.assertEqual(
            H2_LEFT_WRIST.joint_names,
            ("left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"),
        )
        for left, right in zip(H2_LEFT_WRIST.joints, H2_RIGHT_WRIST.joints):
            self.assertEqual(left.axis, right.axis)
            self.assertEqual((left.lower, left.upper, left.effort), (right.lower, right.upper, right.effort))
            np.testing.assert_allclose(left.origin_xyz, np.multiply(right.origin_xyz, (1.0, -1.0, 1.0)))
        self.assertAlmostEqual(H2_LEFT_WRIST.mass, H2_RIGHT_WRIST.mass, places=2)
        for link in H2_LEFT_WRIST.links:
            self.assertTrue((H2_LEFT_WRIST.mesh_dir / link.mesh_file).is_file(), link.mesh_file)

    def test_left_mount_keeps_thumb_up_and_turns_the_palm_medially(self) -> None:
        mount = H2WristKinematics(H2_LEFT_WRIST).mount_rotation
        np.testing.assert_allclose(mount @ [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], atol=1e-12)  # fingers -> forearm
        np.testing.assert_allclose(mount @ [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], atol=1e-12)  # thumb -> up
        # The left Dex5 palm normal is -z; the left arm's medial side is -y.
        np.testing.assert_allclose(mount @ [0.0, 0.0, -1.0], [0.0, -1.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(
            H2_LEFT_WRIST.mount_xyz[1:], np.multiply(H2_RIGHT_WRIST.mount_xyz[1:], (-1.0, 1.0)), atol=2e-4
        )

    def test_left_forearm_pose_and_solver(self) -> None:
        kinematics = H2WristKinematics(H2_LEFT_WRIST)
        rng = np.random.default_rng(8)
        for _ in range(20):
            hand_position = rng.uniform(-0.5, 0.5, size=3)
            hand_quaternion = matrix_to_quat_wxyz(_random_rotation(rng))
            stub_position, stub_quaternion = kinematics.forearm_pose_for_hand(hand_position, hand_quaternion)
            hand = kinematics.hand_transform((0.0, 0.0, 0.0))
            stub_rotation = quat_wxyz_to_matrix(stub_quaternion)
            np.testing.assert_allclose(stub_position + stub_rotation @ hand[:3, 3], hand_position, atol=1e-12)
            q = rng.uniform(kinematics.lower, kinematics.upper)
            np.testing.assert_allclose(kinematics.solve(kinematics.joint_rotation(q)).q, q, atol=1e-9)

    def test_left_wrist_decomposition(self) -> None:
        self.assertEqual(Dex5Hand(urdf_path=DEFAULT_LEFT_URDF).side, "left")
        kinematics = H2WristKinematics(H2_LEFT_WRIST)
        forearm = np.eye(4)
        forearm[:3, :3] = _random_rotation(np.random.default_rng(9))
        # A wrist motion around mid-range (the decomposition centres the wrist; a one-sided
        # motion would be shared with the forearm instead).
        phase = np.linspace(0.0, 2.0 * np.pi, 40)
        q_true = np.stack([-0.6 * np.sin(phase), 0.3 * np.sin(phase), -0.5 * np.cos(phase)], axis=1)
        hand_poses = _hand_poses(kinematics, forearm, q_true)
        result = decompose_hand_poses(hand_poses, "left")
        _assert_carried_exactly(self, "left", hand_poses, result)
        _assert_at_least_as_good(self, "left", hand_poses, result, q_true, forearm)


if __name__ == "__main__":
    unittest.main()


class BimanualPreviewTests(unittest.TestCase):
    def test_both_hands_get_their_own_wrist_in_one_model(self) -> None:
        import mujoco

        from simulation.h2_wrist_preview import BimanualWristModel

        bimanual = BimanualWristModel(separation=0.3)
        try:
            self.assertEqual(bimanual.model.nq, 2 * (20 + 3))
            q_wrist = {"right": np.array([0.3, 0.2, 0.5]), "left": np.array([-0.4, -0.1, 0.2])}
            for side in ("right", "left"):
                bimanual.set_pose(side, np.full(16, 0.2, dtype=np.float32), q_wrist[side])
            mujoco.mj_forward(bimanual.model, bimanual.data)
            for side, model in (("right", H2_RIGHT_WRIST), ("left", H2_LEFT_WRIST)):
                kinematics = H2WristKinematics(model)
                stub = mujoco.mj_name2id(bimanual.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_h2_wrist_forearm_stub")
                stub_rotation = bimanual.data.xmat[stub].reshape(3, 3)
                _, hand_rotation = bimanual.hand_frame(side)
                np.testing.assert_allclose(
                    hand_rotation, stub_rotation @ kinematics.hand_transform(q_wrist[side])[:3, :3], atol=1e-9
                )
            right_position, _ = bimanual.hand_frame("right")
            left_position, _ = bimanual.hand_frame("left")
            self.assertLess(right_position[1], left_position[1])
        finally:
            bimanual.close()
