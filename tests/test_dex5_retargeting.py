from __future__ import annotations

import unittest
import warnings
from pathlib import Path

import mujoco
import numpy as np

from retargeter.dex5_retargeting import (
    FINGER_NAMES,
    MANO_DORSAL_VERTEX_ID,
    MANO_PALM_LANDMARK_VERTEX_IDS,
    MANO_PALMAR_VERTEX_ID,
    MANO_TIP_VERTEX_IDS,
    Dex5Kinematics,
    Dex5Retargeter,
    HumanHandState,
    extract_human_hand_state_from_mano_vertices,
    fit_similarity,
)
from simulation.mujoco_dex5_qref_test import apply_q_ref, load_dex5_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RIGHT_URDF = PROJECT_ROOT / "assets" / "robots" / "Dex5-1P" / "R" / "Dex5-URDF-R.urdf"
LEFT_URDF = PROJECT_ROOT / "assets" / "robots" / "Dex5-1P" / "L" / "Dex5-URDF-L.urdf"
GRASP_Q_REF = np.array(
    [0.2, 1.0, 0.5, 0.5, 0.1, 0.7, 0.7, 0.0, 0.8, 0.6, -0.1, 0.7, 0.9, 0.1, 0.6, 1.0],
    dtype=np.float32,
)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    skew = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * skew @ skew


def _synthetic_mano_vertices(
    kinematics: Dex5Kinematics,
    q_ref: np.ndarray,
    *,
    human_size: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """A 778-vertex cloud whose landmarks are a moved, resized copy of the robot hand."""
    palm_sign = 1.0 if kinematics.side == "right" else -1.0

    def to_human(point: np.ndarray) -> np.ndarray:
        return human_size * rotation @ np.asarray(point, dtype=np.float64) + translation

    vertices = np.tile(to_human(np.array([-0.02, 0.04, 0.0])), (778, 1))
    for finger, vertex_ids in MANO_PALM_LANDMARK_VERTEX_IDS.items():
        vertices[list(vertex_ids)] = to_human(kinematics.palm_landmarks[finger])
    tips = kinematics.fingertip_positions(q_ref)
    for finger, vertex_id in MANO_TIP_VERTEX_IDS.items():
        vertices[vertex_id] = to_human(tips[finger].numpy())
    vertices[MANO_PALMAR_VERTEX_ID] = to_human(np.array([-0.02, 0.04, 0.02 * palm_sign]))
    vertices[MANO_DORSAL_VERTEX_ID] = to_human(np.array([-0.02, 0.04, -0.02 * palm_sign]))
    return vertices.astype(np.float32)


class Dex5KinematicsTests(unittest.TestCase):
    def test_fingertips_match_mujoco(self) -> None:
        for urdf in (RIGHT_URDF, LEFT_URDF):
            kinematics, model, loaded_urdf = load_dex5_model(urdf)
            try:
                data = mujoco.MjData(model)
                rng = np.random.default_rng(0)
                lower = kinematics.lower[kinematics.command_indices]
                upper = kinematics.upper[kinematics.command_indices]
                for _ in range(5):
                    q_ref = rng.uniform(lower, upper).astype(np.float32)
                    apply_q_ref(model, data, kinematics, q_ref)
                    tips = kinematics.fingertip_positions(q_ref)
                    for finger in FINGER_NAMES:
                        body_id = mujoco.mj_name2id(
                            model, mujoco.mjtObj.mjOBJ_BODY, kinematics.tip_link_names[finger]
                        )
                        expected = data.xpos[body_id] + data.xmat[body_id].reshape(3, 3) @ kinematics.tip_offsets[finger]
                        np.testing.assert_allclose(tips[finger].numpy(), expected, atol=1e-5)
            finally:
                loaded_urdf.unlink(missing_ok=True)

    def test_fingertip_is_beyond_the_last_joint(self) -> None:
        kinematics = Dex5Kinematics(RIGHT_URDF)
        for finger in FINGER_NAMES:
            self.assertGreater(float(np.linalg.norm(kinematics.tip_offsets[finger])), 0.02)
        open_tips = kinematics.fingertip_positions(np.zeros(16, dtype=np.float32))
        # Straight index finger: knuckle at y = 0.073 m plus a 0.094 m finger.
        self.assertAlmostEqual(float(open_tips["index"][1]), 0.165, delta=0.005)


class FitSimilarityTests(unittest.TestCase):
    def test_recovers_known_transform(self) -> None:
        rng = np.random.default_rng(1)
        source = rng.normal(size=(6, 3))
        rotation = _rotation(np.array([0.3, -1.0, 0.5]), 1.1)
        translation = np.array([0.4, -0.2, 0.9])
        target = 1.7 * source @ rotation.T + translation
        scale, fitted_rotation, fitted_translation, rmse = fit_similarity(source, target)
        self.assertAlmostEqual(scale, 1.7, places=6)
        np.testing.assert_allclose(fitted_rotation, rotation, atol=1e-6)
        np.testing.assert_allclose(fitted_translation, translation, atol=1e-6)
        self.assertLess(rmse, 1e-6)


class Dex5RetargeterTests(unittest.TestCase):
    def test_reaches_targets_given_in_the_robot_frame(self) -> None:
        retargeter = Dex5Retargeter(RIGHT_URDF)
        tips = {name: value.numpy() for name, value in retargeter.kinematics.fingertip_positions(GRASP_Q_REF).items()}
        result = retargeter.retarget(HumanHandState(palm_pose=np.eye(4, dtype=np.float32), fingertips=tips))
        self.assertLess(max(result.tip_errors.values()), 2e-3)
        self.assertTrue(np.all(result.q_ref >= retargeter.command_lower - 1e-6))
        self.assertTrue(np.all(result.q_ref <= retargeter.command_upper + 1e-6))

    def test_palm_alignment_removes_pose_and_size(self) -> None:
        for urdf in (RIGHT_URDF, LEFT_URDF):
            retargeter = Dex5Retargeter(urdf)
            kinematics = retargeter.kinematics
            results = []
            for axis, angle, translation in (
                (np.array([0.0, 0.0, 1.0]), 0.0, np.zeros(3)),
                (np.array([1.0, 2.0, -0.5]), 2.2, np.array([0.3, -1.2, 0.8])),
            ):
                vertices = _synthetic_mano_vertices(
                    kinematics,
                    GRASP_Q_REF,
                    human_size=0.8,
                    rotation=_rotation(axis, angle),
                    translation=translation,
                )
                state = extract_human_hand_state_from_mano_vertices(vertices)
                self.assertEqual(state.side, kinematics.side)
                results.append(retargeter.retarget(state))
            for result in results:
                self.assertAlmostEqual(result.scale, 1.25, places=3)
                self.assertLess(result.alignment_rmse, 1e-5)
                self.assertLess(max(result.tip_errors.values()), 2e-3)
            np.testing.assert_allclose(results[0].q_ref, results[1].q_ref, atol=5e-3)

    def test_robot_base_pose_places_the_palm_on_the_human_palm(self) -> None:
        retargeter = Dex5Retargeter(RIGHT_URDF)
        rotation = _rotation(np.array([0.2, 0.9, 0.4]), 1.3)
        translation = np.array([0.5, 0.1, -0.3])
        vertices = _synthetic_mano_vertices(
            retargeter.kinematics, GRASP_Q_REF, human_size=1.0, rotation=rotation, translation=translation
        )
        result = retargeter.retarget(extract_human_hand_state_from_mano_vertices(vertices), steps=20)
        np.testing.assert_allclose(result.robot_base_pose[:3, :3], rotation, atol=1e-5)
        np.testing.assert_allclose(result.robot_base_pose[:3, 3], translation, atol=1e-5)

    def test_warns_when_hand_side_does_not_match_urdf(self) -> None:
        left_vertices = _synthetic_mano_vertices(
            Dex5Kinematics(LEFT_URDF), GRASP_Q_REF, human_size=1.0, rotation=np.eye(3), translation=np.zeros(3)
        )
        state = extract_human_hand_state_from_mano_vertices(left_vertices)
        self.assertEqual(state.side, "left")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            Dex5Retargeter(RIGHT_URDF).retarget(state, steps=5)
        self.assertTrue(any("left hand" in str(item.message) for item in caught))

    def test_warm_start_at_a_joint_limit_can_still_move(self) -> None:
        retargeter = Dex5Retargeter(RIGHT_URDF)
        tips = {name: value.numpy() for name, value in retargeter.kinematics.fingertip_positions(GRASP_Q_REF).items()}
        state = HumanHandState(palm_pose=np.eye(4, dtype=np.float32), fingertips=tips)
        result = retargeter.retarget(state, initial_q_ref=retargeter.command_lower.copy())
        self.assertLess(max(result.tip_errors.values()), 3e-3)


if __name__ == "__main__":
    unittest.main()
