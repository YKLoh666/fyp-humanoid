import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

from fyp_humanoid.geometry import (cam_to_world, crop_angle_deg, crop_rotation, crop_to_full_translation,
                                 scaled_intrinsics, world_to_cam)

K = np.array([[724.4, 0, 399.4], [0, 724.3, 294.9], [0, 0, 1.0]])


@pytest.mark.parametrize("mode", ["w2c", "c2w"])
def test_frame_roundtrip(mode):
    rng = np.random.default_rng(0)
    n = 5
    R = Rot.random(n, random_state=0).as_matrix()
    T = rng.normal(size=(n, 3))
    P = rng.normal(size=(n, 21, 3))
    assert np.allclose(cam_to_world(world_to_cam(P, R, T, mode), R, T, mode), P)


def test_w2c_matches_definition():
    R = Rot.random(1, random_state=1).as_matrix()
    T = np.array([[0.1, 0.2, 0.3]])
    P = np.random.default_rng(1).normal(size=(1, 21, 3))
    assert np.allclose(world_to_cam(P, R, T, "w2c")[0], P[0] @ R[0].T + T[0])
    assert np.allclose(world_to_cam(P, R, T, "c2w")[0], (P[0] - T[0]) @ R[0])


def test_nan_propagates():
    P = np.full((1, 21, 3), np.nan)
    assert np.isnan(world_to_cam(P, np.eye(3)[None], np.zeros((1, 3)), "w2c")).all()


def test_crop_rotation_maps_axis_to_ray():
    box = np.array([600.0, 100.0, 700.0, 220.0])
    R = crop_rotation(box, K)
    ray = np.linalg.solve(K, np.array([650.0, 160.0, 1.0]))
    ray /= np.linalg.norm(ray)
    assert np.allclose(R @ [0, 0, 1], ray, atol=1e-9)
    assert np.allclose(crop_rotation(box, K, alpha=0.0), np.eye(3))
    assert np.isclose(np.degrees(Rot.from_matrix(R).magnitude()), crop_angle_deg(box, K), atol=1e-6)


def test_crop_rotation_at_principal_point_is_identity():
    box = np.array([K[0, 2] - 50, K[1, 2] - 50, K[0, 2] + 50, K[1, 2] + 50])
    assert np.allclose(crop_rotation(box, K), np.eye(3), atol=1e-9)


def test_translation_depth_from_scale():
    box = np.array([K[0, 2] - 50, K[1, 2] - 50, K[0, 2] + 50, K[1, 2] + 50])        # centred, side 100 px
    t = crop_to_full_translation(np.array([0.5, 0.0, 0.0]), box, K, box_scale=2.5)
    f = (K[0, 0] + K[1, 1]) / 2
    assert np.allclose(t[:2], 0, atol=1e-9)
    assert np.isclose(t[2], 2 * f / (100 * 2.5 * 0.5))


def test_translation_scales_inversely_with_box_scale():
    box = np.array([300.0, 200.0, 380.0, 280.0])
    t1 = crop_to_full_translation(np.array([0.6, 0.1, -0.1]), box, K, 1.0)
    t2 = crop_to_full_translation(np.array([0.6, 0.1, -0.1]), box, K, 2.5)
    assert np.isclose(t1[2] / t2[2], 2.5)


def test_scaled_intrinsics():
    ego = {"intrinsics": [[2414.7, 0, 1331.3], [0, 2414.2, 983.0], [0, 0, 1]]}
    Ks = scaled_intrinsics(ego, 0.3)
    assert np.allclose(Ks[:2], np.array(ego["intrinsics"])[:2] * 0.3) and Ks[2, 2] == 1.0
