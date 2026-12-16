import numpy as np
from scipy.spatial.transform import Rotation

from hand_motion._core.evaluation.world_frame import (
    camera_motion_stats,
    perturb_extrinsics,
    to_world,
    wrist_metrics,
)


def _pose(n=5, seed=0):
    rng = np.random.default_rng(seed)
    return (
        Rotation.random(n, random_state=seed).as_matrix(),
        rng.normal(size=(n, 3)),
        rng.normal(size=(n, 21, 3)),
    )


def test_to_world_inverts_arctic_extrinsics_without_mirroring():
    rotation, translation, world = _pose()
    camera = np.einsum("nij,nkj->nki", rotation, world) + translation[:, None]
    np.testing.assert_allclose(to_world(camera, rotation, translation), world, atol=1e-9)


def test_wrist_metrics_ignore_a_constant_world_offset_in_derivatives():
    rng = np.random.default_rng(1)
    gt = np.cumsum(rng.normal(size=(60, 1, 3)) * 0.01, axis=0)
    metrics = wrist_metrics(gt + np.array([0.05, 0, 0]), gt, np.ones(60, bool))
    assert metrics["velocity_error"] < 1e-6
    assert metrics["acceleration_error"] < 1e-3
    assert abs(metrics["position_mm"] - 50) < 1e-6


def test_zero_perturbation_is_identity_and_seeded():
    rotation, translation, _ = _pose(20)
    rotation_same, translation_same = perturb_extrinsics(rotation, translation)
    np.testing.assert_allclose(rotation_same, rotation, atol=1e-12)
    np.testing.assert_allclose(translation_same, translation, atol=1e-12)
    first = perturb_extrinsics(rotation, translation, rotation_sigma_deg=1.0, seed=3)
    second = perturb_extrinsics(rotation, translation, rotation_sigma_deg=1.0, seed=3)
    np.testing.assert_array_equal(first[0], second[0])


def test_camera_motion_stats_recover_a_known_yaw_rate():
    n = 91  # 3 s at 30 Hz
    angles = np.radians(30.0) * np.arange(n) / 30.0
    rotvec = np.stack([0 * angles, angles, 0 * angles], 1)
    rotation = Rotation.from_rotvec(rotvec).as_matrix()
    stats = camera_motion_stats(rotation, np.zeros((n, 3)), extrinsics=False)
    assert abs(stats["rotation_rate_median_deg_s"] - 30.0) < 0.1
    assert stats["translation_speed_median_m_s"] == 0.0
