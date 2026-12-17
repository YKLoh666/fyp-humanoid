import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hand_motion._core.config import Config, MotionConfig
from hand_motion._core.data import Recording
from hand_motion._core.evaluation.tuning import objective_score
from hand_motion._core.refinement.export import export
from hand_motion._core.refinement.motion import (
    decode,
    interpolate_rotations,
    project_rotations,
    refine,
    robust_smooth,
)


@pytest.fixture
def recording():
    if not (Config().mano_dir / "mano/MANO_RIGHT.pkl").exists():
        pytest.skip("licensed MANO file required for decoder integration tests")
    n = 32
    time = np.linspace(0, 1, n)
    pose = np.zeros((n, 2, 16, 3))
    pose[:, :, 0, 2] = time[:, None] * 0.2
    pose[:, :, 2, 0] = 0.3 + 0.1 * np.sin(time[:, None] * np.pi)
    betas = np.zeros((n, 2, 10))
    crop = np.broadcast_to(Rotation.from_rotvec([0.1, -0.2, 0.05]).as_matrix(), (n, 2, 3, 3)).copy()
    raw = []
    for side in range(2):
        matrices = (
            Rotation.from_rotvec(pose[:, side].reshape(-1, 3)).as_matrix().reshape(n, 16, 3, 3)
        )
        points = decode(matrices, betas[:, side], crop[:, side], side)
        wrist = np.column_stack((time * 0.01, time * 0, 0.6 + time * 0.01))
        raw.append(points + wrist[:, None])
    raw = np.stack(raw, 1)
    return Recording(
        "s01",
        "unit",
        "train",
        raw,
        raw.copy(),
        np.ones((n, 2)),
        np.arange(n),
        np.arange(n) / 30,
        None,
        np.eye(3),
        np.array([""] * n),
        {},
        pose=pose,
        betas=betas,
        crop_rotations=crop,
    )


def test_linear_and_constant_motion_are_preserved():
    time = np.arange(30)
    values = np.column_stack((time * 0.03, np.ones(30) * 0.6))
    output = robust_smooth(values, np.ones(30), 100, 0.03, 4)
    np.testing.assert_allclose(output, values, atol=1e-7)


def test_rotation_branch_cut_and_proper_projection():
    matrices = Rotation.from_euler("z", [170, 0, -170], degrees=True).as_matrix()[:, None]
    filled = interpolate_rotations(matrices, np.array([True, False, True]))
    assert abs(Rotation.from_matrix(filled[1, 0]).as_rotvec()[2]) > 3
    projected = project_rotations(filled + 0.001)
    np.testing.assert_allclose(np.linalg.det(projected), 1, atol=1e-8)
    np.testing.assert_allclose(
        projected @ projected.swapaxes(-1, -2),
        np.broadcast_to(np.eye(3), projected.shape),
        atol=1e-8,
    )


def test_mano_handedness_and_crop_roundtrip(recording):
    for side in range(2):
        output = refine(recording, side, MotionConfig(), "shape")
        np.testing.assert_allclose(output["joints"], recording.raw[:, side], atol=3e-7)


def test_missing_runs_are_bounded_and_not_extrapolated(recording):
    recording.raw[:2, 0] = np.nan
    recording.raw[5:8, 0] = np.nan
    recording.raw[15:27, 0] = np.nan
    for method in ("linear", "savgol", "one_euro", "structured_init"):
        result = refine(recording, 0, MotionConfig(), method)
        assert np.isnan(result["joints"][:2]).all()
        assert np.isnan(result["joints"][15:27]).all()
        assert np.isfinite(result["joints"][5:8]).all()
        if method in ("linear", "savgol", "one_euro"):
            np.testing.assert_allclose(
                result["joints"][6], 0.5 * (result["joints"][4] + result["joints"][8]), atol=1e-7
            )


def test_inference_never_uses_gt_and_keeps_shape_fixed(recording):
    raw_before, pose_before = recording.raw.copy(), recording.pose.copy()
    before = refine(recording, 1, MotionConfig())
    recording.gt[:] = np.nan
    after = refine(recording, 1, MotionConfig())
    np.testing.assert_array_equal(before["joints"], after["joints"])
    np.testing.assert_array_equal(recording.raw, raw_before)
    np.testing.assert_array_equal(recording.pose, pose_before)
    np.testing.assert_allclose(after["betas"].std(0), 0, atol=1e-12)


def test_constant_depth_bias_is_not_claimed_corrected(recording):
    local = recording.raw[:, 0] - recording.raw[:, 0, :1]
    recording.gt[:, 0] = local + np.array([0.1, 0.05, 0.7])
    recording.raw[:, 0] = local + np.array([0.1, 0.05, 0.9])
    output = refine(recording, 0, MotionConfig())
    np.testing.assert_allclose(
        output["joints"][:, 0], np.broadcast_to([0.1, 0.05, 0.9], (32, 3)), atol=1e-7
    )


def test_export_retains_parameters_when_one_hand_is_absent(recording, tmp_path):
    recording.raw[:, 0] = np.nan
    path = export(recording, MotionConfig(), tmp_path)
    with np.load(path) as archive:
        assert np.isnan(archive["mano_rotations"][:, 0]).all()
        assert np.isfinite(archive["mano_rotations"][:, 1]).all()
        assert np.isnan(archive["joints_camera"][:, 0]).all()
        assert not archive["valid"][:, 0].any()


def test_parameter_disagreement_is_rejected(recording):
    recording.pose[:, 0, 0, 2] += 0.5
    with pytest.raises(ValueError, match="round-trip"):
        refine(recording, 0, MotionConfig())


def test_fidelity_guards_reject_smooth_but_wrong_motion():
    keys = (
        "mpjpe20",
        "aperture_mm",
        "wrist_mm",
        "depth_mm",
        "bone_error",
        "velocity",
        "acceleration",
        "wrist_velocity",
        "wrist_acceleration",
        "depth_acceleration",
    )
    reference = {k: 1.0 for k in keys}
    candidate = {k: 0.5 for k in keys}
    assert objective_score(candidate, reference, MotionConfig())[1]
    candidate["depth_mm"] = 2.0
    assert not objective_score(candidate, reference, MotionConfig())[1]


def test_visibility_depth_proxy_distinguishes_ambiguity():
    pytest.importorskip("trimesh")
    pytest.importorskip("rtree")
    from hand_motion._core.data.visibility import raycast_details

    vertices = np.array([[[-1, -1, 0.5], [1, -1, 0.5], [0, 1, 0.5]]])
    points = np.array([[[0, 0, 1.0], [0, 0, 0.2], [0, 0, 0.5005], [np.nan, 0, 1.0]]])
    occ, known, ambiguous = raycast_details(points, vertices, [[0, 1, 2]])
    np.testing.assert_array_equal(occ, [[True, False, False, False]])
    np.testing.assert_array_equal(known, [[True, True, False, False]])
    assert ambiguous[0, 2]


def test_one_euro_matches_filtered_derivative_reference():
    from hand_motion._core.refinement.motion import euro

    values = np.array([[0.0], [1.0], [1.0]])
    # Scalar recurrence from the authors' filtered-derivative reference implementation.
    expected = [0.0, 0.7046284967092852, 0.9191093532843441]
    np.testing.assert_allclose(euro(values, 30, 1.0, 2.0)[:, 0], expected, atol=1e-12)


def test_rotation_alignment_diagnostic_preserves_scale_and_rejects_reflection():
    from hand_motion._core.evaluation.metrics import rotation_aligned_pose_error

    rng = np.random.default_rng(12)
    points = rng.normal(0, 0.03, (4, 21, 3))
    points[:, 0] = 0
    matrix = Rotation.from_rotvec([0.4, -0.2, 0.1]).as_matrix()
    rotated = points @ matrix
    valid = np.ones(4, dtype=bool)
    assert rotation_aligned_pose_error(rotated, points, valid) < 1e-10
    assert rotation_aligned_pose_error(rotated * 1.2, points, valid) > 1.0
    reflected = points.copy()
    reflected[..., 0] *= -1
    assert rotation_aligned_pose_error(reflected, points, valid) > 1.0


def test_training_only_fixed_rotation_control_preserves_shape_and_wrist(recording, tmp_path):
    from dataclasses import replace

    from hand_motion._core.evaluation.tuning import fit_rotation_calibration

    matrix = Rotation.from_rotvec([0.1, -0.05, 0.03]).as_matrix()
    raw = recording.raw
    training = replace(recording, gt=(raw - raw[:, :, :1]) @ matrix + raw[:, :, :1])
    path = tmp_path / "calibration.json"
    saved = fit_rotation_calibration([training], path, min_detections=1)
    np.testing.assert_allclose(
        saved["rotations_row_vectors"], np.stack([matrix, matrix]), atol=1e-7
    )
    inference = replace(recording, gt=np.full_like(raw, np.nan))
    for side in range(2):
        base = refine(inference, side, MotionConfig(), "structured_init")
        result = refine(inference, side, MotionConfig(), "const_rot_control", path)
        expected = (base["joints"] - base["joints"][:, :1]) @ matrix + base["joints"][:, :1]
        np.testing.assert_allclose(result["joints"], expected, atol=1e-7)
        np.testing.assert_allclose(result["joints"][:, 0], base["joints"][:, 0], atol=1e-7)
        decoded = decode(
            result["rotations"], result["betas"], np.broadcast_to(np.eye(3), (len(raw), 3, 3)), side
        )
        np.testing.assert_allclose(decoded, result["joints"] - result["joints"][:, :1], atol=3e-7)
    with pytest.raises(ValueError, match="training recordings only"):
        fit_rotation_calibration([replace(training, split="val")], tmp_path / "invalid.json")
