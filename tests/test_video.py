"""Input-coordinate and missing-hand contracts for GT-free recordings."""

import numpy as np
import pytest

from hand_motion._core.data.extract import extract_arrays
from hand_motion._core.demo.state import footage_signature
from hand_motion._core.demo.video import boxes_from_detections, camera_matrix, make_recording


def test_calibration_resizes_without_changing_projection_rays():
    original = np.array([[1100., 0, 640], [0, 1080, 360], [0, 0, 1]])
    resized = camera_matrix(960, 540, original_k=original, original_size=(1280, 720))
    ray = np.array([.2, -.1, 1])
    np.testing.assert_allclose(resized @ ray, (original @ ray) * [.75, .75, 1])
    assumed = camera_matrix(1280, 720, horizontal_fov=60)
    assert np.degrees(2 * np.arctan(640 / assumed[0, 0])) == pytest.approx(60)


@pytest.mark.parametrize("k", [np.eye(2), np.diag([-1, 1, 1]),
                             [[1, .1, 0], [0, 1, 0], [0, 0, 1]],
                             [[1, 0, 0], [.1, 1, 0], [0, 0, 1]]])
def test_invalid_intrinsics_are_rejected(k):
    with pytest.raises(ValueError, match="intrinsic matrix"):
        camera_matrix(960, 540, original_k=k, original_size=(1280, 720))


def test_video_adapter_preserves_wilor_conventions_and_missing_hand():
    k = camera_matrix(640, 480)
    detection = {
        "box": np.array([100, 120, 260, 290]), "conf": .9, "is_right": False,
        "cam": np.array([1., .1, .2]), "kp3d": np.arange(63).reshape(21, 3) / 1000.,
        "global_orient": np.array([.1, .2, .3]),
        "hand_pose": np.full((15, 3), .2), "betas": np.zeros(10),
    }
    detections = [[detection], [], [detection]]
    recording = make_recording(detections, k)
    expected = extract_arrays(detections, k, 2.5, 1.)["left"]["joints_cam"]
    np.testing.assert_allclose(recording.raw[:, 0], expected, rtol=1e-6)
    np.testing.assert_allclose(recording.pose[0, 0, 0], [.1, -.2, -.3])
    assert np.isnan(recording.raw[:, 1]).all()
    assert np.isnan(recording.raw[1]).all()
    assert np.isnan(recording.gt).all()
    assert recording.rotations is None
    assert recording.split == "inference"
    boxes = boxes_from_detections(detections)
    np.testing.assert_array_equal(boxes[0, 0], detection["box"])
    assert np.isnan(boxes[1]).all()
    np.testing.assert_allclose(np.diff(recording.timestamps), 1 / 30)
    np.testing.assert_array_equal(recording.frame_indices, [0, 1, 2])


def test_footage_signature_includes_hand_confidence_threshold():
    payload = b"video"
    low = footage_signature(payload, 10, None, 60, .3)
    high = footage_signature(payload, 10, None, 60, .7)
    assert low != high


def test_empty_recording_is_rejected():
    with pytest.raises(ValueError, match="no decoded frames"):
        make_recording([], camera_matrix(640, 480))
