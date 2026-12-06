"""Synthetic recovery and camera-profile compatibility checks without a physical camera."""

import cv2
import numpy as np
import pytest

from hand_motion._core.demo.calibration import (
    calibrate_camera,
    checkerboard_svg,
    detect_board,
    is_duplicate,
    profile_for_video,
)


def synthetic_views():
    rng = np.random.default_rng(7)
    k = np.array([[920., 0, 640], [0, 910, 360], [0, 0, 1]])
    board = np.zeros((54, 3), np.float32)
    board[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2) * .025
    views = []
    for i in range(18):
        rotation = np.array([(-1 if i % 2 else 1) * (.15 + i % 3 * .1),
                             (-1 if i % 3 else 1) * .3, .06 * (i % 4)])
        translation = np.array([-.25 + (i % 3) * .15, -.15 + (i % 4) * .09, .75 + (i % 2) * .1])
        points = cv2.projectPoints(board, rotation, translation, k, np.zeros(5))[0]
        views.append((points + rng.normal(0, .08, points.shape)).astype(np.float32))
    return k, views


def test_synthetic_calibration_recovers_focal_length():
    k, views = synthetic_views()
    profile = calibrate_camera(views, (1280, 720))
    np.testing.assert_allclose(np.diag(profile["K"])[:2], np.diag(k)[:2], rtol=.015)
    assert profile["calibration"]["rms_pixels"] < .2
    assert profile["calibration"]["tilt_spread_degrees"] >= 15
    assert profile["image_size"] == [1280, 720]
    assert len(profile["distortion"]) == 5


def test_calibration_requires_view_count_and_spatial_diversity():
    _, views = synthetic_views()
    with pytest.raises(ValueError, match="Collect"):
        calibrate_camera(views[:3], (1280, 720))
    with pytest.raises(ValueError, match="Move the board"):
        calibrate_camera([views[0]] * 12, (1280, 720))
    assert is_duplicate(views[0], [views[0][::-1]], (1280, 720))


def test_checkerboard_detection_and_missing_pattern_feedback():
    image = np.full((660, 900, 3), 255, np.uint8)
    for y in range(7):
        for x in range(10):
            if (x + y) % 2 == 0:
                image[50 + y * 80:50 + (y + 1) * 80, 50 + x * 80:50 + (x + 1) * 80] = 0
    corners, preview = detect_board(image)
    assert corners.shape == (54, 1, 2)
    assert preview.shape[1] == 360
    with pytest.raises(ValueError, match="Board not found"):
        detect_board(np.full_like(image, 255))
    assert 'width="270.0mm"' in checkerboard_svg()


def test_profile_resolution_scaling_and_crop_rejection():
    profile = {"K": [[900, 0, 640], [0, 900, 360], [0, 0, 1]],
               "image_size": [1280, 720], "distortion": [.1, -.05, 0, 0, 0]}
    k, distortion = profile_for_video(profile, (640, 360))
    assert k[0, 0] == 450
    assert k[0, 2] == 320
    assert distortion[0] == .1
    with pytest.raises(ValueError, match="aspect ratio"):
        profile_for_video(profile, (640, 480))
    with pytest.raises(TypeError, match="JSON object"):
        profile_for_video([], (1280, 720))
    with pytest.raises(ValueError, match="fisheye"):
        profile_for_video({**profile, "model": "fisheye"}, (1280, 720))
