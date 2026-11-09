import numpy as np

from fyp_humanoid.arctic.dataset import crop_to_full, full_to_crop, gt_frame, image_number


def test_frame_offset_helpers_are_inverses() -> None:
    assert gt_frame(image_number(42, 3), 3) == 42


def test_crop_mapping_handles_float_points() -> None:
    bbox = np.array([100.0, 100.0, 2.0])
    points = np.array([[100.0, 100.0], [200.0, 200.0]])
    np.testing.assert_allclose(crop_to_full(full_to_crop(points, bbox), bbox), points)
