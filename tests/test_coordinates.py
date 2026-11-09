import numpy as np

from fyp_humanoid.arctic.dataset import crop_to_full, full_to_crop


def test_crop_coordinate_round_trip() -> None:
    points = np.array([[10.0, 20.0], [100.0, 200.0]])
    bbox = np.array([5.0, 15.0, 205.0, 315.0])

    np.testing.assert_allclose(crop_to_full(full_to_crop(points, bbox), bbox), points)
