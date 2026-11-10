import numpy as np

from fyp_humanoid.detection import HandDetection
from fyp_humanoid.normalization import PalmFrameNormalizer


def detection(points):
    return HandDetection(
        side="right",
        kp=np.asarray(points, dtype=np.float64),
        det_conf=1.0,
        bbox=np.zeros(4),
        kp2d=None,
    )


def test_palm_normalizer_centers_wrist_and_preserves_shape():
    points = np.zeros((21, 3))
    points[5] = [1.0, 0.0, 0.0]
    points[9] = [0.0, 1.0, 0.0]
    points[17] = [-1.0, 0.0, 0.0]
    points[20] = [0.0, 0.5, 0.5]

    normalized = PalmFrameNormalizer().transform(detection(points))

    assert normalized.shape == (21, 3)
    np.testing.assert_allclose(normalized[0], np.zeros(3))
    np.testing.assert_allclose(np.linalg.norm(normalized[20]), np.linalg.norm(points[20]))
