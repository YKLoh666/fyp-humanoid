import numpy as np

from fyp_humanoid.backends.base import HandBackend
from fyp_humanoid.detection import HandDetection


class FixedBackend(HandBackend):
    def __init__(self, detections):
        self.detections = detections

    def detect(self, frame_rgb):
        return self.detections

    def default_normalizer(self):
        raise NotImplementedError


def detection(side, confidence):
    return HandDetection(
        side=side,
        kp=np.zeros((21, 3)),
        det_conf=confidence,
        bbox=np.zeros(4),
        kp2d=None,
    )


def test_predict_keeps_highest_confidence_detection_per_side():
    backend = FixedBackend([
        detection("right", 0.4),
        detection("right", 0.9),
        detection("left", 0.5),
    ])

    predictions = backend.predict(np.zeros((2, 2, 3), dtype=np.uint8))

    assert predictions["right"].det_conf == 0.9
    assert predictions["left"].det_conf == 0.5
