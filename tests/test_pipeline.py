import cv2
import numpy as np

from fyp_humanoid.arctic.images import ImageSequence
from fyp_humanoid.backends.base import HandBackend
from fyp_humanoid.estimator import HandEstimator


class EmptyBackend(HandBackend):
    name = "empty"

    def detect(self, frame_rgb):
        return []

    def default_normalizer(self):
        raise NotImplementedError


def test_estimator_preserves_image_frame_ids(tmp_path) -> None:
    paths = []
    for index in range(2):
        path = tmp_path / f"{index}.jpg"
        cv2.imwrite(str(path), np.zeros((8, 10, 3), dtype=np.uint8))
        paths.append(path)

    source = ImageSequence(paths, frame_ids=[10, 12])
    result = HandEstimator(EmptyBackend()).run(source)

    assert len(result) == 2
    assert result.meta["frames"] == [10, 12]
