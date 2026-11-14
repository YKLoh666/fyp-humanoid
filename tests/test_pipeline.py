import cv2
import numpy as np

from fyp_humanoid.arctic.images import ImageSequence
from fyp_humanoid.backends.base import HandBackend
from fyp_humanoid.detection import HandDetection
from fyp_humanoid.estimator import HandEstimator
from fyp_humanoid.normalization import PalmFrameNormalizer
from fyp_humanoid.sequence import HandSequence


class EmptyBackend(HandBackend):
    name = "empty"

    def detect(self, frame_rgb):
        return []

    def default_normalizer(self):
        raise NotImplementedError


class OneHandOnFirstFrame(HandBackend):
    name = "fixture"

    def __init__(self):
        self.calls = 0

    def detect(self, frame_rgb):
        self.calls += 1
        if self.calls > 1:
            return []
        return [HandDetection(
            side="right",
            kp=np.zeros((21, 3)),
            det_conf=0.8,
            bbox=np.zeros(4),
            kp2d=None,
        )]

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
    np.testing.assert_array_equal(result.timing["frame_id"], [10, 12])
    np.testing.assert_allclose(result.timing["timestamp_s"], [10 / 30, 12 / 30])
    assert len(result.timing["inference_ms"]) == 2
    assert result.timing_summary()["decoded_frames"] == 2
    assert result.timing_summary()["dropped_frames"] == 0


def test_estimator_keeps_missing_detections_on_their_frame(tmp_path):
    paths = []
    for index in range(2):
        path = tmp_path / f"{index}.png"
        cv2.imwrite(str(path), np.zeros((8, 10, 3), dtype=np.uint8))
        paths.append(path)

    result = HandEstimator(OneHandOnFirstFrame()).run(
        ImageSequence(paths, frame_ids=[10, 12])
    )

    assert len(result) == 2
    assert result.meta["frames"] == [10, 12]
    assert result.frames[0]["right"].det_conf == 0.8
    assert result.frames[1] == {}


def test_timing_survives_sequence_round_trip(tmp_path) -> None:
    paths = []
    for index in range(2):
        path = tmp_path / f"{index}.jpg"
        cv2.imwrite(str(path), np.zeros((8, 10, 3), dtype=np.uint8))
        paths.append(path)

    result = HandEstimator(EmptyBackend()).run(ImageSequence(paths, frame_ids=[10, 12]))
    output = tmp_path / "saved"
    result.save(output)
    loaded = result.load(output)

    np.testing.assert_array_equal(loaded.timing["frame_id"], [10, 12])
    np.testing.assert_allclose(loaded.timing["timestamp_s"], result.timing["timestamp_s"])
    np.testing.assert_allclose(loaded.timing["inference_ms"], result.timing["inference_ms"])
    assert loaded.timing_summary()["decoded_frames"] == 2


def test_pose_export_is_model_independent(tmp_path) -> None:
    points = np.zeros((21, 3), dtype=np.float32)
    points[5] = [0.04, 0.03, 0.0]
    points[9] = [0.0, 0.05, 0.0]
    points[17] = [-0.04, 0.03, 0.0]
    detection = HandDetection("right", points, 0.8, np.zeros(4), None)
    sequence = HandSequence("fixture", 30.0, (10, 8), [{"right": detection}],
                            {"frames": [12]})

    output = tmp_path / "pose"
    sequence.save_pose(output, PalmFrameNormalizer())

    with np.load(output / "pose.npz") as saved:
        assert saved["right_pose_local"].shape == (1, 21, 3)
        np.testing.assert_array_equal(saved["frame_id"], [12])
        assert saved["right_valid"].tolist() == [True]
        assert "right_kp_raw" not in saved.files
