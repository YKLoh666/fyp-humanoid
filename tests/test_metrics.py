import numpy as np

from fyp_humanoid.evaluation.metrics import evaluate, reprojection_error
from fyp_humanoid.pipeline import HandSequence, WiLoRDetection


def _sequence() -> HandSequence:
    frames = []
    for _ in range(3):
        keypoints = np.zeros((21, 3), dtype=np.float32)
        keypoints[:, 0] = np.arange(21) * 0.01
        keypoints[9, 1] = 0.1
        keypoints[5, 1] = 0.05
        keypoints[17, 1] = -0.05
        keypoints[:, 2] = 1.0
        frames.append(
            {
                "right": WiLoRDetection(
                    side="right",
                    kp=keypoints,
                    det_conf=0.9,
                    bbox=np.ones(4, dtype=np.float32),
                    kp2d=keypoints[:, :2],
                    betas=np.zeros(10, dtype=np.float32),
                    global_orient=np.zeros(3, dtype=np.float32),
                    hand_pose=np.zeros((15, 3), dtype=np.float32),
                    cam_t=np.zeros(3, dtype=np.float32),
                    focal=500.0,
                )
            }
        )
    return HandSequence("test", 30.0, (640, 480), frames, {"frames": [0, 1, 2]})


def test_identical_sequences_have_zero_error() -> None:
    sequence = _sequence()

    assert evaluate(sequence, sequence)["right"]["mpjpe_root"] == 0.0
    assert reprojection_error(sequence)["n"] == 3


def test_camera_metrics_require_calibrated_camera_space() -> None:
    sequence = _sequence()

    raw_result = evaluate(sequence, sequence)["right"]
    assert "wrist_z_camera" not in raw_result
    assert "wrist_z_virtual" in raw_result

    sequence.meta["camera_space"] = "calibrated"
    calibrated_result = evaluate(sequence, sequence)["right"]
    assert calibrated_result["mpjpe_camera"] == 0.0
    assert calibrated_result["wrist_xyz_camera"] == 0.0
    assert calibrated_result["wrist_z_camera"] == 0.0


def test_evaluate_reports_known_root_relative_error() -> None:
    ground_truth = _sequence()
    prediction = _sequence()
    prediction.frames[0]["right"].kp[1, 0] += 0.01

    result = evaluate(prediction, ground_truth)["right"]

    assert result["n_matched"] == 3
    np.testing.assert_allclose(result["mpjpe_root"], 10.0 / 63.0)


def test_min_confidence_excludes_low_confidence_predictions() -> None:
    ground_truth = _sequence()
    prediction = _sequence()
    prediction.frames[1]["right"].det_conf = 0.2

    result = evaluate(prediction, ground_truth, min_conf=0.5)["right"]

    assert result["n_gt"] == 3
    assert result["n_matched"] == 2
    np.testing.assert_allclose(result["recall"], 2 / 3)


def test_evaluate_rejects_different_sequence_lengths() -> None:
    prediction = _sequence()
    ground_truth = _sequence()
    ground_truth.frames.pop()

    with np.testing.assert_raises_regex(ValueError, "length mismatch"):
        evaluate(prediction, ground_truth)


def test_sequence_round_trip_preserves_wilor_data(tmp_path) -> None:
    sequence = _sequence()
    path = tmp_path / "prediction"
    sequence.save(path)

    loaded = HandSequence.load(path)

    assert loaded.meta == sequence.meta
    np.testing.assert_allclose(loaded.kp_raw("right"), sequence.kp_raw("right"))
    assert loaded.frames[0]["right"].focal == 500.0
