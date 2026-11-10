import json

import cv2
import numpy as np

from fyp_humanoid.arctic import ArcticDataset
from fyp_humanoid.arctic.core import MANO_TO_OPENPOSE
from fyp_humanoid.detection import HandDetection
from fyp_humanoid.evaluation import evaluate
from fyp_humanoid.sequence import HandSequence


def openpose_joints(frame_offset: float = 0.0) -> np.ndarray:
    joints = np.zeros((21, 3), dtype=np.float64)
    joints[:, 0] = np.arange(21) * 0.01 + frame_offset
    joints[5] = [1.0 + frame_offset, 0.0, 0.0]
    joints[9] = [0.0, 1.0 + frame_offset, 0.0]
    joints[17] = [-1.0 + frame_offset, 0.0, 0.0]
    joints[:, 2] += 1.0
    return joints


def write_fixture(root) -> np.ndarray:
    (root / "splits").mkdir()
    (root / "meta").mkdir()
    image_dir = root / "images" / "s01" / "demo" / "1"
    image_dir.mkdir(parents=True)
    for frame in (100, 101):
        image = image_dir / f"{frame:05d}.jpg"
        assert cv2.imwrite(str(image), np.zeros((8, 10, 3), dtype=np.uint8))

    raw_joints = []
    image_points = []
    for frame in range(2):
        openpose = openpose_joints(frame * 0.1)
        raw = np.empty_like(openpose)
        raw[MANO_TO_OPENPOSE] = openpose
        raw_joints.append(raw)
        image_points.append(np.zeros((21, 2), dtype=np.float64))

    data = {
        "cam_coord": {"joints.right": np.stack(
            [np.zeros_like(raw_joints), np.asarray(raw_joints)], axis=1
        )},
        "2d": {"joints.right": np.stack(
            [np.zeros_like(image_points), np.asarray(image_points)], axis=1
        )},
        "bbox": np.tile(np.array([4.0, 4.0, 1.0]), (2, 2, 1)),
        "is_valid": np.ones((2, 2), dtype=bool),
        "left_valid": np.zeros((2, 2), dtype=bool),
    }
    split = {
        "data_dict": {"s01/demo": data},
        "imgnames": np.array([
            "images/s01/demo/1/00100.jpg",
            "images/s01/demo/1/00101.jpg",
        ]),
    }
    np.save(root / "splits" / "demo.npy", split, allow_pickle=True)
    (root / "meta" / "misc.json").write_text(json.dumps({"s01": {"ioi_offset": 100}}))
    return np.asarray(raw_joints)


def test_fixture_loads_sequence_maps_frames_and_evaluates(tmp_path):
    write_fixture(tmp_path)
    dataset = ArcticDataset(tmp_path, "demo", view=1, prefer="full")

    assert dataset.sequences == ["s01/demo"]
    sequence = dataset.sequence("s01/demo")
    assert sequence.available_frames() == [0, 1]
    assert [sequence.image(frame).path.name for frame in [0, 1]] == ["00100.jpg", "00101.jpg"]

    ground_truth = sequence.gt_sequence(scale=1.0)
    assert ground_truth.meta["frames"] == [0, 1]
    assert ground_truth.frames[0]["right"].kp.shape == (21, 3)

    prediction_frames = []
    for frame in ground_truth.frames:
        detection = frame["right"]
        prediction_frames.append({
            "right": HandDetection(
                side="right",
                kp=detection.kp.copy(),
                det_conf=0.9,
                bbox=detection.bbox.copy(),
                kp2d=detection.kp2d.copy(),
            )
        })
    prediction = HandSequence(
        "fixture",
        ground_truth.fps,
        ground_truth.size,
        prediction_frames,
        {"frames": [0, 1]},
    )

    result = evaluate(prediction, ground_truth)

    assert result["right"]["n_matched"] == 2
    assert result["right"]["mpjpe_root"] == 0.0
