import json
from pathlib import Path

import numpy as np
import pytest

from hand_motion._core.demo.camera_track import (
    attach_world_frame,
    convention_check,
    load_camera_track,
    pose_at,
    to_camera_profile,
)
from hand_motion._core.demo.state import footage_signature
from hand_motion.config import CameraSettings
from hand_motion.sequence import JointSequence


def payload(times=(0, 33.333), states=(1, 1)):
    return {"format": "camera-tracker", "version": 1, "units": "metres", "up": "+Y",
            "width": 640, "height": 480, "fps": 30, "device": "test",
            "lens": [[0, 500, 500, 320, 240]],
            "frames": [[t, s, t / 1000, 0, 0, 0, 0, 0, 1]
                       for t, s in zip(times, states)]}


def test_parse_profile_and_interpolation():
    track = load_camera_track(json.dumps(payload()))
    assert track.size == (640, 480)
    assert np.allclose(track.K, [[500, 0, 320], [0, 500, 240], [0, 0, 1]])
    assert to_camera_profile(track)["K"] == track.K.tolist()
    rotations, position, valid = pose_at(track, [0, .0166665])
    assert valid.all()
    assert np.allclose(position[:, 0], [0, .0166665])
    assert np.allclose(rotations[0], np.diag([1, -1, -1]))
    assert CameraSettings(track=track).track is track


def test_no_extrapolation_and_tracking_gap():
    track = load_camera_track(json.dumps(payload((10, 40, 200), (1, 1, 0))))
    _, _, valid = pose_at(track, [0, .01, .02, .04])
    assert valid.tolist() == [False, True, True, False]


def test_append_world_arrays_preserves_camera_arrays(tmp_path):
    track_data = payload((0, 100), (1, 1))
    camera_track = load_camera_track(json.dumps(track_data))
    joints = np.zeros((2, 2, 21, 3), dtype=np.float32)
    joints[..., 2] = 1
    arrays = {"joints_camera": joints, "joints_raw_camera": joints.copy(),
              "wrist_rotation_camera": np.broadcast_to(np.eye(3), (2, 2, 3, 3)).copy(),
              "valid": np.ones((2, 2), bool), "meta": np.array(json.dumps({"coordinates": "camera"}))}
    path = tmp_path / "track.npz"
    np.savez_compressed(path, **arrays)
    attach_world_frame({"refined": str(path)}, camera_track, 2)
    with np.load(path, allow_pickle=False) as saved:
        assert np.array_equal(saved["joints_camera"], joints)
        assert saved["valid_world"].all()
        assert np.allclose(saved["camera_to_world"][:, 0, 0], 1)
        assert json.loads(saved["meta"].item())["coordinates"] == "camera"
        expected = joints * [1, -1, -1]
        expected[:, :, :, 0] += np.arange(2)[:, None, None] / 30
        assert np.allclose(saved["joints_world"], expected)


@pytest.mark.parametrize("change", [
    {"format": "other"}, {"version": 2}, {"units": "cm"}, {"up": "+Z"},
    {"lens": []}, {"lens": [[0, 500, 500, 320, 240], [1, 500, 500, 320, 240]]},
])
def test_rejects_invalid_metadata(change):
    data = payload()
    data.update(change)
    with pytest.raises(ValueError):
        load_camera_track(json.dumps(data))


def test_joint_sequence_save_load_optional_world_fields(tmp_path):
    joints = np.zeros((2, 2, 21, 3))
    base = {"joints_camera": joints, "timestamps": np.arange(2) / 30,
            "frame_indices": np.arange(2), "valid": np.ones((2, 2), bool),
            "available": np.ones((2, 2), bool), "confidence": np.ones((2, 2)), "metadata": {"x": 1}}
    for world in (False, True):
        fields = ({"joints_world": joints.copy(), "wrist_world": joints[:, :, 0].copy(),
                   "camera_to_world": np.broadcast_to(np.eye(4), (2, 4, 4)).copy(),
                   "camera_valid": np.ones(2, bool), "valid_world": np.ones((2, 2), bool)}
                  if world else {})
        source = JointSequence(**base, **fields)
        path = source.save(tmp_path / f"sequence-{world}.npz")
        restored = JointSequence.load(path)
        assert restored.has_world_frame is world
        assert restored.metadata == source.metadata
        assert np.array_equal(restored.joints_camera, joints)


def test_camera_settings_conflicts_and_tracker_identity():
    track = load_camera_track(json.dumps(payload()))
    with pytest.raises(ValueError, match="not more than one"):
        CameraSettings(intrinsics=np.eye(3), track=track)
    with pytest.raises(ValueError, match="sync_offset_s"):
        CameraSettings(sync_offset_s=1.1)
    base = footage_signature(b"video", 5, None)
    assert footage_signature(b"video", 5, None, camera_track=b"track") != base


def test_convention_check_warns_for_world_to_camera_opencv_pose():
    document = {
        "width": 640,
        "height": 480,
        "lens": [[0, 500, 500, 320, 240]],
        "frames": [
            [frame * 33.333, 1, 0, 0, 0, 0, 0, 0, 1]
            for frame in range(20)
        ],
        "points": np.tile([0.0, 0.0, 2.0], (107, 1)).tolist(),
    }
    result = convention_check(json.dumps(document))
    assert result["scores"]["world_to_camera/OpenCV"] == 107
    assert result["warning"] is not None


def test_convention_check_ignores_static_false_rival_score():
    translation_z = np.linspace(2.2, 4.0, 41)
    document = {
        "width": 640,
        "height": 480,
        "lens": [[0, 500, 500, 320, 240]],
        "frames": [
            [frame * 33.333, 1, 0, 0, z, 0, 0, 0, 1]
            for frame, z in enumerate(translation_z)
        ],
        "points": np.column_stack(
            [np.linspace(-0.4, 0.4, 834), np.zeros(834), np.full(834, 1.8)]
        ).tolist(),
    }
    result = convention_check(json.dumps(document))
    assert result["scores"]["camera_to_world/OpenGL"] == 834
    assert result["scores"]["world_to_camera/OpenCV"] == 834
    assert result["warning"] is None


def test_convention_check_real_tracker_fixture():
    fixture = Path(__file__).parent / "data/track_1.json"
    result = convention_check(fixture)
    assert result["warning"] is None
    assert result["scores"]["camera_to_world/OpenGL"] == 118
    assert footage_signature(b"video", 5, None, camera_track=b"track", sync_offset_s=.1) != \
        footage_signature(b"video", 5, None, camera_track=b"track", sync_offset_s=0.)
