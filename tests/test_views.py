import numpy as np

from demo.views import diagnostic_figures, pose_sequence_html, pose_sequence_plot, support_states
from hand_motion._core.demo.demonstration import _anchor_pixels_to_box


def test_projection_anchor_centres_hand_in_detection_box():
    pixels = np.array([[10., 20.], [30., 40.]])
    box = np.array([100., 200., 200., 300.])
    anchored = _anchor_pixels_to_box(pixels, box)
    np.testing.assert_allclose(anchored.mean(axis=0), [150., 250.])
    np.testing.assert_allclose(np.ptp(anchored, axis=0).max(), 85.)


def test_pose_sequence_has_playback_slider_and_solid_hand_traces():
    joints = np.zeros((7, 2, 21, 3))
    joints[..., 2] = 1.
    joints[:, 0, :, 0] = np.arange(7)[:, None] * .01
    track = {"joints_camera": joints, "timestamps": np.arange(7) / 30}
    figure, frames, times, active = pose_sequence_plot({"raw": track}, (0, 1), False)
    assert len(frames) == len(times) == 3
    assert active == 0
    assert figure.layout.scene.uirevision == "hand-sequence-camera"
    assert figure.layout.uirevision == "hand-sequence"
    html = pose_sequence_html(figure, frames, times)
    assert "Plotly.restyle" in html
    assert "Plotly.relayout" in html
    assert "plotly_relayout" in html
    assert "pose-play" in html and "pose-pause" in html
    assert figure.data[0].line.dash in (None, "solid")
    assert figure.data[0].marker.symbol == "diamond"
    assert figure.data[1].marker.symbol == "circle"


def test_support_timeline_keeps_hand_states_separate():
    states = support_states(
        [0., 1 / 30, 2 / 30],
        [[True, True], [False, True], [False, False]],
        [[False, False], [True, False], [False, False]],
        [[True, True], [True, True], [False, True]],
        np.array([[[False], [False]], [[True], [False]], [[False], [True]]]),
    )
    assert states[0]["left"]["state"] == "detected"
    assert states[1]["left"]["state"] == "gap-filled"
    assert states[1]["left"]["occluded"]
    assert states[1]["right"]["state"] == "detected"
    assert states[2]["left"]["state"] == "unsupported"
    assert states[2]["right"]["state"] == "unsupported"


def test_support_timeline_rejects_misaligned_masks():
    with np.testing.assert_raises_regex(ValueError, "shape"):
        support_states([0., .03], [[True, False]], [[False, False]],
                       [[True, True], [True, True]])


def test_motion_diagnostics_separate_orientation_error_from_speed():
    frames = 4
    timestamps = np.arange(frames) / 30
    joints = np.zeros((frames, 2, 21, 3))
    joints[..., 2] = .5
    joints[:, :, 0, 0] = np.arange(frames)[:, None] * .01
    rotations = np.broadcast_to(np.eye(3), (frames, 2, 3, 3)).copy()
    track = {
        "joints_camera": joints,
        "root_rotation_camera_canonical": rotations,
    }
    reference = {
        "root_rotation_camera_canonical": rotations,
        "joints_camera": joints,
    }
    angle, speed = diagnostic_figures(
        {"raw": track, "refined": track}, timestamps, 0, reference)
    assert [trace.name for trace in angle.data] == ["Original WiLoR", "Combined refinement"]
    assert "yaxis2" not in angle.layout.to_plotly_json()
    assert [trace.name for trace in speed.data] == [
        "Original WiLoR", "Combined refinement", "Ground truth",
    ]
