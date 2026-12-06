import numpy as np

from demo.views import pose_sequence_html, pose_sequence_plot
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
