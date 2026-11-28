import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("cv2"); pytest.importorskip("plotly")
import cv2

from fyp_humanoid.viz import export_overlay_video, project_points, visualize
from fake_work import K


def _src(n=12, shift=0.0):
    hand = np.random.default_rng(0).normal(size=(21, 3)) * 0.03 + [shift, 0, 0.5]
    L = np.tile(hand, (n, 1, 1)); R = L + [0.1, 0, 0]
    L[3] = np.nan                                                # a missing frame
    return {"left": L, "right": R}


def test_project_points_masks_points_behind_camera():
    pts = np.array([[0.0, 0, 0.5], [0, 0, -0.5]] + [[0, 0, 1.0]] * 19)
    uv, ok = project_points(pts, K)
    assert ok[0] and not ok[1] and np.allclose(uv[0], K[:2, 2])


def test_visualize_builds_frames_with_stride_and_nan():
    fig = visualize({"GT": _src(), "pred": _src(shift=0.01)}, stride=2)
    assert len(fig.frames) == 6
    assert {t.name for t in fig.data if t.mode == "markers" and t.showlegend} == {"GT", "pred"}
    fig.frames[1]                                                # frame index 2 -> frame 3 is NaN-safe (stride skips it)
    with pytest.raises(AssertionError):
        visualize({"GT": _src(12), "pred": _src(10)})


def test_export_overlay_video_is_h264(tmp_path):
    n = 12
    frames = []
    for i in range(n):
        p = tmp_path / f"{i:05d}.jpg"
        cv2.imwrite(str(p), np.full((600, 840, 3), 40, np.uint8))
        frames.append(p)
    out = export_overlay_video(frames, {"GT": _src(n), "pred": _src(n, 0.02)}, K, tmp_path / "o.mp4", fps=30)
    assert out.exists() and out.stat().st_size > 1000
    if shutil.which("ffprobe"):
        info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                               "stream=codec_name,pix_fmt,nb_read_frames", "-of", "default=nw=1", str(out)],
                              capture_output=True, text=True).stdout
        assert "codec_name=h264" in info and "pix_fmt=yuv420p" in info and "nb_read_frames=12" in info
