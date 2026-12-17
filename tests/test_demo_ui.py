"""Optional Streamlit regression check for stale ground-truth video overlays."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from hand_motion._core.demo.state import projection_key


def test_projection_identity_includes_optional_hand_crop_inset(tmp_path):
    base = projection_key(tmp_path, ["refined"], False, 0, 10)
    explicitly_off = projection_key(tmp_path, ["refined"], False, 0, 10, show_hand_crop_inset=False)
    enabled = projection_key(tmp_path, ["refined"], False, 0, 10, show_hand_crop_inset=True)
    assert base == explicitly_off
    assert enabled != base


def test_replacing_reference_hides_previous_projected_video(tmp_path):
    n = 20
    joints = np.zeros((n, 2, 21, 3))
    joints[..., 2] = 0.5
    timestamps = np.arange(n) / 30
    exports = {}
    for method in ("raw", "refined"):
        path = tmp_path / f"{method}.npz"
        np.savez(
            path,
            joints_camera=joints,
            timestamps=timestamps,
            valid=np.ones((n, 2), bool),
            available=np.ones((n, 2), bool),
            frame_indices=np.arange(n),
        )
        exports[method] = str(path)
    reference = tmp_path / "reference.npz"
    np.savez(reference, joints_camera=joints, timestamps=timestamps)
    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "frames": n,
                "mode": "video",
                "source_name": "Synthetic UI fixture",
                "camera_calibrated": True,
                "K": np.eye(3).tolist(),
                "exports": exports,
            }
        )
    )
    video = tmp_path / "cached.mp4"
    video.write_bytes(b"synthetic cached video placeholder")
    token = projection_key(tmp_path, ["refined"], True, 0, n, (0, 1))
    demo = Path(__file__).resolve().parents[1] / "demo"
    script = (
        f"import sys\nsys.path.insert(0, {str(demo)!r})\n"
        f"from pathlib import Path\nfrom app import show_result\nshow_result(Path({str(tmp_path)!r}))"
    )
    app = AppTest.from_string(script)
    run_name = tmp_path.name
    app.session_state[f"clean_stage_gt_{run_name}"] = True
    app.session_state[f"stage_video_{run_name}"] = (f"{tmp_path}:{token}", str(video))
    app.run(timeout=30)
    assert not app.exception
    assert not any("prepare the projected video" in item.value.lower() for item in app.get("info"))
    original_time = reference.stat().st_mtime_ns
    np.savez(reference, joints_camera=joints + 0.001, timestamps=timestamps)
    os.utime(reference, ns=(original_time + 1_000_000, original_time + 1_000_000))
    app.run(timeout=30)
    assert not app.exception
    assert any("prepare the projected video" in item.value.lower() for item in app.get("info"))
