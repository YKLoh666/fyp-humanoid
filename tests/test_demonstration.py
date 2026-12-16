"""Matched-support metrics and independent-reference input contracts for both demo modes."""

import io
import json

import numpy as np
import pytest

from hand_motion._core.demo import demonstration
from hand_motion._core.demo.demonstration import (
    _draw_viva_diagnostics,
    attach_reference,
    compare_metrics,
    dataset_model,
)
from hand_motion._core.demo.state import footage_signature


def tracks_and_reference():
    rng = np.random.default_rng(8)
    truth = rng.normal(0, .02, (20, 2, 21, 3))
    truth[..., 2] += .5
    available = np.ones((20, 2), bool)
    available[5:7] = False
    supported = np.ones((20, 2), bool)
    tracks = {}
    for method, offset in (("raw", .02), ("structured_init", .01), ("refined", .005)):
        valid = available.copy() if method == "raw" else supported.copy()
        joints = truth + np.array([offset, 0, 0])
        joints[~valid] = np.nan
        tracks[method] = {"joints_camera": joints, "valid": valid, "available": available,
                          "timestamps": np.arange(20) / 30, "frame_indices": np.arange(20)}
    reference = {"joints_camera": truth, "timestamps": np.arange(20) / 30}
    return tracks, reference


def test_hand_crop_inset_is_optional_and_independent_of_reference_tethers():
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    prediction = np.zeros((2, 21, 3), dtype=float)
    boxes = np.array([[40., 30., 80., 70.], [np.nan] * 4])
    hidden = _draw_viva_diagnostics(
        image, prediction, None, np.eye(3), boxes, (0, 1), False)
    visible = _draw_viva_diagnostics(
        image, prediction, None, np.eye(3), boxes, (0, 1), False,
        show_hand_crop_inset=True)
    np.testing.assert_array_equal(hidden, image)
    assert np.any(visible != image)


def test_metrics_use_matched_support_and_preserve_constant_offset_derivatives():
    tracks, reference = tracks_and_reference()
    tracks["structured_init"]["valid"][12] = False
    table, detail, _ = compare_metrics(tracks, reference, min_detections=1)
    assert (detail["Matched frames"] == 17).all()
    assert (table["Matched frames"] == 34).all()
    final = table.set_index("method").loc["refined"]
    assert final.wrist_mm == pytest.approx(5.)
    assert final.wrist_acceleration == pytest.approx(0., abs=1e-8)
    assert final.mpjpe20 == pytest.approx(0., abs=1e-8)
    gaps, _, _ = compare_metrics(tracks, reference, subset="gaps", min_detections=1)
    assert "raw" not in gaps.method.tolist()
    assert (gaps["Matched frames"] == 4).all()


def test_reference_free_mode_never_reports_accuracy():
    tracks, _ = tracks_and_reference()
    table, detail, coverage = compare_metrics(tracks, None)
    assert table.empty and detail.empty
    assert len(coverage) == 6
    assert coverage[coverage.method == "refined"]["Filled frames"].tolist() == [2, 2]


def test_uploaded_reference_requires_exact_time_and_coordinate_contract(tmp_path):
    tracks, reference = tracks_and_reference()
    paths = {}
    for method, track in tracks.items():
        path = tmp_path / f"{method}.npz"
        np.savez(path, **track)
        paths[method] = str(path)
    (tmp_path / "run.json").write_text(json.dumps({"exports": paths}))

    def archive(times, unit="metre"):
        buffer = io.BytesIO()
        np.savez(buffer, joints_camera=reference["joints_camera"], timestamps=times,
                 meta=json.dumps({"unit": unit, "coordinates": "camera", "joint_order": "openpose21"}))
        buffer.seek(0)
        return buffer

    with pytest.raises(ValueError, match="timestamps"):
        attach_reference(tmp_path, archive(reference["timestamps"] + .001))
    with pytest.raises(ValueError, match="metre"):
        attach_reference(tmp_path, archive(reference["timestamps"], unit="millimetre"))
    assert not (tmp_path / "reference.npz").exists()
    attach_reference(tmp_path, archive(reference["timestamps"]))
    assert json.loads((tmp_path / "run.json").read_text())["ground_truth_available"] is True


def test_dataset_routing_requires_unique_held_out_fold(tmp_path):
    for number, split in ((1, "train"), (2, "test")):
        folder = tmp_path / f"fold_{number}"
        folder.mkdir()
        (folder / "splits.json").write_text(json.dumps({"s06/clip": split}))
    assert dataset_model("s06/clip", tmp_path).name == "fold_2"
    (tmp_path / "fold_1/splits.json").write_text(json.dumps({"s06/clip": "test"}))
    with pytest.raises(ValueError, match="unique"):
        dataset_model("s06/clip", tmp_path)


def test_dataset_preview_does_not_require_historical_protocol_source_hashes(tmp_path, monkeypatch):
    model = tmp_path / "fold_1"
    (model / "models").mkdir(parents=True)
    (model / "tuning").mkdir()
    recording = type("RecordingStub", (), {
        "key": "s06/clip", "raw": np.zeros((2, 2, 21, 3)), "intrinsics": np.eye(3),
        "gt": np.zeros((2, 2, 21, 3)), "timestamps": np.arange(2) / 30,
        "frame_indices": np.arange(2), "rotations": None, "image_paths": np.array(["", ""]),
    })()
    monkeypatch.setattr(demonstration, "load_recording", lambda path: recording)
    monkeypatch.setattr(demonstration, "dataset_model", lambda key: model)
    monkeypatch.setattr(demonstration, "export_methods", lambda *args, **kwargs: {"raw": "raw.npz"})
    monkeypatch.setattr(demonstration, "verify_policy",
                        lambda *args, **kwargs: pytest.fail("historical protocol verification called"))
    result = demonstration.prepare_dataset("unused.npz", output_root=tmp_path / "runs")
    metadata = json.loads((result / "run.json").read_text())
    assert metadata["source_name"] == recording.key


def test_footage_result_identity_tracks_inputs_and_active_camera_settings():
    base = footage_signature(b"video", 10, None, 60)
    assert base != footage_signature(b"other video", 10, None, 60)
    assert base != footage_signature(b"video", 5, None, 60)
    assert base != footage_signature(b"video", 10, None, 90)
    profile = {"K": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
    assert footage_signature(b"video", 10, profile, 60) == footage_signature(b"video", 10, profile, 90)
