import numpy as np
import pytest
import torch

from fyp_humanoid.config import RefinementConfig
from fyp_humanoid.data import HaloDataset, Recording, prepare, relative, support_mask
from fyp_humanoid.evaluate import export
from fyp_humanoid.geometry import cam_to_world, world_to_cam
from fyp_humanoid.losses import objective
from fyp_humanoid.metrics import pose_metrics
from fyp_humanoid.model.tcn import build_model
from fyp_humanoid.train import predict


def recording(n=80):
    rng = np.random.default_rng(4)
    pose = rng.normal(0, 0.03, (n, 2, 21, 3)).astype(np.float32)
    pose += np.array([0, 0, 0.6], dtype=np.float32)
    return Recording(
        "s01",
        "test",
        "train",
        pose.copy(),
        pose.copy(),
        np.ones((n, 2), np.float32),
        np.arange(n) + 1,
        np.arange(n) / 30,
        np.tile(np.eye(3), (n, 1, 1)),
        np.eye(3),
        np.array([""] * n),
        {},
    )


def test_wrist_relative_size_and_mirroring():
    r = recording()
    ordinary, _ = relative(r.raw[:, 0])
    mirrored, _valid = relative(r.raw[:, 0], left=True)
    np.testing.assert_array_equal(mirrored[:, 0], 0)
    np.testing.assert_allclose(mirrored[..., 0], -ordinary[..., 0])
    np.testing.assert_allclose(np.linalg.norm(mirrored, axis=-1), np.linalg.norm(ordinary, axis=-1))
    r.raw[5, 0, 8, 2] = np.inf
    result = prepare(r, 0, RefinementConfig())
    assert not result["available"][5].any()
    assert result["gt_valid"][5].all()
    assert np.isfinite(result["features"]).all()


def test_joint_support_and_boundary_abstention():
    valid = np.ones((40, 21), bool)
    valid[:2] = False
    valid[7:10, 8] = False
    valid[15:30] = False
    valid[-2:] = False
    support = support_mask(valid, 15, 10)
    assert support[8, 8]
    assert not support[:2].any()
    assert not support[15:30].any()
    assert not support[-2:].any()
    assert support[8, 7]


def test_halo_padding_and_gt_masks():
    config = RefinementConfig(min_detections=1)
    dataset = HaloDataset([recording(20)], config)
    x, y, valid = dataset[0]
    assert x.shape == (61, 85) and y.shape == (31, 21, 3)
    assert not x[:15, 63:].any()
    assert not valid[20:].any()


def test_augmentation_masks_before_interpolation():
    r = recording()
    config = RefinementConfig(augmentation=True, gap_probability=1.0, joint_mask_probability=0.5)
    data = prepare(r, 0, config, np.random.default_rng(1))
    assert (~data["available"]).any()
    assert np.isfinite(data["features"]).all()
    assert np.all(data["features"][:, 63:84] == data["available"])
    assert np.all(data["features"][~data["available"][:, 0], 84] == 0)


def test_default_parameters_and_identity():
    config = RefinementConfig()
    model = build_model(config)
    assert sum(p.numel() for p in model.parameters()) == 216892
    x = torch.randn(2, 61, 85)
    y = model(x)
    assert y.shape == (2, 61, 21, 3)
    torch.testing.assert_close(y[:, :, 1:], x[:, :, 3:63].unflatten(-1, (20, 3)))
    assert not y[:, :, 0].any()


@pytest.mark.parametrize("field", [15, 31, 63])
def test_halo_chunk_and_sliding_equivalence(field):
    torch.manual_seed(42)
    config = RefinementConfig(receptive_field=field, hidden=8, dropout=0)
    model = build_model(config).eval()
    # Nonzero head is essential; a zero head cannot detect wrong context handling.
    torch.nn.init.normal_(model.output.weight, std=0.02)
    features = np.random.default_rng(3).normal(size=(87, 85)).astype(np.float32)
    full = predict(model, features, config, chunk_size=1000)
    chunks = predict(model, features, config, chunk_size=13)
    centres = predict(model, features, config, chunk_size=1)
    np.testing.assert_allclose(full, chunks, atol=2e-6)
    np.testing.assert_allclose(full, centres, atol=2e-6)


def test_nan_safe_masked_losses_and_gradients():
    config = RefinementConfig()
    p = torch.randn(2, 31, 21, 3, requires_grad=True)
    g = torch.randn_like(p)
    valid = torch.ones((2, 31, 21), dtype=torch.bool)
    g[0, 4] = float("nan")
    valid[0, 4] = False
    total, _ = objective(p, g, valid, config)
    total.backward()
    assert torch.isfinite(total)
    assert torch.isfinite(p.grad).all()
    empty, _ = objective(p, g, torch.zeros_like(valid), config)
    assert empty == 0


def test_metric_masks_and_world_camera_motion():
    n = 10
    angles = np.linspace(0, 0.5, n)
    rotations = np.stack(
        [[[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]] for a in angles]
    )
    world = np.ones((n, 21, 3)) * 0.01
    gt = np.zeros_like(world)
    camera = np.einsum("tji,tki->tjk", world, rotations)
    mask = np.ones((n, 21), bool)
    camera[4, 3] = np.nan
    result = pose_metrics(camera, gt, mask, rotations)
    assert result["velocity"] > 0
    assert result["world_velocity"] < 1e-8
    assert result["world_acceleration"] < 1e-6


def test_world_camera_roundtrip():
    rng = np.random.default_rng(2)
    points = rng.normal(size=(5, 21, 3))
    rotation = np.tile([[0, -1, 0], [1, 0, 0], [0, 0, 1]], (5, 1, 1))
    translation = rng.normal(size=(5, 3))
    camera = world_to_cam(points, rotation, translation, "w2c")
    np.testing.assert_allclose(
        cam_to_world(camera, rotation, translation, "w2c"), points, atol=1e-12
    )


def test_export_restores_hand_and_invalid_gaps(tmp_path):
    r = recording()
    r.raw[30:50, 0] = np.nan
    config = RefinementConfig(hidden=8, min_detections=1)
    model = build_model(config)
    path = export(r, model, config, tmp_path / "sequence.npz")
    with np.load(path) as result:
        assert result["joints_refined_relative"].shape == (80, 2, 21, 3)
        assert np.isnan(result["joints_refined_relative"][30:50, 0]).all()
        assert not result["output_valid_mask"][30:50, 0].any()
        raw, _ = relative(r.raw[:, 1])
        np.testing.assert_allclose(result["joints_refined_relative"][:, 1], raw, atol=1e-6)


def test_rotation_six_dimensional_roundtrip():
    from scipy.spatial.transform import Rotation

    from fyp_humanoid.geometry import rotation_6d_to_matrix, rotation_matrix_to_6d

    matrices = Rotation.from_rotvec([[0.2, 0.3, -0.4], [0.1, -0.4, 0.2]]).as_matrix()
    np.testing.assert_allclose(
        rotation_6d_to_matrix(rotation_matrix_to_6d(matrices)), matrices, atol=1e-9
    )


def test_partial_gt_and_bone_loss_do_not_propagate_nan():
    config = RefinementConfig()
    p = torch.zeros(1, 5, 21, 3, requires_grad=True)
    gt = torch.zeros_like(p)
    gt[:, 2, 8] = float("nan")
    valid = torch.ones((1, 5, 21), dtype=torch.bool)
    value, _parts = objective(p, gt, valid, config)
    value.backward()
    assert value == 0
    assert torch.isfinite(p.grad).all()


def test_smoothnet_chunk_equivalence():
    config = RefinementConfig(model="smoothnet", hidden=8, dropout=0)
    model = build_model(config).eval()
    x = np.random.default_rng(1).normal(size=(65, 85)).astype(np.float32)
    np.testing.assert_allclose(
        predict(model, x, config, 100), predict(model, x, config, 1), atol=1e-6
    )


def test_validation_matches_evaluation_recording_macro():
    from fyp_humanoid.evaluate import evaluate
    from fyp_humanoid.metrics import summarize
    from fyp_humanoid.train import validation_mpjpe

    r = recording()
    r.raw[:20, 0] = np.nan
    r.raw[20:, 0, 1:, 0] += 0.02
    config = RefinementConfig(hidden=8, min_detections=1)
    model = build_model(config).eval()
    score = validation_mpjpe(model, [r], config)
    rows, _ = evaluate([r], config, {"model": (model, config)})
    _, _, table, _ = summarize(rows)
    evaluated = table[(table.method == "model") & (table.subset == "common")].mpjpe20.iloc[0]
    assert score == pytest.approx(evaluated, abs=1e-5)


def test_coverage_keeps_excluded_tracks_in_denominator():
    from fyp_humanoid.evaluate import evaluate

    r = recording()
    r.raw[:, 0] = np.nan
    r.raw[:2, 0] = r.gt[:2, 0]
    _, counts = evaluate([r], RefinementConfig())
    left = next(row for row in counts if row["side"] == "left" and row["method"] == "linear")
    assert left["gt_frames"] == 80
    assert left["valid_outputs"] == 0
    assert not left["track_included"]


def test_paired_loader_checks_offset_mapping(tmp_path):
    import json

    from fyp_humanoid.config import Config
    from fyp_humanoid.data import load_recording

    r = recording(10)
    arrays = {
        "K": r.intrinsics,
        "cam_R": r.rotations,
        "frame_indices": r.frame_indices,
        "annotation_indices": r.frame_indices - 1,
        "timestamps": r.timestamps,
        "meta": json.dumps({"subject": "s01", "seq": "test", "split": "train", "ioi_offset": 1}),
    }
    for i, side in enumerate(("left", "right")):
        arrays[f"{side}_pred_cam"] = r.raw[:, i]
        arrays[f"{side}_gt_cam"] = r.gt[:, i]
        arrays[f"{side}_pred_conf"] = r.confidence[:, i]
    path = tmp_path / "test.npz"
    cfg = Config(data_root=tmp_path)
    np.savez(path, **arrays)
    loaded = load_recording(path, cfg)
    np.testing.assert_array_equal(loaded.frame_indices, r.frame_indices)
    arrays["annotation_indices"] += 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="offset"):
        load_recording(path, cfg)


def test_out_of_frame_is_not_physical_occlusion():
    from fyp_humanoid.evaluate import evaluate

    r = recording()
    r.visibility = np.zeros((80, 2, 21), dtype=np.int8)
    r.visibility_known = np.ones_like(r.visibility, dtype=bool)
    r.physical_occlusion = np.zeros_like(r.visibility, dtype=bool)
    rows, _ = evaluate([r], RefinementConfig())
    physical = [row for row in rows if row["subset"] == "physical_occluded"]
    assert physical and all(row["frames"] == 0 for row in physical)


def test_classical_polynomial_setting_is_applied():
    from fyp_humanoid.evaluate import classical

    r = recording()
    data = prepare(r, 1, RefinementConfig())
    quadratic = classical(data, "savgol", {"window": 7, "polyorder": 2})
    quartic = classical(data, "savgol", {"window": 7, "polyorder": 4})
    assert not np.allclose(quadratic[:, 1:], quartic[:, 1:])
    with pytest.raises(ValueError, match="polyorder"):
        classical(data, "savgol", {"window": 3, "polyorder": 4})


def test_optuna_selection_final_training_and_resume(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import yaml

    from fyp_humanoid import tuning

    calls = []

    def fake_fit(training, validation, config, destination):
        destination.mkdir(parents=True, exist_ok=False)
        score = float(config.lr * 1e6 + config.hidden)
        (destination / "best.pt").write_text(f"{config.model}:{score}")
        calls.append((config, destination))
        return score

    monkeypatch.setattr(tuning, "fit", fake_fit)
    train = [SimpleNamespace(key="s01/train")]
    val = [SimpleNamespace(key="s07/val")]
    config = RefinementConfig(epochs=1)
    results = tuning.tune_models(train, val, config, ["mk_tcn"], tmp_path, trials=2)
    assert len(calls) == 3  # two trials, then a fresh final training run
    chosen = yaml.safe_load((tmp_path / "selected/mk_tcn.yaml").read_text())
    assert chosen["hidden"] == calls[-1][0].hidden
    assert chosen["lr"] == calls[-1][0].lr
    assert calls[-1][1] == tmp_path / "mk_tcn"
    trial_scores = [c.lr * 1e6 + c.hidden for c, _ in calls[:-1]]
    assert results["mk_tcn"]["search_val_mpjpe20"] == min(trial_scores)
    assert (tmp_path / "best.pt").read_bytes() == (tmp_path / "mk_tcn/best.pt").read_bytes()
    assert json.loads((tmp_path / "best_model.json").read_text())["selection_split"] == "val"
    tuning.tune_models(train, val, config, ["mk_tcn"], tmp_path, trials=2)
    assert len(calls) == 3  # completed final runs are reused, not overwritten
    from dataclasses import replace

    with pytest.raises(ValueError, match="changed"):
        tuning.tune_models(train, val, replace(config, epochs=2), ["mk_tcn"], tmp_path, trials=2)
    assert yaml.safe_load((tmp_path / "selected/mk_tcn.yaml").read_text()) == chosen


def test_classical_tuning_score_matches_report():
    from fyp_humanoid.evaluate import evaluate
    from fyp_humanoid.metrics import summarize
    from fyp_humanoid.tuning import classical_score

    r = recording()
    r.raw[:20, 0] = np.nan
    config = RefinementConfig(min_detections=1)
    parameters = {"window": 9, "polyorder": 4}
    score = classical_score([r], config, "savgol", parameters)
    rows, _ = evaluate([r], config, filters={"savgol": parameters})
    _, _, summary, _ = summarize(rows)
    value = summary[(summary.method == "savgol") & (summary.subset == "common")].mpjpe20.iloc[0]
    assert score == pytest.approx(value)
