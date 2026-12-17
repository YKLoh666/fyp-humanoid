"""Regressions for independent geometry and movement refinement."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from hand_motion._core.config import MotionConfig
from hand_motion._core.refinement import pipeline
from hand_motion._core.refinement.neural import loss


def test_centered_wrist_loss_ignores_constant_offset_and_has_finite_gradient():
    torch.manual_seed(42)
    local = torch.randn(2, 31, 21, 3)
    wrist = torch.randn(2, 31, 3, requires_grad=True)
    gt = torch.randn(2, 31, 21, 3)
    valid = torch.ones(2, 31, dtype=torch.bool)
    gt[0, 7] = float("nan")
    delta = torch.zeros(2, 31, 3)
    before = loss(local, wrist, gt, valid, delta, "wrist")
    after = loss(local, wrist + torch.tensor([0.1, -0.2, 0.3]), gt, valid, delta, "wrist")
    torch.testing.assert_close(before, after)
    before.backward()
    assert torch.isfinite(wrist.grad).all()
    assert wrist.grad[0, 7].abs().sum() == 0


def test_assembly_preserves_selected_pose_and_wrist_without_gt(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    pose = rng.normal(size=(12, 21, 3))
    wrist = rng.normal(size=(12, 21, 3))
    for stage in ("orientation", "wrist"):
        path = tmp_path / stage / "best.pt"
        path.parent.mkdir(parents=True)
        path.touch()
    motion = MotionConfig()
    monkeypatch.setattr(pipeline, "mano_digest", lambda: "asset")

    def checkpoint(path, modified):
        stage = "orientation" if "/orientation/" in path else "wrist"
        return (
            SimpleNamespace(stage=stage),
            None,
            {
                "motion_config": asdict(motion),
                "mano_sha256": "asset",
                "neural_config": {"objective": stage},
            },
        )

    monkeypatch.setattr(pipeline, "checkpoint", checkpoint)
    monkeypatch.setattr(pipeline, "prepare", lambda *args: ({"features": []}, {}))
    monkeypatch.setattr(
        pipeline,
        "infer_prepared",
        lambda data, model, decoder: {
            "joints": pose if model.stage == "orientation" else wrist,
            "rotations": "selected pose rotations",
        },
    )
    out = pipeline.predict_pipeline(None, 0, motion, "refined", tmp_path / "policy.json")
    np.testing.assert_allclose(out["joints"] - out["joints"][:, :1], pose - pose[:, :1])
    np.testing.assert_allclose(out["joints"][:, 0], wrist[:, 0])
    assert out["rotations"] == "selected pose rotations"


def test_wrist_selection_rejects_motion_suppression_and_position_drift():
    ref = {
        "mpjpe20": 20.0,
        "bone_error": 1.0,
        "aperture_mm": 9.0,
        "wrist_mm": 40.0,
        "wrist_velocity": 100.0,
        "wrist_acceleration": 1000.0,
        "wrist_speed_ratio": 1.0,
    }
    candidate = {**ref, "wrist_velocity": 80.0, "wrist_acceleration": 900.0}
    assert pipeline.selection_score(candidate, ref, "wrist")[1]
    assert not pipeline.selection_score({**candidate, "wrist_speed_ratio": 0.8}, ref, "wrist")[1]
    assert not pipeline.selection_score({**candidate, "wrist_mm": 41.0}, ref, "wrist")[1]
    assert not pipeline.selection_score({**candidate, "wrist_speed_ratio": np.nan}, ref, "wrist")[1]


def test_policy_paths_rebase_legacy_and_current_script_locations(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    policy = tmp_path / "models" / "policy.json"
    legacy = pipeline._policy_artifact_path("/old/checkout/scripts/06_cross_subject.py", policy)
    current = pipeline._policy_artifact_path(
        "/checkout/scripts/analysis/occlusion_analysis.py", policy
    )
    assert legacy == repository / "scripts/pipeline/06_cross_subject.py"
    assert current == repository / "scripts/analysis/occlusion_analysis.py"
