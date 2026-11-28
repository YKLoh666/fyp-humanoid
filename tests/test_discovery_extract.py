import json

import numpy as np
import pytest

from fyp_humanoid.arctic.discovery import (discover_sequences, freeze_splits, pick_order, select_sequences, _task)
from fyp_humanoid.config import Config
from fyp_humanoid.extract import extract_arrays, select_hands


def _fake_arctic(root, layout):
    for subj, names in layout.items():
        (root / "raw_seqs" / subj).mkdir(parents=True)
        for name in names:
            (root / "raw_seqs" / subj / f"{name}.mano.npy").write_bytes(b"x")
            (root / "raw_seqs" / subj / f"{name}.egocam.dist.npy").write_bytes(b"x")
            img = root / "cropped_images" / subj / name / "0"
            img.mkdir(parents=True)
            for i in range(3):
                (img / f"{i:05d}.jpg").write_bytes(b"x")


@pytest.fixture
def cfg(tmp_path):
    layout = {"s01": ["box_grab_01", "box_use_01", "box_use_02", "laptop_use_01", "ketchup_grab_01"],
              "s05": ["box_grab_01", "box_use_01"], "s09": ["box_grab_01"], "s03": ["box_grab_01"]}
    _fake_arctic(tmp_path / "data", layout)
    (tmp_path / "data" / "raw_seqs" / "s09" / "orphan.mano.npy").write_bytes(b"x")          # no ego/images
    return Config(data_root=tmp_path / "data", work_dir=tmp_path / "work", cap_per_subject=3)


def test_discovery_splits_and_problems(cfg):
    seqs, problems = discover_sequences(cfg)
    by = {q.key: q.split for q in seqs}
    assert by["s01/box_use_01"] == "train" and by["s05/box_grab_01"] == "test" and by["s09/box_grab_01"] == "val"
    assert "s03/box_grab_01" not in by and any("s03" in k and "not assigned" in why for k, why in problems)
    assert any(k == "s09/orphan" for k, _ in problems)
    assert all(q.n_img == 3 for q in seqs)


def test_task_grouping():
    assert _task("box_grab_01") == "box_grab" and _task("microwave_use_01_retake") == "microwave_use"


def test_pick_order_is_diverse_and_stable(cfg):
    seqs, _ = discover_sequences(cfg)
    rank = pick_order(seqs)
    s01 = sorted([q for q in seqs if q.subject == "s01"], key=lambda q: rank[q.key])
    assert len({_task(q.name) for q in s01[:4]}) == 4                         # first four picks cover four tasks
    assert pick_order(seqs) == rank


def test_selection_cap_shard_and_dry_run(cfg):
    seqs, _ = discover_sequences(cfg)
    sel = select_sequences(cfg, seqs)
    assert sum(q.subject == "s01" for q in sel) == 3
    parts = [select_sequences(cfg.replace(shard=(i, 2)), seqs) for i in range(2)]
    assert {q.key for q in parts[0]}.isdisjoint({q.key for q in parts[1]})
    assert {q.key for q in parts[0] + parts[1]} == {q.key for q in sel}
    assert len(select_sequences(cfg.replace(max_seqs=2), seqs)) == 2


def test_freeze_splits_detects_changes(cfg):
    seqs, _ = discover_sequences(cfg)
    freeze_splits(cfg, seqs)
    freeze_splits(cfg, seqs)                                                  # idempotent
    moved = cfg.replace(train_subjects=("s05",), test_subjects=("s01",), val_subjects=("s09",))
    seqs2, _ = discover_sequences(moved)
    with pytest.raises(AssertionError):
        freeze_splits(moved, seqs2)


def _det(conf, is_right, kp_offset=0.0):
    return {"box": np.array([300.0, 200.0, 380.0, 280.0]), "conf": conf, "is_right": is_right,
            "kp3d": np.random.default_rng(0).normal(size=(21, 3)) * 0.03 + kp_offset, "cam": np.array([0.8, 0.0, 0.0]),
            "global_orient": np.zeros(3), "hand_pose": np.zeros((1, 15, 3)), "betas": np.zeros(10)}


def test_select_hands_keeps_best_per_side():
    frame = [_det(0.4, True), _det(0.9, True, 1.0), _det(0.5, False), _det(0.2, False)]
    sel = select_hands([frame, []])
    assert sel[0]["right"][0]["conf"] == 0.9 and sel[0]["right"][1] == 2
    assert sel[0]["left"][0]["conf"] == 0.5 and sel[0]["left"][1] == 2
    assert sel[1]["left"] is None and sel[1]["right"] is None


def test_extract_arrays_nan_when_missing():
    K = np.array([[724.4, 0, 399.4], [0, 724.3, 294.9], [0, 0, 1.0]])
    out = extract_arrays([[_det(0.9, True)], []], K, 2.5, 1.0)
    assert np.isfinite(out["right"]["joints_cam"][0]).all() and np.isnan(out["right"]["joints_cam"][1]).all()
    assert np.isnan(out["left"]["joints_cam"][0]).all()
    assert out["right"]["joints_cam"][0, :, 2].mean() > 0                    # in front of the camera
