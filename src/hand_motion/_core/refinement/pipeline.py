"""Independently selected hand-orientation and wrist corrections."""

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from hand_motion._core.config import Config
from hand_motion._core.refinement.neural import (
    checkpoint,
    infer_prepared,
    mano_digest,
    prepare,
    train,
)
from hand_motion._core.utils import atomic_write_text

STUDY_METHODS = (
    "raw",
    "linear",
    "savgol",
    "one_euro",
    "structured_init",
    "const_rot_control",
    "orientation_refined",
    "wrist_refined",
    "refined",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selection_score(result, reference, objective, wrist_speed_tolerance=0.05):
    guards = {
        "mpjpe20": reference["mpjpe20"] * 1.10,
        "bone_error": reference["bone_error"] + 0.5,
        "aperture_mm": reference["aperture_mm"] + 0.1,
    }
    weights = {"mpjpe20": 2 / 3, "acceleration": 1 / 3}
    if objective == "wrist":
        guards["wrist_mm"] = reference["wrist_mm"] + 0.5
        weights = {"wrist_velocity": 0.50, "wrist_acceleration": 0.50}
    excess = [max(0.0, result[k] - limit) for k, limit in guards.items()]
    if objective == "wrist":
        excess.append(
            max(
                0.0,
                abs(result["wrist_speed_ratio"] - 1)
                - abs(reference["wrist_speed_ratio"] - 1)
                - wrist_speed_tolerance,
            )
        )
    score = sum(w * result[k] / max(reference[k], 1e-6) for k, w in weights.items())
    finite = all(np.isfinite(result[k]) for k in guards) and np.isfinite(score)
    if objective == "wrist":
        finite = finite and np.isfinite(result["wrist_speed_ratio"])
    feasible = finite and all(v <= 1e-8 for v in excess)
    return (
        float(score) if feasible else 100.0 + float(np.nan_to_num(score, nan=100)) + sum(excess),
        bool(feasible),
    )


def train_pipeline(training, validation, motion, config, destination, parameters):
    destination = Path(destination)
    train_subjects = {r.subject for r in training}
    val_subjects = {r.subject for r in validation}
    if train_subjects & val_subjects or "s06" in train_subjects | val_subjects:
        raise ValueError("training and validation must exclude test and have disjoint subjects")
    for objective in ("orientation", "wrist"):
        stage = destination / objective
        stage_config = replace(config, objective=objective)
        if (stage / "selection.json").exists():
            saved = json.loads((stage / "selection.json").read_text())
            if (
                saved["training"] != [r.key for r in training]
                or saved["validation"] != [r.key for r in validation]
                or saved["motion_config"] != asdict(motion)
                or saved["neural_config"] != asdict(stage_config)
            ):
                raise ValueError(f"{stage}: completed training has different settings")
            weights = checkpoint(str(stage / "best.pt"), (stage / "best.pt").stat().st_mtime_ns)[2]
            if any(
                weights[key] != saved[key]
                for key in ("epoch", "training", "validation", "neural_config", "motion_config")
            ):
                raise ValueError(f"{stage}: checkpoint and selection disagree")
            print(f"Reuse completed {objective} stage", flush=True)
        else:
            train(training, validation, motion, stage_config, destination / objective)
    selections = {}
    for stage in ("orientation", "wrist"):
        selected = json.loads((destination / stage / "selection.json").read_text())
        selections[stage] = {
            key: selected[key]
            for key in ("epoch", "epochs_trained", "initialization_selected", "score", "metrics")
        }
    files = [Path(parameters), Config().work_dir / "splits.json"]
    package_root = Path(__file__).resolve().parents[1]
    files.extend(
        package_root / name
        for name in (
            "refinement/pipeline.py",
            "refinement/neural.py",
            "refinement/motion.py",
            "evaluation/metrics.py",
            "config.py",
            "evaluation/tuning.py",
        )
    )
    for stage in ("orientation", "wrist"):
        files.extend([destination / stage / "best.pt", destination / stage / "selection.json"])
    manifest = {
        "schema_version": 1,
        "stages": selections,
        "training": [r.key for r in training],
        "validation": [r.key for r in validation],
        "test_subject": "s06",
        "selection": "Independent root-orientation and centered-wrist objectives on s05 detected frames",
        "wrist_inference": "Mean anchored to structured initializer per supported segment",
        "test_exposure": "s06 informed exploratory method development",
        "sha256": {str(path.resolve()): digest(path) for path in files},
    }
    calibration = Path(parameters).parent / "calibration.json"
    if calibration.exists():
        manifest["sha256"][str(calibration.resolve())] = digest(calibration)
    path = destination / "policy.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("frozen policy changed")
    atomic_write_text(path, json.dumps(manifest, indent=2) + "\n")
    print(f"Frozen pipeline at {path}", flush=True)


def _policy_artifact_path(filename, policy_path):
    """Resolve old absolute manifest paths after a project/bundle is relocated."""
    original = Path(filename)
    if original.is_file():
        return original

    normalized = str(filename).replace("\\", "/")
    candidates = []
    if not original.is_absolute():
        candidates.append(policy_path.parent / original)

    if "/models/" in normalized:
        candidates.append(policy_path.parent / normalized.split("/models/", 1)[1])
    if "/tuning/" in normalized:
        candidates.append(policy_path.parent.parent / "tuning" / normalized.split("/tuning/", 1)[1])
    if "/src/hand_motion/" in normalized:
        package_root = Path(__file__).resolve().parents[2]
        candidates.append(package_root / normalized.split("/src/hand_motion/", 1)[1])
    if "/work/" in normalized:
        work_root = Config().work_dir
        candidates.append(work_root / normalized.split("/work/", 1)[1])
    if "/scripts/" in normalized:
        repo_root = Path(__file__).resolve().parents[4]
        script_path = normalized.split("/scripts/", 1)[1]
        candidates.append(repo_root / "scripts" / script_path)
        candidates.extend(
            repo_root / "scripts" / folder / Path(script_path).name
            for folder in ("pipeline", "analysis")
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0] if candidates else original


def verify_policy(path, *, runtime_only=False, parameters_path=None):
    """Verify a policy's full provenance or only files needed for inference.

    Runtime checks include the frozen weights and matching tuning parameters. They
    intentionally do not require the original training split or source checkout.
    Old manifests store absolute paths; these are rebased against the moved bundle.
    """
    path = Path(path)
    policy = json.loads(path.read_text())
    files = policy["sha256"]
    if runtime_only:
        files = policy.get("runtime_sha256")
        if files is None:
            # Compatibility with existing policies, which have no dedicated runtime list.
            files = {
                filename: expected
                for filename, expected in policy["sha256"].items()
                if filename.replace("\\", "/").endswith(
                    (
                        "/tuning/parameters.json",
                        "/orientation/best.pt",
                        "/wrist/best.pt",
                    )
                )
            }
        if not files:
            raise ValueError(f"{path}: policy has no verifiable runtime weights/parameters")

    for filename, expected in files.items():
        resolved = _policy_artifact_path(filename, path)
        if not resolved.is_file():
            raise FileNotFoundError(
                f"Policy artifact is missing: {filename} (looked for {resolved})"
            )
        if digest(resolved) != expected:
            raise ValueError(f"frozen artifact changed: {filename}")
    if parameters_path is not None:
        expected_parameters = {
            expected
            for filename, expected in files.items()
            if Path(filename).name == "parameters.json"
        }
        if not expected_parameters or digest(parameters_path) not in expected_parameters:
            raise ValueError("Selected parameters do not match the frozen refinement model")
    return policy


def predict_pipeline(recording, side, motion, method, policy_path):
    policy_path = Path(policy_path)
    root = policy_path.parent
    stages = (
        ("orientation", "wrist")
        if method == "refined"
        else ("orientation",)
        if method == "orientation_refined"
        else ("wrist",)
    )
    outputs = {}
    data = None
    for stage in stages:
        path = root / stage / "best.pt"
        model, decoder, saved = checkpoint(str(path), path.stat().st_mtime_ns)
        if saved["motion_config"] != asdict(motion) or saved["mano_sha256"] != mano_digest():
            raise ValueError("pipeline parameters or MANO asset do not match checkpoint")
        if saved["neural_config"]["objective"] != stage:
            raise ValueError("wrong stage checkpoint")
        if data is None:
            data, base = prepare(recording, side, motion, decoder)
            if data is None:
                return base
        outputs[stage] = infer_prepared(data, model, decoder)
    if method != "refined":
        return outputs[stages[0]]
    result = dict(outputs["orientation"])
    pose = result["joints"]
    result["joints"] = pose - pose[:, :1] + outputs["wrist"]["joints"][:, :1]
    return result
