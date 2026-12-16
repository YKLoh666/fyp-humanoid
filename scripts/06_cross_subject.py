"""Run three fixed subject-group folds with independent tuning and training."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hand_motion._core.config import Config, MotionConfig, NeuralConfig
from hand_motion._core.data import load_recording
from hand_motion._core.evaluation.evaluate import summarize_outputs
from hand_motion._core.evaluation.metrics import paired_intervals
from hand_motion._core.refinement.neural import train
from hand_motion._core.refinement.pipeline import STUDY_METHODS, digest, verify_policy
from hand_motion._core.evaluation.report import render_report
from hand_motion._core.evaluation.tuning import fit_rotation_calibration, tune
from hand_motion._core.utils import atomic_write_text


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    atomic_write_text(Path(path), json.dumps(value, indent=2, sort_keys=True) + "\n")


def freeze(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Existing protocol differs at {path}")
    write(path, value)


def folds_for(subjects):
    groups = np.array_split(np.random.default_rng(42).permutation(subjects), 3)
    used_validation = set()
    folds = []
    for index, group in enumerate(groups):
        test = sorted(group.tolist())
        remaining = sorted(set(subjects) - set(test))
        candidates = [subject for subject in remaining if subject not in used_validation]
        validation = candidates[index % len(candidates)]
        used_validation.add(validation)
        folds.append(
            {
                "name": f"fold_{index + 1}",
                "train": sorted(set(remaining) - {validation}),
                "val": [validation],
                "test": test,
            }
        )
    assert sorted(subject for fold in folds for subject in fold["test"]) == sorted(subjects)
    return folds


def cohort(records, subjects, role):
    return [replace(record, split=role) for record in records if record.subject in subjects]


def fit_fold(folder, fold, records, args):
    folder.mkdir(parents=True, exist_ok=True)
    groups = {role: cohort(records, fold[role], role) for role in ("train", "val", "test")}
    split = {record.key: role for role, group in groups.items() for record in group}
    freeze(folder / "splits.json", split)
    for role, group in groups.items():
        assert group and {record.subject for record in group} == set(fold[role])
    assert not set(fold["test"]) & set(fold["train"] + fold["val"])
    policy_path = folder / "models/policy.json"
    if policy_path.exists():
        verify_policy(policy_path)
        print(f"{fold['name']} reuses frozen completed fits", flush=True)
        return
    tuning = folder / "tuning"
    tuning.mkdir(exist_ok=True)
    print(
        f"{fold['name']} tune; train={fold['train']}, validation={fold['val']}, test={fold['test']}",
        flush=True,
    )
    calibration = tuning / "calibration.json"
    if not calibration.exists():
        fit_rotation_calibration(groups["train"], calibration, MotionConfig().min_detections)
    assert read(calibration)["training"] == [r.key for r in groups["train"]]
    if (tuning / "parameters.json").exists():
        for method in ("savgol", "one_euro", "structured_init"):
            assert read(tuning / method / "search.json")["validation"] == [
                r.key for r in groups["val"]
            ]
    else:
        tune(groups["val"], MotionConfig(), tuning, args.trials)
    parameters = read(tuning / "parameters.json")
    motion = MotionConfig(**parameters.get("structured_init", parameters.get("stabilized", {})))
    selections = {}
    for objective in ("orientation", "wrist"):
        config = NeuralConfig(objective=objective, epochs=args.epochs)
        stage = folder / "models" / objective
        if (stage / "selection.json").exists():
            selected = read(stage / "selection.json")
            assert selected["training"] == [r.key for r in groups["train"]]
            assert selected["validation"] == [r.key for r in groups["val"]]
            assert selected["motion_config"] == asdict(motion)
            assert selected["neural_config"] == asdict(config)
        else:
            if stage.exists():
                # Preserve interrupted work for inspection, then restart the stage safely.
                import time

                stage.rename(stage.with_name(stage.name + f"_interrupted_{time.time_ns()}"))
            print(f"{fold['name']} train {objective}", flush=True)
            train(groups["train"], groups["val"], motion, config, stage)
        selected = read(stage / "selection.json")
        selections[objective] = {
            key: selected[key]
            for key in ("epoch", "epochs_trained", "initialization_selected", "metrics")
        }
    files = [
        folder / "splits.json",
        folder.parent / "protocol.json",
        tuning / "parameters.json",
        calibration,
    ]
    for stage in ("orientation", "wrist"):
        files.extend(
            [
                folder / "models" / stage / filename
                for filename in ("best.pt", "selection.json", "history.json")
            ]
        )
    policy = {
        "schema_version": 1,
        "stages": selections,
        "training": [r.key for r in groups["train"]],
        "validation": [r.key for r in groups["val"]],
        "test_recordings": [r.key for r in groups["test"]],
        "test_subjects": fold["test"],
        "sha256": {str(path.resolve()): digest(path) for path in files},
    }
    freeze(policy_path, policy)
    print(f"{fold['name']} all models frozen", flush=True)


def evaluate_fold(folder, fold, records):
    policy_path = folder / "models/policy.json"
    policy = verify_policy(policy_path)
    records = cohort(records, fold["test"], "test")
    assert [r.key for r in records] == policy["test_recordings"]
    parameters = read(folder / "tuning/parameters.json")
    configs = {
        method: MotionConfig(**parameters.get(
            method, parameters.get("structured_init", parameters.get("stabilized", {}))
        ))
        for method in STUDY_METHODS
    }
    checkpoints = {
        method: policy_path for method in ("orientation_refined", "wrist_refined", "refined")
    }
    checkpoints["const_rot_control"] = folder / "tuning/calibration.json"
    destination = folder / "eval_test"
    summarize_outputs(records, configs, destination, STUDY_METHODS, checkpoints)
    metadata = read(destination / "evaluation.json")
    metadata.update(
        fold=fold,
        aggregation_unit="recording",
        test_exposure="Fixed-protocol subject-separated robustness evaluation following exploratory development",
    )
    write(destination / "evaluation.json", metadata)
    render_report(destination)
    verify_policy(policy_path)


def aggregate(output, folds):
    for name in ("subjects", "recordings", "tracks", "coverage"):
        parts = []
        for fold in folds:
            frame = pd.read_csv(output / fold["name"] / "eval_test" / f"{name}.csv")
            frame["fold"] = fold["name"]
            parts.append(frame)
        pd.concat(parts, ignore_index=True).to_csv(output / f"{name}.csv", index=False)
    subjects = pd.read_csv(output / "subjects.csv")
    assert subjects.groupby(["subject", "method", "subset"]).size().eq(1).all()
    numeric = list(subjects.select_dtypes("number"))
    summary = subjects.groupby(["method", "subset"])[numeric].mean().reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    units = subjects.drop(columns="fold").rename(columns={"subject": "recording"})
    paired_intervals(units, "structured_init").to_csv(output / "paired.csv", index=False)
    coverage = pd.read_csv(output / "coverage.csv")
    counts = coverage.groupby("method")[["gt_frames", "valid_outputs"]].sum()
    counts["coverage_percent"] = 100 * counts.valid_outputs / counts.gt_frames
    counts.to_csv(output / "coverage_summary.csv")
    keys = [
        key
        for fold in folds
        for key, role in read(output / fold["name"] / "splits.json").items()
        if role == "test"
    ]
    assert len(keys) == len(set(keys))
    write(
        output / "evaluation.json",
        {
            "split": ["cross_subject_test"],
            "recordings": sorted(keys),
            "aggregation_unit": "subject",
            "checkpoints": {},
            "test_exposure": "All nine subjects contributed to prior development; this is a fixed-protocol robustness evaluation",
            "uncertainty": "Paired bootstrap across nine subjects; one training seed per fold",
        },
    )
    render_report(output)
    selections = []
    for fold in folds:
        policy = read(output / fold["name"] / "models/policy.json")
        for stage, selected in policy["stages"].items():
            selections.append(
                {
                    "fold": fold["name"],
                    "stage": stage,
                    "epoch": selected["epoch"],
                    "epochs_trained": selected["epochs_trained"],
                    "initialization_selected": selected["initialization_selected"],
                }
            )
    pd.DataFrame(selections).to_csv(output / "selections.csv", index=False)
    print(
        summary[summary.subset == "detected"][
            ["method", "mpjpe20", "aperture_mm", "wrist_mm", "wrist_velocity", "wrist_acceleration"]
        ]
        .round(3)
        .to_string(index=False),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Config().work_dir / "cross_subject")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("GPU access is required for the full cross-subject run")
    cfg = Config()
    original = read(cfg.work_dir / "splits.json")
    keys = sorted(key for key, role in original.items() if role != "excluded")
    subjects = sorted({key.split("/")[0] for key in keys})
    folds = folds_for(subjects)
    source = Path(__file__).resolve().parents[1] / "src/hand_motion/_core"
    files = [Path(__file__).resolve(), cfg.work_dir / "splits.json"]
    files.extend(
        source / name
        for name in (
            "config.py",
            "refinement/neural.py",
            "refinement/pipeline.py",
            "refinement/motion.py",
            "evaluation/metrics.py",
            "evaluation/tuning.py",
            "data/records.py",
            "evaluation/evaluate.py",
            "evaluation/report.py",
        )
    )
    files.extend(cfg.seq_dir / f"{key}.npz" for key in keys)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = {
        "folds": folds,
        "seed": 42,
        "trials_per_family": args.trials,
        "neural": asdict(NeuralConfig(epochs=args.epochs)),
        "method": "Frozen root-orientation and centered-wrist correction; independent tuning and fitting in each fold",
        "review": "Freeze every fold before scoring any outer-test recordings",
        "aggregation": "Equal recordings within each subject, then equal subjects",
        "exposure": "Previously inspected subjects; fixed-protocol robustness assessment",
        "sha256": {str(path.resolve()): digest(path) for path in files},
    }
    freeze(args.output / "protocol.json", protocol)
    print(json.dumps(folds, indent=2), flush=True)
    records = [load_recording(cfg.seq_dir / f"{key}.npz") for key in keys]
    for fold in folds:
        fit_fold(args.output / fold["name"], fold, records, args)
    verify_policy(args.output / "protocol.json")
    print("All three folds frozen; start outer-test evaluation", flush=True)
    for fold in folds:
        evaluate_fold(args.output / fold["name"], fold, records)
    aggregate(args.output, folds)
    verify_policy(args.output / "protocol.json")
    print(
        f"Completed three subject-grouped folds. Report at {args.output / 'report.html'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
