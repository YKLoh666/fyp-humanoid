"""Training-only rotation calibration and validation-only filter parameter selection."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import optuna

from hand_motion._core.evaluation.evaluate import evaluate
from hand_motion._core.evaluation.metrics import summarize


def fit_rotation_calibration(training, destination, min_detections=50):
    """Fit two constant wrist-centred proper rotations, with equal recording weights."""
    if not training or any(record.split != "train" for record in training):
        raise ValueError("rotation calibration requires training recordings only")
    rotations = []
    for side in range(2):
        covariance = np.zeros((3, 3))
        count = 0
        for record in training:
            p = record.raw[:, side] - record.raw[:, side, :1]
            g = record.gt[:, side] - record.gt[:, side, :1]
            valid = np.isfinite(p).all((1, 2)) & np.isfinite(g).all((1, 2))
            valid &= record.raw[:, side, 0, 2] > 0
            if valid.sum() >= min_detections:
                covariance += np.einsum("tji,tjk->ik", p[valid, 1:], g[valid, 1:]) / (
                    valid.sum() * 20
                )
                count += 1
        if not count or np.linalg.matrix_rank(covariance) < 2:
            raise ValueError("insufficient geometry to fit rotation calibration")
        u, _, vh = np.linalg.svd(covariance)
        rotations.append(u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh)
    result = {
        "fit": "recording-balanced raw WiLoR-to-GT proper rotation; no scale/translation",
        "trainable_scalars": 6,
        "rotations_row_vectors": [r.tolist() for r in rotations],
        "training": [r.key for r in training],
    }
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2))
    return result


def scores(recordings, method, config):
    rows, _ = evaluate(recordings, {method: config}, [method])
    _, _, table, _ = summarize(rows)
    return table[table.subset == "detected"].iloc[0].to_dict()


def objective_score(result, reference, config):
    guards = {
        "mpjpe20": config.accuracy_tolerance,
        "wrist_mm": config.accuracy_tolerance,
        "depth_mm": config.accuracy_tolerance,
    }
    violations = [max(0.0, result[k] / max(reference[k], 1e-6) - 1 - t) for k, t in guards.items()]
    violations.append(
        max(0.0, result["bone_error"] - reference["bone_error"] - config.bone_tolerance_mm)
    )
    violations.append(max(0.0, result["aperture_mm"] - reference["aperture_mm"] - 0.1))
    weights = {
        "mpjpe20": 0.25,
        "aperture_mm": 0.15,
        "acceleration": 0.10,
        "wrist_velocity": 0.25,
        "wrist_acceleration": 0.25,
    }
    score = sum(w * result[k] / max(reference[k], 1e-6) for k, w in weights.items())
    feasible = bool(all(v <= 1e-8 for v in violations) and np.isfinite(score))
    return (
        float(score)
        if feasible
        else 100.0 + sum(violations) + float(np.nan_to_num(score, nan=100.0))
    ), feasible


def tune(validation, base, destination, trials=20, methods=("savgol", "one_euro", "structured_init")):
    if trials < 1:
        raise ValueError("trials must be positive")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    reference = scores(validation, "linear", base)
    selected = {}
    for method in methods:
        if method not in ("savgol", "one_euro", "structured_init"):
            raise ValueError("method is not tunable")
        directory = destination / method
        directory.mkdir(exist_ok=True)
        manifest = {
            "config": asdict(base),
            "validation": [r.key for r in validation],
            "selection": "pose/aperture/wrist fidelity score v2 on detected frames",
            "algorithm": method + "_v1"
            if method != "one_euro"
            else "one_euro_filtered_derivative_v1",
        }
        path = directory / "search.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("data/config/objective changed; use a new study directory")
        path.write_text(json.dumps(manifest, indent=2))
        study = optuna.create_study(
            study_name=method,
            storage=f"sqlite:///{(directory / 'study.db').resolve()}",
            direction="minimize",
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=base.seed),
        )
        if not study.trials:
            initial = (
                {"window": 5, "polyorder": 4}
                if method == "savgol"
                else {"min_cutoff": 30.0, "beta": 5.0}
                if method == "one_euro"
                else {"pose_smooth": 0.0, "wrist_xy_smooth": 0.0, "wrist_depth_smooth": 0.0}
            )
            study.enqueue_trial(initial)

        def objective(trial, method=method):
            if method == "savgol":
                parameters = {
                    "window": trial.suggest_categorical("window", list(range(5, 32, 2))),
                    "polyorder": trial.suggest_categorical("polyorder", [2, 3, 4]),
                }
            elif method == "one_euro":
                parameters = {
                    "min_cutoff": trial.suggest_float("min_cutoff", 0.3, 30.0, log=True),
                    "beta": trial.suggest_float("beta", 0.0, 20.0),
                }
            else:
                parameters = {
                    k: trial.suggest_categorical(k, [0.0, 0.1, 1.0, 10.0, 100.0])
                    for k in ("pose_smooth", "wrist_xy_smooth", "wrist_depth_smooth")
                }
            candidate = replace(base, **parameters)
            result = scores(validation, method, candidate)
            value, feasible = objective_score(result, reference, base)
            trial.set_user_attr("feasible", feasible)
            trial.set_user_attr(
                "metrics", {k: float(v) for k, v in result.items() if isinstance(v, (float, int))}
            )
            return value

        attempted = sum(t.state != optuna.trial.TrialState.WAITING for t in study.trials)
        study.optimize(objective, n_trials=max(0, trials - attempted))
        study.trials_dataframe().to_csv(directory / "trials.csv", index=False)
        eligible = [
            t
            for t in study.trials
            if t.state == optuna.trial.TrialState.COMPLETE and t.user_attrs.get("feasible")
        ]
        if not eligible:
            raise ValueError(
                f"{method}: no candidate meets fidelity guards; inspect trials, do not silently deploy"
            )
        winner = min(eligible, key=lambda t: t.value)
        selected[method] = asdict(replace(base, **winner.params))
        (directory / "selected.json").write_text(
            json.dumps(
                {
                    "trial": winner.number,
                    "objective": winner.value,
                    "parameters": selected[method],
                    "metrics": winner.user_attrs["metrics"],
                    "reference_metrics": {
                        k: float(v) for k, v in reference.items() if isinstance(v, (int, float))
                    },
                    "completed_trials": sum(
                        t.state == optuna.trial.TrialState.COMPLETE for t in study.trials
                    ),
                    "feasible_trials": len(eligible),
                    "upper_boundary": [
                        k
                        for k, v in winner.params.items()
                        if k in ("pose_smooth", "wrist_xy_smooth", "wrist_depth_smooth")
                        and v == 100.0
                    ],
                },
                indent=2,
            )
        )
    path = destination / "parameters.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    previous.update(selected)
    path.write_text(json.dumps(previous, indent=2))
    print(json.dumps(selected, indent=2))
    return selected
