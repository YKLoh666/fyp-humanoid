"""Validation-only Optuna searches and final training of selected configurations."""

import json
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import optuna
import yaml

from .data import prepare, relative
from .evaluate import classical
from .metrics import pose_metrics
from .train import fit

WINDOWS = list(range(3, 32, 2))
MODEL_SPACE = {
    "receptive_field": [15, 31, 63],
    "hidden": [64, 128, 256],
    "lr": [0.0001, 0.0003, 0.001],
    "dropout": [0.0, 0.1, 0.2],
    "velocity_weight": [0.1, 0.5, 1.0],
    "acceleration_weight": [0.1, 0.25, 0.5],
    "bone_weight": [0.1, 0.5, 1.0],
}


def training_config(config, training):
    """Keep declared baseline objectives fixed; derive noise from training only."""
    if config.model == "vanilla_tcn":
        config = replace(
            config,
            velocity_weight=0,
            acceleration_weight=0,
            bone_weight=0,
            use_mask=False,
            use_confidence=False,
        )
    elif config.model == "smoothnet":
        config = replace(
            config, velocity_weight=0, bone_weight=0, use_mask=False, use_confidence=False
        )
    if config.augmentation and config.noise_mm == 0:
        errors = []
        for recording in training:
            for side in range(2):
                p, available = relative(recording.raw[:, side])
                g, valid = relative(recording.gt[:, side])
                complete = np.isfinite(recording.raw[:, side]).all((1, 2))
                error = np.linalg.norm(p - g, axis=-1)
                errors.extend(error[:, 1:][(available & valid & complete[:, None])[:, 1:]])
        if not errors:
            raise ValueError("no matched training coordinates for augmentation severity")
        config = replace(config, noise_mm=float(np.clip(np.median(errors) * 1000 * 0.1, 1, 5)))
    return config


def open_study(directory, name, manifest, seed):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "search.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError(f"{directory}: data/config/search changed; use a new output directory")
    elif (directory / "study.db").exists():
        raise ValueError(f"{directory}: existing study has no search manifest")
    path.write_text(json.dumps(manifest, indent=2))
    return optuna.create_study(
        storage=f"sqlite:///{(directory / 'study.db').resolve()}",
        study_name=name,
        direction="minimize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=seed),
    )


def optimize(study, objective, trials, directory):
    if trials < 1:
        raise ValueError("trials must be positive")
    attempted = sum(t.state != optuna.trial.TrialState.WAITING for t in study.trials)
    study.optimize(objective, n_trials=max(0, trials - attempted))
    study.trials_dataframe().to_csv(Path(directory) / "trials.csv", index=False)
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise ValueError("study has no completed trials")


def classical_score(recordings, config, method, parameters):
    scores = []
    for recording in recordings:
        hands = []
        for side in range(2):
            data = prepare(recording, side, config)
            if data["available"].all(-1).sum() < config.min_detections:
                continue
            mask = data["common"] & data["gt_valid"]
            output = classical(data, method, parameters)
            value = pose_metrics(output, data["target"] / config.scale, mask)["mpjpe20"]
            if np.isfinite(value):
                hands.append(value)
        if hands:
            scores.append(float(np.mean(hands)))
    if not scores:
        raise ValueError("validation has no eligible baseline targets")
    return float(np.mean(scores))


def tune_baselines(validation, config, destination, trials=20):
    destination = Path(destination)
    selected, results = {}, {}
    for method in ("moving_average", "savgol"):
        directory = destination / method
        space = {"window": WINDOWS if method == "moving_average" else WINDOWS[1:]}
        if method == "savgol":
            space["polyorder"] = [2, 3, 4]
        manifest = {
            "config": asdict(config),
            "validation": [r.key for r in validation],
            "space": space,
            "objective": "recording_macro_common_mpjpe20_mm",
        }
        study = open_study(directory, method, manifest, config.seed)

        if not study.trials:
            study.enqueue_trial({k: (7 if k == "window" else 2) for k in space})

        def objective(trial, space=space, method=method):
            parameters = {k: trial.suggest_categorical(k, values) for k, values in space.items()}
            return classical_score(validation, config, method, parameters)

        optimize(study, objective, trials, directory)
        selected[method] = study.best_params
        results[method] = {
            "parameters": study.best_params,
            "trial": study.best_trial.number,
            "val_mpjpe20": study.best_value,
        }
    (destination / "filters.json").write_text(json.dumps(selected, indent=2))
    (destination / "selection.json").write_text(
        json.dumps(
            {
                "objective": "recording_macro_common_mpjpe20_mm",
                "split": "val",
                "config": asdict(config),
                "validation": [r.key for r in validation],
                "fixed_methods": ["raw", "linear", "hermite"],
                "selected": results,
            },
            indent=2,
        )
    )
    print(json.dumps(results, indent=2), flush=True)
    return selected


def tune_models(training, validation, config, models, destination, trials=20):
    """Freeze each search winner before fresh final training; never read test data."""
    destination = Path(destination)
    selected_dir = destination / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in models:
        base = training_config(replace(config, model=name), training)
        space = {
            k: v
            for k, v in MODEL_SPACE.items()
            if k not in ("velocity_weight", "acceleration_weight", "bone_weight")
        }
        if name != "vanilla_tcn":
            space["acceleration_weight"] = MODEL_SPACE["acceleration_weight"]
        if name == "mk_tcn":
            space.update({k: MODEL_SPACE[k] for k in ("velocity_weight", "bone_weight")})
        directory = destination / "studies" / name
        manifest = {
            "config": asdict(base),
            "training": [r.key for r in training],
            "validation": [r.key for r in validation],
            "space": space,
            "objective": "recording_macro_common_mpjpe20_mm",
        }
        study = open_study(directory, name, manifest, base.seed)

        if not study.trials and all(getattr(base, k) in choices for k, choices in space.items()):
            study.enqueue_trial({k: getattr(base, k) for k in space})

        def objective(trial, space=space, base=base, directory=directory):
            parameters = {k: trial.suggest_categorical(k, values) for k, values in space.items()}
            candidate = replace(base, **parameters)
            return fit(training, validation, candidate, directory / f"trial{trial.number}")

        optimize(study, objective, trials, directory)
        selected = replace(base, **study.best_params)
        selected_path = selected_dir / f"{name}.yaml"
        selection = {
            "model": name,
            "parameters": study.best_params,
            "trial": study.best_trial.number,
            "search_val_mpjpe20": study.best_value,
            "config": asdict(selected),
        }
        # This file locks the choice before retraining. No test score participates.
        final = destination / name
        completion = final / "complete.json"
        if completion.exists():
            previous = json.loads(completion.read_text())
            if previous["selection"] != selection or not (final / "best.pt").exists():
                raise ValueError(f"{final}: final selection changed; use a new output directory")
            value = previous["val_mpjpe20"]
        elif final.exists():
            raise ValueError(f"{final}: incomplete final run; use a new output directory")
        selected_path.write_text(yaml.safe_dump(asdict(selected), sort_keys=False))
        (selected_dir / f"{name}.json").write_text(json.dumps(selection, indent=2))
        if not completion.exists():
            value = fit(training, validation, selected, final)
            completion.write_text(
                json.dumps({"selection": selection, "val_mpjpe20": value}, indent=2)
            )
        results[name] = {**selection, "val_mpjpe20": value, "checkpoint": str(final / "best.pt")}
        (destination / "models.json").write_text(json.dumps(results, indent=2))
    winner = min(results, key=lambda name: results[name]["val_mpjpe20"])
    shutil.copy2(results[winner]["checkpoint"], destination / "best.pt")
    (destination / "best.yaml").write_text((selected_dir / f"{winner}.yaml").read_text())
    (destination / "best_model.json").write_text(
        json.dumps(
            {
                "model": winner,
                "selection_split": "val",
                **results[winner],
            },
            indent=2,
        )
    )
    print(json.dumps({"best_model": winner, "models": results}, indent=2), flush=True)
    return results
