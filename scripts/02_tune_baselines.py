"""Hyperparameter search for the §6 baselines using Optuna.

Each study is saved to work/baselines/{name}/:
    study.db       — Optuna sqlite (--resume to continue)
    best.json      — best value + best params + n_trials

Usage:
    # tune all three baselines back-to-back
    python -m scripts.tune_baseline --baseline all

    # tune only the Bi-GRU, capped at 10 trials
    python -m scripts.tune_baseline --baseline bigru --n-trials 10

    # resume an interrupted study
    python -m scripts.tune_baseline --baseline bigru --resume

The optimisation objective is masked MPJPE (mm) on the val split. For §6
reporting, re-evaluate the best trial on test using scripts/eval_baseline.py
(after tuning), which produces the richer §6.1 / §6.2 metrics.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from fyp_humanoid.baselines import REGISTRY, get_baseline
from fyp_humanoid.config import Config, TrainConfig
from fyp_humanoid.data import load_samples, make_val_set


# ------------------------------------------------------------------ helpers
def _suggest(trial, spec: dict):
    out = {}
    for name, s in spec.items():
        t = s["type"]
        if t == "float":
            out[name] = trial.suggest_float(name, s["low"], s["high"], log=s.get("log", False))
        elif t == "int":
            out[name] = trial.suggest_int(name, s["low"], s["high"], step=s.get("step", 1))
        elif t == "cat":
            out[name] = trial.suggest_categorical(name, s["choices"])
        else:
            raise ValueError(f"unknown search type {t!r} for {name}")
    return out


def _val_mpjpe_mm(baseline, val_windows) -> float:
    pred = baseline.predict(val_windows)
    gt   = val_windows["gt"]
    ok   = val_windows["ok"]
    err  = np.linalg.norm(pred - gt, axis=-1)          # (B, T)
    return float((err * ok).sum() / (ok.sum() + 1e-9)) * 1000.0


# ------------------------------------------------------------------ one study
def tune_one(name: str, args):
    cls, spec = REGISTRY[name]

    cfg = Config(work_dir=Path(args.work_dir) if args.work_dir else Path("work"))
    tc  = TrainConfig(window=args.window)

    print(f"\n[tune:{name}] loading samples …")
    train_samples = load_samples(cfg.seq_dir, splits=("train",))
    val_samples   = load_samples(cfg.seq_dir, splits=("val",))
    if not val_samples:
        raise SystemExit(f"{name}: no val samples; check work/splits.json and Config.val_subjects")
    val_windows = make_val_set(val_samples, tc.window, tc.stride, tc)
    print(f"[tune:{name}] {len(train_samples)} train seqs  "
          f"{len(val_samples)} val seqs  {val_windows['gt'].shape[0]} val windows")

    def objective(trial):
        params = _suggest(trial, spec["search"])
        baseline = cls(**params)
        baseline.fit(train_samples, tc, val_windows=val_windows, trial=trial, verbose=False)
        return _val_mpjpe_mm(baseline, val_windows)

    out_dir = cfg.work_dir / "baselines" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{out_dir / 'study.db'}"

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=f"{name}_study",
        storage=storage,
        load_if_exists=args.resume,
        direction="minimize",
        sampler=TPESampler(seed=0),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=2),
    )

    n_trials = args.n_trials if args.n_trials is not None else spec["n_trials"]
    timeout  = args.timeout  if args.timeout  is not None else spec["timeout"]
    print(f"[tune:{name}] launching study  n_trials={n_trials}  timeout={timeout}s")
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)

    print(f"\n[tune:{name}] best {study.best_value:.2f} mm")
    print(f"[tune:{name}] best params {study.best_params}")
    (out_dir / "best.json").write_text(json.dumps({
        "baseline":       name,
        "best_value_mm":  float(study.best_value),
        "best_params":    study.best_params,
        "n_trials":       len(study.trials),
        "n_pruned":       sum(1 for t in study.trials if t.state.name == "PRUNED"),
    }, indent=2))
    return study


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="all",
                    help=f"one of {list(REGISTRY)} (default 'all')")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--n-trials", type=int, default=None,
                    help="override REGISTRY default")
    ap.add_argument("--timeout", type=int, default=None,
                    help="seconds; overrides REGISTRY default")
    ap.add_argument("--resume", action="store_true",
                    help="reuse existing study.db")
    args = ap.parse_args()

    names = list(REGISTRY) if args.baseline == "all" else [args.baseline]
    for name in names:
        if name not in REGISTRY:
            raise SystemExit(f"unknown baseline {name}; choose from {list(REGISTRY)}")
        tune_one(name, args)


if __name__ == "__main__":
    main()