"""Hyperparameter search for the CLASSICAL baselines (linear_1euro, hermite_savgol) with Optuna. The neural baseline is handled by
scripts/04_train_models.py (tuning + training).

Protocol: see fyp_humanoid/protocol.py (default: canonical skeletons, GT inputs hidden by the mined occlusion masks + synthetic gaps,
noise and spikes, T = 128). Objective: masked MPJPE (mm; mean over joints of the per-joint L2 distance) on the val split (s07).
Each study is saved to work/baselines/{name}/: study.db (Optuna sqlite) and best.json (parameters + the protocol they were tuned for).

Usage (from the repo root):
    uv run scripts/03_tune_classic.py                          # both classical baselines
    uv run scripts/03_tune_classic.py --baseline hermite_savgol --n-trials 50
    uv run scripts/03_tune_classic.py --resume                 # continue an interrupted study
An existing study.db is never overwritten: pass --resume, or delete work/baselines/<name>/ (after any change of protocol or code,
old trial values are not comparable).
"""
import argparse
import json
from pathlib import Path

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from fyp_humanoid.model import CLASSIC, REGISTRY
from fyp_humanoid.config import Config, TrainConfig
from fyp_humanoid.protocol import add_protocol_args, protocol_from_args, train_config
from fyp_humanoid.utils import mpjpe_mm


def suggest(trial, spec: dict):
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


def tune_one(name, args, cfg, protocol, tc, val_windows):
    cls, spec = REGISTRY[name]
    out_dir = cfg.work_dir / "baselines" / name
    if (out_dir / "study.db").exists() and not args.resume:
        raise SystemExit(f"{out_dir}/study.db exists: pass --resume to continue it, or delete {out_dir} to start over")
    out_dir.mkdir(parents=True, exist_ok=True)

    def objective(trial):
        model = cls(**suggest(trial, spec["search"]))
        return mpjpe_mm(model.predict(val_windows), val_windows["gt"], val_windows["ok"])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=f"{name}_study", storage=f"sqlite:///{out_dir / 'study.db'}", load_if_exists=args.resume,
        direction="minimize", sampler=TPESampler(seed=0), pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=2))
    n_trials = args.n_trials if args.n_trials is not None else spec["n_trials"]
    timeout = args.timeout if args.timeout is not None else spec["timeout"]
    print(f"\n[tune:{name}] n_trials={n_trials}  timeout={timeout}s")
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
    print(f"[tune:{name}] best {study.best_value:.2f} mm   params {study.best_params}")
    (out_dir / "best.json").write_text(json.dumps({
        "baseline": name, "best_value_mm": float(study.best_value), "best_params": study.best_params,
        "n_trials": len(study.trials),
        "protocol": dict(**protocol.to_dict(), window=tc.window, stride=tc.stride),
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="all", help=f"one of {list(CLASSIC)} (default 'all')")
    ap.add_argument("--work-dir", default=None)
    add_protocol_args(ap)
    ap.add_argument("--n-trials", type=int, default=None, help="override the REGISTRY default")
    ap.add_argument("--timeout", type=int, default=None, help="seconds; overrides the REGISTRY default")
    ap.add_argument("--resume", action="store_true", help="reuse an existing study.db")
    args = ap.parse_args()

    names = list(CLASSIC) if args.baseline == "all" else [args.baseline]
    for n in names:
        if n not in CLASSIC:
            raise SystemExit(f"{n!r} is not a classical baseline {list(CLASSIC)}; neural models: scripts/04_train_models.py")

    cfg = Config(work_dir=Path(args.work_dir)) if args.work_dir else Config()
    protocol = protocol_from_args(args)
    tc = train_config(args, TrainConfig())
    val_windows = protocol.val_windows(cfg, tc)
    print(f"[data] {protocol} window={tc.window}: {val_windows['gt'].shape[0]} val windows, {int(val_windows['ok'].sum())} scored frames")
    for name in names:
        tune_one(name, args, cfg, protocol, tc, val_windows)


if __name__ == "__main__":
    main()