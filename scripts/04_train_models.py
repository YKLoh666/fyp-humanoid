"""Tune AND train the neural baseline (B3, bilstm); the evaluation (scripts/05_evaluation.py) only loads what this writes.

Two stages:
  1. tune   Optuna search of the BiLSTM hyperparameters (--n-trials, short --tune-steps per trial, objective = masked MPJPE on val);
            skipped with --skip-tune (then work/models/bilstm/best.json must exist)
  2. train  the best configuration is retrained for --steps steps on --seeds seeds with early stopping on val; every seed is saved

Protocol: fyp_humanoid/protocol.py (default: canonical skeletons, GT inputs hidden by mined occlusion + synthetic gaps/noise/spikes, T = 128).

Writes to work/models/bilstm/:
    study.db, best.json     the search (best.json also stores the protocol)
    seed<k>/                model.pt + params.json for every trained seed
    train_meta.json         protocol, parameters, steps and the best val MPJPE of every seed

Usage (from the repo root):
    uv run scripts/04_train_models.py                                  # tune (30 trials) then train 3 seeds x 6000 steps
    uv run scripts/04_train_models.py --n-trials 2 --tune-steps 200 --seeds 1 --steps 300      # smoke test
    uv run scripts/04_train_models.py --skip-tune --seeds 5            # retrain with the saved best.json
    uv run scripts/04_train_models.py --resume                         # continue an interrupted search / skip seeds already saved
Existing studies are never overwritten (delete work/models/bilstm/ to start over, e.g. after a protocol change); seeds that are
already saved are skipped unless --retrain.
"""
import argparse
import json
import time
from pathlib import Path

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from fyp_humanoid.model import REGISTRY
from fyp_humanoid.config import Config, TrainConfig
from fyp_humanoid.protocol import Protocol, add_protocol_args, protocol_from_args, train_config
from fyp_humanoid.utils import mpjpe_mm

NAME = "bilstm"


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


def tune(args, out_dir, protocol, tc, train_samples, val_windows):
    cls, spec = REGISTRY[NAME]
    if (out_dir / "study.db").exists() and not args.resume:
        raise SystemExit(f"{out_dir}/study.db exists: pass --resume to continue it, --skip-tune to reuse best.json, "
                         f"or delete {out_dir} to start over")
    tc_tune = tc.replace(steps=args.tune_steps or tc.steps)

    def objective(trial):
        model = cls(**suggest(trial, spec["search"]))
        model.fit(train_samples, tc_tune, val_windows=val_windows, trial=trial, verbose=False)
        return mpjpe_mm(model.predict(val_windows), val_windows["gt"], val_windows["ok"])

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=f"{NAME}_study", storage=f"sqlite:///{out_dir / 'study.db'}", load_if_exists=args.resume,
        direction="minimize", sampler=TPESampler(seed=0), pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=2))
    n_trials = args.n_trials if args.n_trials is not None else spec["n_trials"]
    timeout = args.timeout if args.timeout is not None else spec["timeout"]
    print(f"\n[tune:{NAME}] n_trials={n_trials}  timeout={timeout}s  steps/trial={tc_tune.steps}")
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
    print(f"[tune:{NAME}] best {study.best_value:.2f} mm   params {study.best_params}")
    best = {"baseline": NAME, "best_value_mm": float(study.best_value), "best_params": study.best_params,
            "n_trials": len(study.trials), "n_pruned": sum(t.state.name == "PRUNED" for t in study.trials),
            "tune_steps": tc_tune.steps, "protocol": dict(**protocol.to_dict(), window=tc.window, stride=tc.stride)}
    (out_dir / "best.json").write_text(json.dumps(best, indent=2))
    return best


def train(args, out_dir, protocol, tc, best, train_samples, val_windows):
    cls = REGISTRY[NAME][0]
    seeds = []
    for k in range(args.seeds):
        path = out_dir / f"seed{k}"
        if (path / "model.pt").exists() and not args.retrain:
            print(f"[train] seed {k}: already saved ({path}), skipping")
            seeds.append(json.loads((path / "result.json").read_text()) if (path / "result.json").exists() else dict(seed=k))
            continue
        t0 = time.perf_counter()
        model = cls(**best["best_params"])
        print(f"[train] seed {k}: device {model.device}, {args.steps} steps (bar: train loss / val MPJPE / best val, in mm)")
        model.fit(train_samples, tc.replace(seed=k, steps=args.steps), val_windows=val_windows, verbose=True, desc=f"seed {k}")
        model.save(path)
        res = dict(seed=k, best_val_mm=float(model.best_val_mm_), seconds=round(time.perf_counter() - t0))
        (path / "result.json").write_text(json.dumps(res))
        print(f"[train] seed {k}: best val {res['best_val_mm']:.2f} mm ({res['seconds']} s)")
        seeds.append(res)
    meta = {"baseline": NAME, "params": best["best_params"], "steps": args.steps, "protocol": best["protocol"], "seeds": seeds}
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    vals = [s["best_val_mm"] for s in seeds if "best_val_mm" in s]
    if vals:
        print(f"[train] val MPJPE over {len(vals)} seeds: mean {sum(vals) / len(vals):.2f} mm, min {min(vals):.2f}, max {max(vals):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=None)
    add_protocol_args(ap)
    ap.add_argument("--n-trials", type=int, default=None, help="tuning trials (default: REGISTRY, 30)")
    ap.add_argument("--timeout", type=int, default=None, help="tuning time budget in seconds (default: REGISTRY, 4 h)")
    ap.add_argument("--tune-steps", type=int, default=None, help="training steps per tuning trial (default: TrainConfig.steps)")
    ap.add_argument("--skip-tune", action="store_true", help="reuse work/models/bilstm/best.json")
    ap.add_argument("--seeds", type=int, default=3, help="seeds trained with the best configuration")
    ap.add_argument("--steps", type=int, default=6000, help="training steps of the final models")
    ap.add_argument("--resume", action="store_true", help="continue an existing study / skip seeds that are already saved")
    ap.add_argument("--retrain", action="store_true", help="retrain seeds even if they are already saved")
    args = ap.parse_args()

    cfg = Config(work_dir=Path(args.work_dir)) if args.work_dir else Config()
    protocol = protocol_from_args(args)
    tc = train_config(args, TrainConfig())
    out_dir = cfg.model_dir / NAME
    out_dir.mkdir(parents=True, exist_ok=True)

    best_p = out_dir / "best.json"
    if args.skip_tune:
        if not best_p.exists():
            raise SystemExit(f"{best_p} missing: run without --skip-tune first")
        best = json.loads(best_p.read_text())
        stored = Protocol.from_dict(best["protocol"])
        if stored != protocol or best["protocol"].get("window") != tc.window:
            print(f"[warn] best.json was tuned under {best['protocol']}; training with it under {protocol}, window {tc.window}")
        best["protocol"] = dict(**protocol.to_dict(), window=tc.window, stride=tc.stride)
    train_samples = protocol.load(cfg, "train")
    val_windows = protocol.val_windows(cfg, tc)
    if not train_samples:
        raise SystemExit("no usable train samples")
    print(f"[data] {protocol} window={tc.window}: {len(train_samples)} train seqs, {val_windows['gt'].shape[0]} val windows, "
          f"{int(val_windows['ok'].sum())} scored frames")

    tc_p = protocol.tc(tc)                       # TrainConfig with the protocol's corruption switch (synthetic) applied
    if not args.skip_tune:
        best = tune(args, out_dir, protocol, tc_p, train_samples, val_windows)
    train(args, out_dir, protocol, tc_p, best, train_samples, val_windows)
    print(f"\nsaved to {out_dir}; next: uv run scripts/05_evaluation.py")


if __name__ == "__main__":
    main()