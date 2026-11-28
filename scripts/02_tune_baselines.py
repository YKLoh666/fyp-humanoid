import argparse
import json
import os
from pathlib import Path

import pandas as pd

from fyp_humanoid.baselines import GRIDS, METHODS, tune
from fyp_humanoid.config import Config
from fyp_humanoid.data import load_samples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--search", choices=["optuna", "grid"], default="optuna")
    ap.add_argument("--trials", type=int, help="trials per method (default: 30/30/50)")
    ap.add_argument("--subsample", type=int, default=100, help="hand-sequences scored per trial (stratified by subject)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = Config(**({"work_dir": a.work_dir} if a.work_dir else {}))
    samples = load_samples(cfg.seq_dir, ("train", "val"))
    assert samples, f"no dev samples in {cfg.seq_dir}; run scripts/01_build_dataset.py first"
    cfg.result_dir.mkdir(parents=True, exist_ok=True)

    best, summaries, trial_tables = {"raw": {}}, [], []
    if a.search == "grid":
        rows = []
        for name in METHODS:
            if GRIDS[name]:
                best[name], results = tune(samples, name)
                rows += [dict(method=name, objective_cm=o, **p) for o, p in results]
        pd.DataFrame(rows).to_csv(cfg.result_dir / "baseline_grid.csv", index=False)
    else:
        from fyp_humanoid.tuning import tune_search
        kw = dict(n_trials=a.trials, subsample=a.subsample, n_jobs=a.jobs, seed=a.seed)
        best["hampel_linear"], t, s = tune_search(samples, "hampel_linear", **kw)
        gate = {k: best["hampel_linear"][k] for k in ("win", "k", "floor")}
        best["hampel_linear_savgol"], t2, s2 = tune_search(samples, "hampel_linear_savgol", fixed=gate, **kw)
        best["kalman_rts"], t3, s3 = tune_search(samples, "kalman_rts", **kw)
        for name, tab, summ in (("hampel_linear", t, s), ("hampel_linear_savgol", t2, s2), ("kalman_rts", t3, s3)):
            tab.insert(0, "method", name)
            trial_tables.append(tab)
            summaries.append(summ)
        pd.concat(trial_tables).to_csv(cfg.result_dir / "baseline_trials.csv", index=False)
        pd.DataFrame(summaries).to_csv(cfg.result_dir / "baseline_tuning_summary.csv", index=False)
        print(pd.DataFrame(summaries).round(3).to_string(index=False))
    (cfg.work_dir / "baselines.json").write_text(json.dumps(best, indent=1))
    print(json.dumps(best, indent=1))


if __name__ == "__main__":
    main()