import multiprocessing as mp
import os

import numpy as np
import pandas as pd

from .baselines import METHODS
from .evaluate import scored_mpjpe

# kind: 'float' | 'log' | 'int' | 'odd' (odd integers, for filter windows)
SPACES = {
    "hampel_linear": dict(win=("odd", 5, 41), k=("float", 0.0, 20.0), floor=("log", 0.01, 0.3)),
    "hampel_linear_savgol": dict(win=("odd", 5, 41), k=("float", 0.0, 20.0), floor=("log", 0.01, 0.3),
                                 sg_window=("odd", 5, 51), sg_poly=("int", 2, 4)),
    "kalman_rts": dict(q=("log", 1e-9, 1e-2), r=("log", 1e-6, 1e-2), gate=("float", 2.0, 12.0)),
}
DEFAULTS = {
    "hampel_linear": dict(win=15, k=3.0, floor=0.02),
    "hampel_linear_savgol": dict(win=15, k=3.0, floor=0.02, sg_window=9, sg_poly=2),
    "kalman_rts": dict(q=1e-5, r=1e-4, gate=4.0),
}
TRIALS = {"hampel_linear": 30, "hampel_linear_savgol": 30, "kalman_rts": 50}

_SAMPLES = []          # inherited by forked workers


def subsample_samples(samples, n, seed=0):
    """Stratified by subject: shuffle within each subject, then take round-robin until n."""
    if n is None or n >= len(samples):
        return list(samples)
    rng = np.random.default_rng(seed)
    by = {}
    for s in sorted(samples, key=lambda s: s.key):
        by.setdefault(s.subject, []).append(s)
    for v in by.values():
        rng.shuffle(v)
    out, i = [], 0
    while len(out) < n:
        for v in by.values():
            if i < len(v) and len(out) < n:
                out.append(v[i])
        i += 1
    return out


def _score_chunk(args):
    name, params, lo, hi = args
    fn = METHODS[name]
    return [scored_mpjpe(s, fn(s, **params)) for s in _SAMPLES[lo:hi]]


class _Scorer:
    """Mean per-sequence scored MPJPE (cm) of a method on a fixed list of samples, optionally across processes."""

    def __init__(self, samples, n_jobs):
        global _SAMPLES
        _SAMPLES = list(samples)
        self.n = len(_SAMPLES)
        can_fork = "fork" in mp.get_all_start_methods()
        self.n_jobs = max(1, n_jobs) if can_fork else 1
        self.pool = mp.get_context("fork").Pool(self.n_jobs) if self.n_jobs > 1 else None

    def __call__(self, name, params):
        if self.pool is None:
            vals = _score_chunk((name, params, 0, self.n))
        else:
            edges = np.linspace(0, self.n, self.n_jobs * 2 + 1).astype(int)
            parts = self.pool.map(_score_chunk, [(name, params, a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a])
            vals = [v for p in parts for v in p]
        return float(np.nanmean(vals))

    def close(self):
        if self.pool is not None:
            self.pool.close(); self.pool.join()


def _suggest(trial, space, fixed):
    p = dict(fixed)
    for name, (kind, lo, hi) in space.items():
        if name in fixed:
            continue
        if kind == "log":
            p[name] = trial.suggest_float(name, lo, hi, log=True)
        elif kind == "float":
            p[name] = trial.suggest_float(name, lo, hi)
        elif kind == "int":
            p[name] = trial.suggest_int(name, lo, hi)
        elif kind == "odd":
            p[name] = trial.suggest_int(name, lo, hi, step=2)
        else:
            raise ValueError(kind)
    return p


def _edge_warnings(best, space, fixed, tol=0.03):
    """Parameters that ended up within `tol` of their range bounds: the range, not the data, may be limiting."""
    out = []
    for name, (kind, lo, hi) in space.items():
        if name in fixed:
            continue
        v = best[name]
        pos = (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if kind == "log" else (v - lo) / (hi - lo)
        if pos < tol or pos > 1 - tol:
            out.append(f"{name}={v:.4g} is at the {'lower' if pos < 0.5 else 'upper'} edge of its range [{lo}, {hi}]; "
                       f"widen it in tuning.SPACES")
    return out


def tune_search(samples, name, n_trials=None, subsample=100, n_jobs=None, seed=0, fixed=None, init=None,
                patience=20, min_rel_gain=0.002, log=print):
    """Search `name`'s parameters on dev `samples`. Returns (best params, trials DataFrame, summary dict).
      fixed:    parameters held constant (e.g. the Hampel gate when tuning only the smoother)
      init:     extra starting points (e.g. a previous best); the defaults are always tried first
      patience: stop when the best value has not improved by min_rel_gain (relative) in this many trials"""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    space, fixed = SPACES[name], dict(fixed or {})
    n_trials = n_trials or TRIALS[name]
    n_jobs = n_jobs or os.cpu_count() or 1
    sub = subsample_samples(samples, subsample, seed)
    scorer_sub = _Scorer(sub, n_jobs)
    try:
        study = optuna.create_study(direction="minimize",
                                    sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(10, n_trials)))
        for start in [{**DEFAULTS[name], **fixed}] + list(init or []):
            study.enqueue_trial({k: v for k, v in start.items() if k in space and k not in fixed})
        history = []

        def objective(trial):
            return scorer_sub(name, _suggest(trial, space, fixed))

        def stop_when_flat(study, trial):
            history.append(study.best_value)
            if len(history) > patience and history[-patience - 1] - history[-1] < min_rel_gain * history[-patience - 1]:
                study.stop()

        study.optimize(objective, n_trials=n_trials, callbacks=[stop_when_flat])
    finally:
        scorer_sub.close()

    best = {**fixed, **{k: v for k, v in study.best_params.items()}}
    default = {**DEFAULTS[name], **fixed}
    scorer_full = _Scorer(samples, n_jobs)                       # confirm on ALL dev data
    try:
        full_best, full_default = scorer_full(name, best), scorer_full(name, default)
    finally:
        scorer_full.close()
    summary = dict(method=name, trials_run=len(study.trials), subsample=len(sub), dev_total=len(samples),
                   subsample_best=study.best_value, full_dev_best=full_best, full_dev_default=full_default)
    log(f"[tune] {name}: {len(study.trials)} trials on {len(sub)}/{len(samples)} hand-sequences | "
        f"all-dev MPJPE: tuned {full_best:.3f} cm vs default {full_default:.3f} cm | {best}")
    if full_best > summary["subsample_best"] * 1.05:
        log(f"[tune] note {name}: all-dev score is >5% worse than the subsample score; "
            f"raise --subsample if the winner looks unstable")
    for w in _edge_warnings(best, space, fixed):
        log(f"[tune] WARNING {name}: {w}")
    trials = pd.DataFrame([dict(value=t.value, **t.params) for t in study.trials if t.value is not None])
    return best, trials.sort_values("value").reset_index(drop=True), summary