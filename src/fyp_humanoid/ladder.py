"""Builds the baseline ladder: classical methods with tuned parameters + learned refiners, all as
callables Sample -> (T,63), and runs them over samples."""
import json
from pathlib import Path

from tqdm.auto import tqdm

from .baselines import METHODS


def load_baseline_params(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def make_methods(baseline_params=None, models=None, device="cpu"):
    """baseline_params: {method: params} (from scripts/02). models: {label: (model, TrainConfig)}.
    Returns an ordered {name: fn(sample) -> (T,63)}: raw, classical rows, then learned rows."""
    baseline_params = baseline_params or {}
    methods = {}
    for name, fn in METHODS.items():
        params = baseline_params.get(name, {})
        methods[name] = (lambda s, fn=fn, params=params: fn(s, **params))
    if models:
        from .train import refine_sample
        for label, (model, tc) in models.items():
            methods[label] = (lambda s, model=model, tc=tc: refine_sample(model, s, tc, device))
    return methods


def run_methods(samples, methods, verbose=True):
    """-> {method: {sample.key: (T,63)}}"""
    out = {}
    for name, fn in methods.items():
        out[name] = {s.key: fn(s) for s in tqdm(samples, desc=name, disable=not verbose, leave=False)}
    return out
