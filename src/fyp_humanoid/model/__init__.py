"""§6 baselines + their Optuna search spaces."""

from .base import Baseline
from .classic_1euro import OneEuroBaseline
from .classic_hermite import HermiteSavgolBaseline
from .neural_lstm import BiLSTMBaseline


_RNN_SEARCH = {
    "hidden_dim":   {"type": "cat",   "choices": [64, 128, 256]},
    "num_layers":   {"type": "int",   "low": 1, "high": 3},
    "dropout":      {"type": "float", "low": 0.0, "high": 0.3},
    "lr":           {"type": "float", "low": 1e-4, "high": 3e-3, "log": True},
    "batch":        {"type": "cat",   "choices": [32, 64, 128]},
    "weight_decay": {"type": "float", "low": 1e-6, "high": 1e-2, "log": True},
}

REGISTRY = {
    # ---- §6 B1: linear interp + One-Euro filter ---------------------
    "linear_1euro": (OneEuroBaseline, {
        "n_trials": 100,
        "timeout":  600,                 # seconds; classical sweeps are cheap
        "search": {
            "min_cutoff": {"type": "float", "low": 0.1,  "high": 10.0, "log": True},
            "beta":       {"type": "float", "low": 1e-2, "high": 1e2,  "log": True},   # velocity is in m/s: beta < ~1 never opens the cutoff
            "d_cutoff":   {"type": "float", "low": 0.5,  "high": 5.0,  "log": False},
        },
    }),

    # ---- §6 B2: Hermite/SLERP + Savgol (savgol-only for now) --------
    "hermite_savgol": (HermiteSavgolBaseline, {
        "n_trials": 100,
        "timeout":  600,
        "search": {
            "window_length": {"type": "int", "low": 5, "high": 31, "step": 2},
            "polyorder":     {"type": "int", "low": 2, "high": 4},
        },
    }),

    # ---- §6 B3: unconstrained Bi-LSTM ---
    "bilstm": (BiLSTMBaseline, {"n_trials": 30, "timeout": 4 * 3600, "search": _RNN_SEARCH}),
}


CLASSIC = ("linear_1euro", "hermite_savgol")   # no training: tuned by scripts/03_tune_classic.py
NEURAL = ("bilstm",)                           # tuned AND trained by scripts/04_train_models.py


def get_baseline(name: str, **params) -> Baseline:
    if name not in REGISTRY:
        raise KeyError(f"unknown baseline {name}; choose from {list(REGISTRY)}")
    cls, _ = REGISTRY[name]
    return cls(**params)