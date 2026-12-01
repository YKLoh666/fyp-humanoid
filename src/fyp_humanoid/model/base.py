"""Base interface for all baselines (§6 comparison group).

Every baseline consumes a batch of windows from `data.sample_batch` /
`data.make_val_set` and returns a reconstruction aligned with `batch["gt"]`:

    batch["x"]     (B, T, 63+AUX)   model input (joints + detector aux)
    batch["base"]  (B, T, 63)       interpolated base trajectory
    batch["gt"]    (B, T, 63)       clean GT (target)
    batch["ok"]    (B, T)           1 where the frame is scored (within span + GT near-view)

`predict(batch)` -> (B, T, 63), same centred frame as `base` and `gt`.

`fit()` is a no-op for classical baselines. `save` / `load` persist `params`
(and, for neural baselines, the state dict).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional


class Baseline(ABC):
    name: str = "baseline"

    def __init__(self, **params):
        self.params: dict = dict(params)

    # ---- trained baselines override; classical is a no-op -------------
    def fit(self, train_samples, tc, *, val_windows=None,
            trial=None, verbose: bool = True) -> "Baseline":
        return self

    # ---- reconstruction ------------------------------------------------
    @abstractmethod
    def predict(self, batch: dict):
        """Return (B, T, 63) reconstruction aligned with batch['gt']."""

    # ---- persistence ---------------------------------------------------
    def save(self, path) -> None:
        import json
        path = Path(path); path.mkdir(parents=True, exist_ok=True)
        (path / "params.json").write_text(json.dumps(self.params, indent=2, default=str))

    @classmethod
    def from_dir(cls, path) -> "Baseline":
        import json
        path = Path(path)
        return cls(**json.loads((path / "params.json").read_text()))