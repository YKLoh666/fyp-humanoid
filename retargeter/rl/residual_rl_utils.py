"""Shared RL helpers: the project root, seed ranges, YAML configs and the SAC settings.

The OakInk residual-grasp helpers that also lived here (its environment config, factory and
experiment records) were split out on 2026-12-07 into ``rl/oakink_residual_utils.py``, now in
``recycle_bin/`` with the rest of that experiment.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def expand_seed_range(config: Mapping[str, Any], name: str) -> set[int]:
    """Expand a configured inclusive seed range, validating its shape."""

    ranges = config.get("seeds", {})
    values = ranges.get(name, {}) if isinstance(ranges, Mapping) else {}
    if not isinstance(values, Mapping) or "start" not in values or "end" not in values:
        return set()
    start = int(values["start"])
    end = int(values["end"])
    if end < start:
        raise ValueError(f"seeds.{name}.end must be >= seeds.{name}.start")
    return set(range(start, end + 1))


def validate_seed_ranges(config: Mapping[str, Any]) -> tuple[set[int], set[int]]:
    """Return train/test seeds and reject overlap before an experiment starts."""

    train = expand_seed_range(config, "train")
    test = expand_seed_range(config, "test")
    if train and test and not train.isdisjoint(test):
        raise ValueError("Training and test seed ranges must be disjoint")
    return train, test


@dataclass(frozen=True)
class SacTrainingConfig:
    """SB3 SAC hyperparameters stored with every residual experiment."""

    algorithm: str = "SAC"
    learning_rate: float = 3e-4
    buffer_size: int = 100_000
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    learning_starts: int = 1_000
    train_freq: int = 1
    gradient_steps: int = 1
    ent_coef: str | float = "auto"
    target_entropy: str | float = "auto"
    total_timesteps: int = 10_000
    checkpoint_frequency: int = 5_000
    seed: int = 0
    normalize_observations: bool = True
    normalize_rewards: bool = False
    device: str = "auto"
    policy: str = "MlpPolicy"
    policy_net_arch: tuple[int, int] = (256, 256)
    # "uniform" fills the first learning_starts steps with actions drawn
    # uniformly from the action space (the Stable-Baselines3 default);
    # "policy" takes them from the current policy instead, so with a
    # zero-initialised policy the warm-up episodes stay close to the baseline.
    warmup_actions: str = "uniform"
    # Hold the actor's learning rate at zero for this many timesteps so the
    # critic learns from near-baseline data first (critic burn-in); 0 = off.
    actor_learning_starts: int = 0
    # Multiplies the actor's learning rate only (critic and entropy keep the
    # full rate), so the residual drifts slowly enough for the critic to keep up.
    actor_learning_rate_scale: float = 1.0
    # Multiplies the entropy coefficient's learning rate; 0 keeps it at its start (with init_from,
    # the source's). See ResidualSAC.
    entropy_learning_rate_scale: float = 1.0
    # Zero the policy's output layer so the initial deterministic action is
    # exactly zero residual, i.e. the untrained policy is the baseline.
    zero_initial_residual: bool = False
    # Initial log standard deviation (before tanh) of the exploration noise;
    # None keeps the Stable-Baselines3 initialisation (about 0, std 1).
    initial_log_std: float | None = None
    # Parallel environments (SubprocVecEnv when above 1), a replay buffer that
    # stores each observation once, and torch threads per run (None = torch's choice).
    n_envs: int = 1
    optimize_memory_usage: bool = False
    torch_threads: int | None = None
    # Warm start: a run directory whose chosen checkpoint (model/selected_checkpoint.json; else its
    # final model) gives the initial actor, critics, entropy coefficient and observation
    # normalisation. Its environment must match apart from the rewards. None = a fresh policy.
    init_from: str | None = None

    def __post_init__(self) -> None:
        if self.algorithm != "SAC":
            raise ValueError("Only SAC is implemented for residual Dex5 control")
        if self.warmup_actions not in {"uniform", "policy"}:
            raise ValueError("warmup_actions must be 'uniform' or 'policy'")
        if int(self.actor_learning_starts) < 0:
            raise ValueError("actor_learning_starts must be nonnegative")
        if not 0.0 < float(self.actor_learning_rate_scale) <= 1.0:
            raise ValueError("actor_learning_rate_scale must be in (0, 1]")
        if not 0.0 <= float(self.entropy_learning_rate_scale) <= 1.0:
            raise ValueError("entropy_learning_rate_scale must be in [0, 1]")
        for name in (
            "learning_rate",
            "gamma",
            "tau",
        ):
            if float(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "buffer_size",
            "batch_size",
            "learning_starts",
            "train_freq",
            "gradient_steps",
            "total_timesteps",
            "checkpoint_frequency",
            "n_envs",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration without silently accepting a non-mapping root."""

    config_path = Path(path)
    with config_path.open(encoding="utf-8") as config_file:
        payload = yaml.safe_load(config_file) or {}
    if not isinstance(payload, dict):
        raise ValueError("Top-level YAML configuration must be a mapping")
    return payload


def merge_dataclass_config(
    defaults: Any,
    overrides: Mapping[str, Any] | None,
    *,
    construct: Callable[[type, Mapping[str, Any]], Any] | None = None,
) -> Any:
    """Recursively merge a mapping into a frozen dataclass configuration.

    ``construct(cls, values)`` builds the merged dataclass (default: ``_construct_dataclass``);
    a caller with nested dataclasses passes one that rebuilds them.
    """

    if not overrides:
        return defaults
    values = asdict(defaults)
    for key, value in overrides.items():
        if key not in values:
            raise ValueError(f"Unsupported configuration key: {key}")
        if isinstance(values[key], dict) and isinstance(value, Mapping):
            values[key] = {**values[key], **dict(value)}
        else:
            values[key] = value
    return (construct or _construct_dataclass)(type(defaults), values)


def _construct_dataclass(cls, values: Mapping[str, Any]):
    if cls is SacTrainingConfig:
        values = dict(values)
        if "policy_net_arch" in values:
            values["policy_net_arch"] = tuple(values["policy_net_arch"])
        return SacTrainingConfig(**values)
    return cls(**values)


def sac_config_from_mapping(mapping: Mapping[str, Any] | None) -> SacTrainingConfig:
    return merge_dataclass_config(SacTrainingConfig(), mapping)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
