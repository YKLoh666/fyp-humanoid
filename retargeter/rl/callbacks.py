from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize


class ResidualTrainingCallback(BaseCallback):
    """Persist checkpoints, normalization statistics, reward terms, and episodes."""

    def __init__(
        self,
        output_directory: str | Path,
        *,
        checkpoint_frequency: int,
        reward_log_frequency: int = 1,
        append: bool = False,
    ) -> None:
        """``append``: continue the CSV logs of an earlier run (a resumed training)
        instead of starting them anew; rows keep that run's columns."""
        super().__init__()
        if checkpoint_frequency <= 0 or reward_log_frequency <= 0:
            raise ValueError("Callback frequencies must be positive")
        self.output_directory = Path(output_directory)
        self.append = append
        self.checkpoint_frequency = checkpoint_frequency
        self.reward_log_frequency = reward_log_frequency
        self._reward_file = None
        self._reward_writer: csv.DictWriter | None = None
        self._episode_file = None
        self._episode_writer: csv.DictWriter | None = None

    def _on_training_start(self) -> None:
        (self.output_directory / "model").mkdir(parents=True, exist_ok=True)
        (self.output_directory / "normalization").mkdir(parents=True, exist_ok=True)
        training_directory = self.output_directory / "training"
        training_directory.mkdir(parents=True, exist_ok=True)
        self._reward_file, self._reward_writer = self._open_log(training_directory / "reward_terms.csv")
        self._episode_file, self._episode_writer = self._open_log(training_directory / "episodes.csv")

    def _open_log(self, path: Path):
        """The CSV handle and, when appending to an existing log, a writer with its columns."""
        if self.append and path.is_file() and path.stat().st_size > 0:
            with path.open(newline="", encoding="utf-8") as existing:
                fieldnames = next(csv.reader(existing))
            handle = path.open("a", newline="", encoding="utf-8")
            return handle, csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        return path.open("w", newline="", encoding="utf-8"), None

    def _on_step(self) -> bool:
        infos = list(self.locals.get("infos", []))
        rewards = np.asarray(self.locals.get("rewards", []), dtype=np.float64).reshape(-1)
        if self.num_timesteps % self.reward_log_frequency == 0:
            for environment_index, info in enumerate(infos):
                reward_terms = dict(info.get("reward_terms", {}))
                if not reward_terms:
                    continue
                row: dict[str, object] = {
                    "timesteps": self.num_timesteps,
                    "environment_index": environment_index,
                    "reward": (
                        float(rewards[environment_index])
                        if environment_index < rewards.size
                        else None
                    ),
                    "phase": info.get("phase"),
                    **{f"reward_{key}": value for key, value in reward_terms.items()},
                }
                self._write_reward_row(row)
                for key, value in reward_terms.items():
                    self.logger.record(f"reward_terms/{key}", float(value))
        for info in infos:
            episode_metrics = info.get("episode_metrics")
            if episode_metrics:
                self._write_episode_row(
                    {
                        "timesteps": self.num_timesteps,
                        **dict(episode_metrics),
                    }
                )
        if self.num_timesteps % self.checkpoint_frequency == 0:
            self._save_checkpoint(f"step_{self.num_timesteps:09d}")
        return True

    def _on_training_end(self) -> None:
        self._save_checkpoint("final")
        for handle in (self._reward_file, self._episode_file):
            if handle is not None:
                handle.close()

    def _save_checkpoint(self, name: str) -> None:
        model_path = self.output_directory / "model" / f"sac_{name}"
        self.model.save(str(model_path))
        environment = self.model.get_env()
        if isinstance(environment, VecNormalize):
            environment.save(
                str(self.output_directory / "normalization" / f"vecnormalize_{name}.pkl")
            )
            if name == "final":
                environment.save(
                    str(self.output_directory / "normalization" / "vecnormalize.pkl")
                )

    def _write_reward_row(self, row: Mapping[str, object]) -> None:
        assert self._reward_file is not None
        if self._reward_writer is None:
            self._reward_writer = csv.DictWriter(
                self._reward_file,
                fieldnames=list(row),
            )
            self._reward_writer.writeheader()
        self._reward_writer.writerow(_csv_ready(row))
        self._reward_file.flush()

    def _write_episode_row(self, row: Mapping[str, object]) -> None:
        assert self._episode_file is not None
        if self._episode_writer is None:
            self._episode_writer = csv.DictWriter(
                self._episode_file,
                fieldnames=list(row),
            )
            self._episode_writer.writeheader()
        self._episode_writer.writerow(_csv_ready(row))
        self._episode_file.flush()


def _csv_ready(row: Mapping[str, object]) -> dict[str, object]:
    return {
        key: json.dumps(_json_ready(value), sort_keys=True)
        if isinstance(value, (dict, list, tuple, np.ndarray))
        else _json_ready(value)
        for key, value in row.items()
    }


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value