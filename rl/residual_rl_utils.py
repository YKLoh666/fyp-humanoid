from __future__ import annotations

import copy
import csv
import json
import random
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import torch
import yaml

from environment.dex5_residual_grasp_env import (
    Dex5ResidualGraspConfig,
    Dex5ResidualGraspEnv,
    ResidualRewardWeights,
)
from retargeter.dex5_retargeting import Dex5Kinematics
from retargeter.oakink_to_dex5 import (
    extract_oakink_mano_frames,
    load_mano_model,
    load_oakink_hand_param,
)
from simulation.dex5_physics_scene import DEFAULT_DEX5_URDF, SceneConfig
from simulation.dex5_grasp_environment import TactileEpisodeConfig
from simulation.oakink_dex5_grasp_eval import (
    DEFAULT_LEFT_URDF,
    RetargetedFrame,
    SuccessThresholds,
    retarget_oakink_frames,
)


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

    def __post_init__(self) -> None:
        if self.algorithm != "SAC":
            raise ValueError("Only SAC is implemented for residual Dex5 control")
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
) -> Any:
    """Recursively merge a mapping into a frozen dataclass configuration."""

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
    return _construct_dataclass(type(defaults), values)


def _construct_dataclass(cls, values: Mapping[str, Any]):
    if cls is SceneConfig:
        values = dict(values)
        if "urdf_path" in values:
            values["urdf_path"] = Path(values["urdf_path"])
        for name in (
            "hand_position",
            "hand_quaternion",
            "bottle_position",
            "bottle_quaternion",
            "friction",
        ):
            if name in values:
                values[name] = tuple(values[name])
        return SceneConfig(**values)
    if cls is TactileEpisodeConfig:
        return TactileEpisodeConfig(**values)
    if cls is ResidualRewardWeights:
        return ResidualRewardWeights(**values)
    if cls is SuccessThresholds:
        return SuccessThresholds(**values)
    if cls is Dex5ResidualGraspConfig:
        values = dict(values)
        for name, nested_cls in (
            ("scene_config", SceneConfig),
            ("tactile_config", TactileEpisodeConfig),
            ("thresholds", SuccessThresholds),
            ("reward_weights", ResidualRewardWeights),
        ):
            if isinstance(values.get(name), Mapping):
                values[name] = _construct_dataclass(nested_cls, values[name])
        for name in ("randomization",):
            if name in values:
                values[name] = tuple(values[name])
        for name in ("friction_range", "mass_range"):
            if name in values:
                values[name] = tuple(values[name])
        if values.get("artifact_root") is not None:
            values["artifact_root"] = Path(values["artifact_root"])
        return Dex5ResidualGraspConfig(**values)
    if cls is SacTrainingConfig:
        values = dict(values)
        if "policy_net_arch" in values:
            values["policy_net_arch"] = tuple(values["policy_net_arch"])
        return SacTrainingConfig(**values)
    return cls(**values)


def residual_environment_config_from_mapping(
    mapping: Mapping[str, Any] | None,
) -> Dex5ResidualGraspConfig:
    return merge_dataclass_config(Dex5ResidualGraspConfig(), mapping)


def sac_config_from_mapping(mapping: Mapping[str, Any] | None) -> SacTrainingConfig:
    return merge_dataclass_config(SacTrainingConfig(), mapping)


def load_or_retarget_frames(
    *,
    q_ref_path: str | Path | None,
    oakink_hand: str | Path | None,
    mano_root: str | Path | None,
    side: str = "right",
    urdf_path: str | Path | None = None,
    pose_format: str = "auto",
    quat_order: str = "wxyz",
    frame_stride: int = 1,
    max_frames: int | None = None,
    keep_global_orient: bool = False,
    calibration: str = "neutral",
    retarget_scale: float | None = None,
    retarget_steps: int = 200,
    retarget_lr: float = 0.04,
    smooth_weight: float = 1e-3,
) -> tuple[list[RetargetedFrame], dict[str, object], Path]:
    """Load one fixed q_ref sequence or use the existing OakInk retargeter once."""

    resolved_urdf = Path(
        urdf_path
        or (DEFAULT_DEX5_URDF if side == "right" else DEFAULT_LEFT_URDF)
    )
    kinematics = Dex5Kinematics(resolved_urdf)
    if q_ref_path is not None:
        sequence_path = Path(q_ref_path)
        sequence = np.load(sequence_path)
        if sequence.ndim == 1:
            sequence = sequence[None, :]
        if sequence.ndim != 2 or sequence.shape[1] != len(kinematics.command_joint_names):
            raise ValueError(
                "q_ref sequence must have shape "
                f"(T, {len(kinematics.command_joint_names)}), got {sequence.shape}"
            )
        loss_sequence = _load_q_ref_losses(sequence_path, frame_count=sequence.shape[0])
        frames = [
            RetargetedFrame(
                source_index=index,
                q_ref=np.asarray(q_ref, dtype=np.float32).copy(),
                loss=float(loss_sequence[index]) if loss_sequence is not None else 0.0,
                target_fingertips={
                    finger: np.zeros(3, dtype=np.float32)
                    for finger in ("thumb", "index", "middle", "ring", "little")
                },
                robot_fingertips={},
            )
            for index, q_ref in enumerate(sequence)
        ]
        return frames, {
            "source": "q_ref_sequence",
            "q_ref_path": str(sequence_path),
            "frame_count": len(frames),
            "retarget_loss_source": (
                "saved_metadata" if loss_sequence is not None else "unavailable"
            ),
        }, resolved_urdf

    if oakink_hand is None or mano_root is None:
        raise ValueError("Provide --q-ref-path or both --oakink-hand and --mano-root")
    payload = load_oakink_hand_param(oakink_hand)
    mano_frames = extract_oakink_mano_frames(
        payload,
        pose_format=pose_format,
        quat_order=quat_order,
        frame_stride=frame_stride,
        max_frames=max_frames,
    )
    mano, mano_backend = load_mano_model(mano_root, side=side)
    frames, metadata = retarget_oakink_frames(
        mano_frames,
        mano=mano,
        mano_backend=mano_backend,
        urdf_path=resolved_urdf,
        calibration=calibration,
        keep_global_orient=keep_global_orient,
        retarget_scale=retarget_scale,
        steps=retarget_steps,
        learning_rate=retarget_lr,
        smooth_weight=smooth_weight,
    )
    metadata.update(
        {
            "source": "oakink_mano_retargeting",
            "oakink_hand": str(oakink_hand),
            "mano_root": str(mano_root),
            "mano_backend": mano_backend,
        }
    )
    return frames, metadata, resolved_urdf


def _load_q_ref_losses(
    sequence_path: Path,
    *,
    frame_count: int,
) -> np.ndarray | None:
    """Load optional loss metadata beside a q_ref sequence without guessing values."""

    candidates = (
        sequence_path.with_name("retarget_losses.npy"),
        sequence_path.with_name("q_ref_losses.npy"),
    )
    for candidate in candidates:
        if candidate.is_file():
            values = np.asarray(np.load(candidate), dtype=np.float64).reshape(-1)
            if values.shape == (frame_count,) and np.all(np.isfinite(values)):
                return values
    summary_candidates = (
        sequence_path.with_name("grasp_summary.json"),
        sequence_path.with_name("randomized_grasp_summary.json"),
        sequence_path.with_name("experiment_summary.json"),
        sequence_path.parent / "trials" / "trial_0001" / "grasp_summary.json",
    )
    for candidate in summary_candidates:
        if not candidate.is_file():
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        values = payload.get("retarget_losses")
        if isinstance(values, list):
            array = np.asarray(values, dtype=np.float64).reshape(-1)
            if array.shape == (frame_count,) and np.all(np.isfinite(array)):
                return array
    return None


def build_residual_environment(
    frames: list[RetargetedFrame],
    *,
    environment_config: Dex5ResidualGraspConfig,
    render_mode: str | None = None,
) -> Dex5ResidualGraspEnv:
    return Dex5ResidualGraspEnv(
        frames,
        config=environment_config,
        render_mode=render_mode,
    )


def make_environment_factory(
    frames: list[RetargetedFrame],
    environment_config: Dex5ResidualGraspConfig,
    *,
    rank: int = 0,
    seed: int = 0,
) -> Callable[[], Dex5ResidualGraspEnv]:
    """Create a picklable-ish single-scene factory for SB3 DummyVecEnv."""

    def factory() -> Dex5ResidualGraspEnv:
        environment = build_residual_environment(
            frames,
            environment_config=environment_config,
        )
        environment.reset(seed=seed + rank)
        return environment

    return factory


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_experiment_config(
    output_directory: str | Path,
    *,
    environment_config: Dex5ResidualGraspConfig,
    sac_config: SacTrainingConfig | None,
    frames: list[RetargetedFrame],
    retarget_metadata: Mapping[str, object],
    extra: Mapping[str, object] | None = None,
) -> Path:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    sequence = np.stack([frame.q_ref for frame in frames]).astype(np.float32)
    q_ref_path = output_directory / "q_ref_sequence.npy"
    np.save(q_ref_path, sequence)
    np.save(
        output_directory / "retarget_losses.npy",
        np.asarray([frame.loss for frame in frames], dtype=np.float64),
    )
    q_ref_sha256 = _q_ref_sha256(sequence)
    payload = {
        "environment": _json_ready(asdict(environment_config)),
        "sac": _json_ready(asdict(sac_config)) if sac_config is not None else None,
        "q_ref": {
            "path": str(q_ref_path),
            "sha256": q_ref_sha256,
            "shape": list(sequence.shape),
            "retarget_losses_path": str(output_directory / "retarget_losses.npy"),
            "retarget_losses": [float(frame.loss) for frame in frames],
        },
        "retargeting": _json_ready(dict(retarget_metadata)),
        "extra": _json_ready(dict(extra or {})),
    }
    json_path = output_directory / "config.json"
    yaml_path = output_directory / "config.yaml"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return json_path


def save_evaluation_rows(
    output_directory: str | Path,
    rows: list[Mapping[str, object]],
    *,
    summary: Mapping[str, object],
) -> tuple[Path, Path]:
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    csv_path = output_directory / "episodes.csv"
    summary_path = output_directory / "summary.json"
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([_csv_ready(row) for row in rows])
    summary_path.write_text(
        json.dumps(_json_ready(dict(summary)), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return csv_path, summary_path


def _q_ref_sha256(sequence: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(
        np.ascontiguousarray(sequence.astype(np.float32)).tobytes()
    ).hexdigest()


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