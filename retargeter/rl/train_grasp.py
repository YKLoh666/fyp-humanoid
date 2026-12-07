"""Train SAC residuals on a retargeted ARCTIC grasp or a whole ARCTIC sequence.

    python -m rl.train_grasp --config configs/arctic_grasp_sac.yaml --seed 0      # first ketchup grasp
    python -m rl.train_grasp --config configs/arctic_sequence_sac.yaml --seed 0   # the whole sequence

The config's ``task`` chooses the environment: ``grasp``
(``environment/arctic_grasp_env.py``, the default) or ``sequence``
(``environment/arctic_sequence_env.py``). The policy starts as the baseline
(zero residual, small exploration noise; see ``rl/train_sac.py``).

For ``sequence`` a curriculum lengthens the episode: it ends first at the rest
after the first carry, and moves to the next rest once the episodes run to the
current one (from the start) succeed often enough (``curriculum``:
``stage_success`` over the last ``window`` such episodes). With
``max_stage_frames`` long stretches get extra, evenly spaced ends, so that
part of a long carry already earns the success bonus. Its state is in
``training/curriculum.json``.

Output in ``output/rl/<experiment>_seed_<seed>``: the SAC model and
VecNormalize statistics (``model/``, ``normalization/``), ``config.json``,
per-step reward terms and per-episode metrics (``training/``).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Mapping

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from environment.arctic_grasp_env import ArcticGraspConfig, ArcticGraspEnv, GraspRewardWeights
from environment.arctic_sequence_env import (
    SIDES as SEQUENCE_SIDES,
    ArcticSequenceConfig,
    ArcticSequenceEnv,
    SequenceRewardWeights,
    evaluation_config as sequence_evaluation_config,
)
from rl.callbacks import ResidualTrainingCallback
from rl.residual_rl_utils import (
    PROJECT_ROOT,
    load_yaml_config,
    sac_config_from_mapping,
    seed_everything,
    validate_seed_ranges,
)
from rl.train_sac import ResidualSAC, initialise_residual_policy


# task -> (environment, its config, its reward weights, the config for evaluation)
TASKS: dict[str, tuple[type, type, type, Callable]] = {
    "grasp": (ArcticGraspEnv, ArcticGraspConfig, GraspRewardWeights, lambda config: config),
    "sequence": (ArcticSequenceEnv, ArcticSequenceConfig, SequenceRewardWeights, sequence_evaluation_config),
}
RANGE_KEYS = ("mass_range", "friction_range", "active_sides", "segment_kinds")  # YAML lists -> tuples


def config_from_mapping(task: str, mapping: Mapping[str, Any] | None):
    """The task's environment config from a YAML mapping (nested ``rewards``, lists for ranges)."""
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; known: {', '.join(TASKS)}")
    _, config_class, rewards_class, _ = TASKS[task]
    values = dict(mapping or {})
    unknown = set(values) - set(config_class.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unsupported environment keys: {sorted(unknown)}")
    if isinstance(values.get("rewards"), Mapping):
        rewards = dict(values["rewards"])
        unknown = set(rewards) - set(rewards_class.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unsupported reward keys: {sorted(unknown)}")
        values["rewards"] = rewards_class(**rewards)
    for name in RANGE_KEYS:
        if values.get(name) is not None:
            values[name] = tuple(values[name])
    return config_class(**values)


def grasp_config_from_mapping(mapping: Mapping[str, Any] | None) -> ArcticGraspConfig:
    return config_from_mapping("grasp", mapping)


def make_environment(task: str, config):
    return TASKS[task][0](config)


def load_experiment(experiment_dir: Path, *, for_evaluation: bool = True) -> tuple[str, Any]:
    """The task and environment config of a trained run (for evaluation: no curriculum)."""
    payload = json.loads((Path(experiment_dir) / "config.json").read_text(encoding="utf-8"))
    task = payload.get("task", "grasp")
    # Runs saved before the slip input was fixed (no observe_slip key) were trained observing 0 there.
    config = config_from_mapping(task, {"observe_slip": False, **payload["environment"]})
    return task, (TASKS[task][3](config) if for_evaluation else config)


def resumed_environment(experiment_dir: Path, mapping: Mapping[str, Any] | None, config):
    """``config`` (from the YAML) with the observation the run in ``experiment_dir`` was trained on:
    --resume must not switch the slip input of a run from before the fix on."""
    trained = load_experiment(experiment_dir, for_evaluation=False)[1].observe_slip
    if "observe_slip" in (mapping or {}) and bool(mapping["observe_slip"]) != trained:
        raise ValueError(f"{experiment_dir} was trained with observe_slip {trained}; the config sets {mapping['observe_slip']}")
    return replace(config, observe_slip=trained)


def split_stage_ends(stage_ends: list[int], start_frame: int, max_stage_frames: int | None) -> list[int]:
    """Add evenly spaced ends so that no stage is longer than ``max_stage_frames`` frames.

    A long carry (ketchup_grab_01's second: the left hand's fast pickup, then turning
    the bottle upside down) otherwise pays its success bonus only after all of it.
    """
    if not max_stage_frames:
        return list(stage_ends)
    ends, previous = [], start_frame
    for end in stage_ends:
        pieces = max(1, -(-(end - previous) // int(max_stage_frames)))  # ceil
        ends.extend(previous + round(index * (end - previous) / pieces) for index in range(1, pieces))
        ends.append(end)
        previous = end
    return ends


class CurriculumCallback(BaseCallback):
    """Moves the episode horizon to the next stage when episodes to the current one succeed often enough."""

    def __init__(self, stage_ends: list[int], start_frame: int, output_dir: Path, *, stage_success: float, window: int):
        super().__init__()
        self.stage_ends = list(stage_ends)
        self.start_frame = start_frame
        self.path = Path(output_dir) / "training" / "curriculum.json"
        self.stage_success = stage_success
        self.window = window
        self.stage = 0
        self.results: list[bool] = []
        self.history: list[dict[str, int]] = []
        if self.path.is_file():  # resuming
            state = json.loads(self.path.read_text(encoding="utf-8"))
            self.stage, self.history = int(state["stage"]), list(state["history"])
            saved = [int(end) for end in state.get("stage_ends", self.stage_ends)]
            if saved != self.stage_ends:
                # The stages changed: continue at the first new end past the last one passed.
                passed = saved[self.stage - 1] if self.stage > 0 else start_frame
                self.stage = next(index for index, end in enumerate(self.stage_ends) if end > passed)
                self.history.append({"stage": self.stage, "horizon": self.horizon, "stage_ends_changed_at": passed})

    @property
    def horizon(self) -> int:
        return self.stage_ends[self.stage]

    def _on_training_start(self) -> None:
        self.training_env.env_method("set_horizon", self.horizon)
        self._save()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            metrics = info.get("episode_metrics")
            if not metrics or metrics["start_frame"] != self.start_frame or metrics["horizon"] != self.horizon:
                continue
            self.results = (self.results + [bool(metrics["success"])])[-self.window :]
            if (
                len(self.results) == self.window
                and sum(self.results) / self.window >= self.stage_success
                and self.stage + 1 < len(self.stage_ends)
            ):
                self.stage += 1
                self.results = []
                self.history.append({"stage": self.stage, "horizon": self.horizon, "timesteps": int(self.num_timesteps)})
                self.training_env.env_method("set_horizon", self.horizon)
                self._save()
                print(f"curriculum: stage {self.stage}, episodes now end at frame {self.horizon}", flush=True)
        self.logger.record("curriculum/stage", self.stage)
        self.logger.record("curriculum/horizon", self.horizon)
        return True

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps({"stage": self.stage, "horizon": self.horizon, "stage_ends": self.stage_ends, "history": self.history}, indent=2),
            encoding="utf-8",
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SAC residuals for a retargeted ARCTIC grasp or sequence.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "arctic_grasp_sac.yaml")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--skip-env-check", action="store_true", help="Skip Stable-Baselines3's environment checker.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the run in the output directory from its newest saved model (sac_final.zip, or the "
        "latest step checkpoint if the run was stopped) up to total_timesteps. The replay buffer is not "
        "saved: it is refilled with learning_starts steps of the current policy before updates resume.",
    )
    parser.add_argument(
        "--reset-hand",
        action="append",
        choices=SEQUENCE_SIDES,
        default=[],
        help="With --resume (sequence task): set this hand's actions back to the initial policy (zero "
        "residual, initial_log_std), keeping the rest; for a hand whose actions saturated on a bad habit.",
    )
    args = parser.parse_args()
    if args.total_timesteps is not None and args.total_timesteps <= 0:
        parser.error("--total-timesteps must be positive")
    if args.reset_hand and not args.resume:
        parser.error("--reset-hand needs --resume")
    return args


def _vec_env(task: str, config, n_envs: int, seed: int):
    factories = [lambda: make_environment(task, config) for _ in range(n_envs)]
    vec_env = SubprocVecEnv(factories, start_method="spawn") if n_envs > 1 else DummyVecEnv(factories)
    vec_env.seed(seed)
    return vec_env


def main() -> int:
    args = _parse_args()
    payload = load_yaml_config(args.config)
    task = payload.get("task", "grasp")
    train_seeds, _ = validate_seed_ranges(payload)
    environment_config = config_from_mapping(task, payload.get("environment"))
    sac_config = sac_config_from_mapping(payload.get("sac"))
    if args.total_timesteps is not None:
        sac_config = replace(sac_config, total_timesteps=args.total_timesteps)
    if args.seed is not None:
        sac_config = replace(sac_config, seed=args.seed)
    if train_seeds and sac_config.seed not in train_seeds:
        raise ValueError("Training seed is outside configured seeds.train range")
    if sac_config.checkpoint_frequency % sac_config.n_envs:
        raise ValueError("checkpoint_frequency must be a multiple of n_envs")
    name = payload.get("experiment", f"{environment_config.object_name}_{task}")
    output_dir = args.output_dir or PROJECT_ROOT / "output" / "rl" / f"{name}_seed_{sac_config.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        environment_config = resumed_environment(output_dir, payload.get("environment"), environment_config)
    seed_everything(sac_config.seed)
    if sac_config.torch_threads:
        import torch

        torch.set_num_threads(int(sac_config.torch_threads))

    validation = make_environment(task, environment_config)
    try:
        interface = validation.interface_spec()
        if not args.skip_env_check:
            check_env(validation, warn=True, skip_render_check=True)
    finally:
        validation.close()
    curriculum = dict(payload.get("curriculum") or {})
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "task": task,
                "environment": asdict(environment_config),
                "sac": asdict(sac_config),
                "curriculum": curriculum,
                "interface": interface,
                "seeds": payload.get("seeds", {}),
                "source_config": str(args.config),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    callbacks: list[BaseCallback] = []
    training_config = environment_config
    if not args.resume:
        (output_dir / "training" / "curriculum.json").unlink(missing_ok=True)
    if task == "sequence" and curriculum.get("enabled", True):
        stage = CurriculumCallback(
            split_stage_ends(interface["stage_ends"], interface["start_frame"], curriculum.get("max_stage_frames")),
            interface["start_frame"],
            output_dir,
            stage_success=float(curriculum.get("stage_success", 0.6)),
            window=int(curriculum.get("window", 50)),
        )
        training_config = replace(environment_config, horizon_frame=stage.horizon)
        callbacks.append(stage)
    log_frequency = int(payload.get("reward_log_frequency", 1))

    if args.resume:
        if args.reset_hand and task != "sequence":
            raise ValueError("--reset-hand is for the two-hand sequence task")
        return _resume(output_dir, task, training_config, sac_config, callbacks, log_frequency, args.reset_hand)
    source = warm_start_source(sac_config.init_from, task, environment_config) if sac_config.init_from else None
    raw_env = _vec_env(task, training_config, sac_config.n_envs, sac_config.seed)
    if source is not None:
        # The source's observation normalisation: its policy expects observations scaled as it saw them.
        vec_env = VecNormalize.load(str(source[1]), raw_env)
        vec_env.training = True
        vec_env.norm_obs = sac_config.normalize_observations
        vec_env.norm_reward = sac_config.normalize_rewards
    else:
        vec_env = VecNormalize(
            raw_env,
            norm_obs=sac_config.normalize_observations,
            norm_reward=sac_config.normalize_rewards,
            clip_obs=10.0,
        )
    model = ResidualSAC(
        sac_config.policy,
        vec_env,
        learning_rate=sac_config.learning_rate,
        buffer_size=sac_config.buffer_size,
        batch_size=sac_config.batch_size,
        gamma=sac_config.gamma,
        tau=sac_config.tau,
        learning_starts=sac_config.learning_starts,
        train_freq=sac_config.train_freq,
        gradient_steps=sac_config.gradient_steps,
        ent_coef=sac_config.ent_coef,
        target_entropy=sac_config.target_entropy,
        optimize_memory_usage=sac_config.optimize_memory_usage,
        replay_buffer_kwargs={"handle_timeout_termination": False} if sac_config.optimize_memory_usage else None,
        policy_kwargs={"net_arch": list(sac_config.policy_net_arch)},
        seed=sac_config.seed,
        device=sac_config.device,
        verbose=1,
        tensorboard_log=str(output_dir / "training" / "tensorboard"),
        warmup_actions=sac_config.warmup_actions,
        actor_learning_starts=sac_config.actor_learning_starts,
        actor_learning_rate_scale=sac_config.actor_learning_rate_scale,
        entropy_learning_rate_scale=sac_config.entropy_learning_rate_scale,
    )
    if source is not None:
        warm_start(model, source[0])
        print(f"Warm start from {source[0]}", flush=True)
    elif sac_config.zero_initial_residual or sac_config.initial_log_std is not None:
        initialise_residual_policy(model, zero_mean=sac_config.zero_initial_residual, log_std=sac_config.initial_log_std)
    logger = ResidualTrainingCallback(
        output_dir, checkpoint_frequency=sac_config.checkpoint_frequency, reward_log_frequency=log_frequency
    )
    try:
        model.learn(total_timesteps=sac_config.total_timesteps, callback=CallbackList([logger, *callbacks]), progress_bar=False)
    finally:
        vec_env.close()
    print(f"SAC model: {output_dir / 'model' / 'sac_final.zip'}")
    print(f"VecNormalize: {output_dir / 'normalization' / 'vecnormalize.pkl'}")
    return 0


# Settings a warm start may change: the rewards, and what only chooses episodes.
WARM_START_FREE_KEYS = (
    "rewards", "firmness", "start_states", "horizon_frame", "random_start_probability", "ghost",
    "bottle_split", "bottle_split_seeds", "bottle_id",
    # Which episodes a run trains on, not what its policy sees or does: a skill-chain policy (one window
    # of one recording) warm-starts the general one-hand policies on a demo set (configs/general_carry_sac.yaml),
    # and those warm-start a fine-tune on one new recording (rl/finetune_demo.py).
    "start_frame", "end_frame", "position_noise", "yaw_noise_deg",
    "demos", "demo_split", "demo_split_seeds", "demo_id", "segment", "segment_kinds", "hand_sources", "hand_source",
    # A fine-tune may hand the approach back to the replay (the source policy acted from the window start).
    "act_from_grasp",
)


def warm_start_source(init_from: str, task: str, config) -> tuple[Path, Path]:
    """The model and normalisation files a run starts from (``sac.init_from``): the source run's chosen
    checkpoint, else its final model. Its task and environment must match apart from the rewards."""
    source_dir = Path(init_from)
    if not source_dir.is_absolute():
        source_dir = PROJECT_ROOT / source_dir
    source_task, trained = load_experiment(source_dir, for_evaluation=False)
    if source_task != task or type(trained) is not type(config):
        raise ValueError(f"init_from {source_dir} is a {source_task} run, this is a {task} run")
    expected = {key: value for key, value in asdict(config).items() if key not in WARM_START_FREE_KEYS}
    actual = {key: value for key, value in asdict(trained).items() if key not in WARM_START_FREE_KEYS}
    differences = sorted(key for key in expected if expected[key] != actual.get(key))
    if differences:
        raise ValueError(f"init_from {source_dir} was trained with other environment settings: {differences}")
    selected = source_dir / "model" / SELECTED_CHECKPOINT
    checkpoint = resolve_checkpoint(source_dir, "selected" if selected.is_file() else "final")
    model_path = source_dir / "model" / f"sac_{checkpoint}.zip"
    normalizer_path = source_dir / "normalization" / ("vecnormalize.pkl" if checkpoint == "final" else f"vecnormalize_{checkpoint}.pkl")
    for path in (model_path, normalizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"init_from: {path} is missing")
    return model_path, normalizer_path


def warm_start(model: SAC, model_path: Path) -> None:
    """Copy a saved model's actor, critics and entropy coefficient into ``model`` (fresh optimisers)."""
    import torch

    source = SAC.load(str(model_path), device="cpu", buffer_size=1)  # its networks only, not its replay buffer
    if source.observation_space.shape != model.observation_space.shape or source.action_space.shape != model.action_space.shape:
        raise ValueError(f"{model_path}: observation/action sizes {source.observation_space.shape}/{source.action_space.shape}, "
                         f"this run {model.observation_space.shape}/{model.action_space.shape}")
    model.policy.load_state_dict(source.policy.state_dict())
    if getattr(model, "log_ent_coef", None) is not None and getattr(source, "log_ent_coef", None) is not None:
        with torch.no_grad():
            model.log_ent_coef.copy_(source.log_ent_coef.detach().to(model.log_ent_coef.device))


def resume_files(output_dir: Path) -> tuple[Path, Path]:
    """The newest saved model and its normalisation: the final pair, or a step checkpoint
    when the run was stopped (a reboot) before it finished or after it was resumed."""
    pairs = [(output_dir / "model" / "sac_final.zip", output_dir / "normalization" / "vecnormalize.pkl")]
    for model_path in (output_dir / "model").glob("sac_step_*.zip"):
        name = model_path.stem.removeprefix("sac_")
        pairs.append((model_path, output_dir / "normalization" / f"vecnormalize_{name}.pkl"))
    pairs = [pair for pair in pairs if pair[0].is_file() and pair[1].is_file()]
    if not pairs:
        raise FileNotFoundError(f"{output_dir} has no saved model to resume from")
    return max(pairs, key=lambda pair: pair[0].stat().st_mtime)


def _truncate_logs(output_dir: Path, done: int) -> None:
    """Move log rows written after the resumed checkpoint (by a run that was stopped) aside."""
    import csv

    for name in ("episodes.csv", "reward_terms.csv"):
        path = output_dir / "training" / name
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.reader(handle))
        if len(rows) < 2:
            continue
        header, body = rows[0], rows[1:]
        column = header.index("timesteps")
        later = [row for row in body if row and int(float(row[column])) > done]
        if not later:
            continue
        kept = [row for row in body if row and int(float(row[column])) <= done]
        aside = path.with_name(f"{path.stem}_after_{done}.csv")
        if aside.is_file():  # resumed from this checkpoint before: keep both stopped tails
            with aside.open("a", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerows(later)
        else:
            with aside.open("w", newline="", encoding="utf-8") as handle:
                csv.writer(handle).writerows([header, *later])
        with path.open("w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows([header, *kept])
        print(f"{path.name}: moved {len(later)} rows after step {done} to {path.stem}_after_{done}.csv", flush=True)


def hand_outputs(action_size: int, side: str) -> slice:
    """The sequence task's actions of one hand (``SEQUENCE_SIDES`` order, equal blocks)."""
    per_side = action_size // len(SEQUENCE_SIDES)
    index = SEQUENCE_SIDES.index(side)
    return slice(index * per_side, (index + 1) * per_side)


def _resume(
    output_dir: Path, task: str, config, sac_config, callbacks: list, log_frequency: int, reset_hands=()
) -> int:
    model_path, normalizer_path = resume_files(output_dir)
    vec_env = _vec_env(task, config, sac_config.n_envs, sac_config.seed)
    vec_env = VecNormalize.load(str(normalizer_path), vec_env)
    vec_env.training = True
    model = ResidualSAC.load(str(model_path), env=vec_env, device=sac_config.device)
    done = int(model.num_timesteps)
    if done >= sac_config.total_timesteps:
        raise ValueError(f"{output_dir} already has {done} steps; raise --total-timesteps to continue")
    print(f"Resuming from {model_path.name} ({done} steps)", flush=True)
    _truncate_logs(output_dir, done)
    for side in reset_hands:
        initialise_residual_policy(
            model,
            zero_mean=True,
            log_std=sac_config.initial_log_std,
            outputs=hand_outputs(model.action_space.shape[0], side),
        )
        print(f"{side} hand's actions reset to the initial policy", flush=True)
    history = output_dir / "training" / "resumes.json"
    entries = json.loads(history.read_text(encoding="utf-8")) if history.is_file() else []
    entries.append({"from": model_path.name, "timesteps": done, "reset_hands": list(reset_hands)})
    history.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    # New episode conditions (not a replay of the first run's), and a refilled buffer.
    vec_env.seed(sac_config.seed + done)
    model.learning_starts = done + sac_config.learning_starts
    logger = ResidualTrainingCallback(
        output_dir, checkpoint_frequency=sac_config.checkpoint_frequency, reward_log_frequency=log_frequency, append=True
    )
    try:
        model.learn(
            total_timesteps=sac_config.total_timesteps - done,
            callback=CallbackList([logger, *callbacks]),
            reset_num_timesteps=False,
            progress_bar=False,
        )
    finally:
        vec_env.close()
    print(f"Resumed from {done} to {model.num_timesteps} steps: {output_dir / 'model' / 'sac_final.zip'}")
    return 0


SELECTED_CHECKPOINT = "selected_checkpoint.json"


def resolve_checkpoint(experiment_dir: Path, checkpoint: str = "final") -> str:
    """``final``, a saved ``step_<n>`` name, or ``selected`` (the one rl.select_grasp_checkpoint chose)."""
    if checkpoint == "selected":
        path = experiment_dir / "model" / SELECTED_CHECKPOINT
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: run python -m rl.select_grasp_checkpoint first")
        checkpoint = json.loads(path.read_text(encoding="utf-8"))["checkpoint"]
    return checkpoint


def load_trained(experiment_dir: Path, environment, checkpoint: str = "final") -> tuple[SAC, VecNormalize]:
    """A saved model and the observation normalisation saved with it, for evaluation."""
    checkpoint = resolve_checkpoint(experiment_dir, checkpoint)
    normalizer = VecNormalize.load(
        str(experiment_dir / "normalization" / f"vecnormalize_{checkpoint}.pkl"), DummyVecEnv([lambda: environment])
    )
    normalizer.training = False
    normalizer.norm_reward = False
    # Only the policy is used: a 1-transition replay buffer, not the 300k one (about 0.5 GB per process).
    model = SAC.load(str(experiment_dir / "model" / f"sac_{checkpoint}.zip"), device="cpu", buffer_size=1)
    return model, normalizer


if __name__ == "__main__":
    raise SystemExit(main())
