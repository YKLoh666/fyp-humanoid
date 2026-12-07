"""The whole ARCTIC sequence as a chain of short skills (``configs/arctic_chain_sac.yaml``).

Each skill is an ``ArcticSequenceEnv`` over one window of recorded frames with
its own residual SAC policy. A chain episode runs the skills in order: the
first starts at the recorded start (episode seed = mass, friction, start
error), each later one exactly where the previous one ended
(``get_state`` / ``reset(options={"state": ...})``), and it stops at the first
skill that fails. The environments of one chain share one scene.

A skill trains from a *state bank*: the end states of chain episodes through
the skills before it (``build_bank``), a pickle of
``{"train": [states], "by_seed": {seed: state}, "info": {...}}``. Training
episodes start from a random training state, validation and test episodes from
their seed's state (``ArcticSequenceEnv.reset``).

Used by ``rl/train_chain.py`` (training driver) and ``rl/evaluate_chain.py``.
"""

from __future__ import annotations

import multiprocessing
import os
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from environment.arctic_sequence_env import SIDES, ArcticSequenceConfig, ArcticSequenceEnv
from rl.residual_rl_utils import PROJECT_ROOT, load_yaml_config
from rl.train_grasp import config_from_mapping, load_experiment

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "arctic_chain_sac.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "chain"
# Settings that may differ between a skill's trained run and the chain that replays it (which
# bottle an episode uses does not change what its policy sees; observe_shape does).
EPISODE_KEYS = (
    "start_states", "horizon_frame", "random_start_probability", "ghost",
    "bottles", "bottle_split", "bottle_split_seeds", "bottle_id",
    # A demo set (simulation/demos.py): which recording and segment an episode plays.
    "start_frame", "end_frame", "position_noise", "yaw_noise_deg",
    "demos", "demo_split", "demo_split_seeds", "demo_id", "segment", "segment_kinds", "hand_sources", "hand_source",
    # When the policy's actions start to count (the approach before is replayed): a v2 skill is compared
    # zero-shot under the same rule as its fine-tune (rl/finetune_demo.py --act-from-grasp).
    "act_from_grasp",
)


@dataclass(frozen=True)
class Skill:
    index: int  # 0-based position in the chain
    name: str
    start: int
    end: int
    sides: tuple[str, ...]
    # Warm start: the training runs begin from this run's chosen policy (sac.init_from).
    init_from: str | None = None
    # A clip's chain (simulation.demos chain_windows): the window is this segment of the demo set's
    # recording (environment demos / demo_id); start and end are its frames.
    segment: int | None = None

    @property
    def label(self) -> str:
        return f"skill_{self.index + 1}_{self.name}"


def parse_skills(payload: Mapping[str, Any]) -> list[Skill]:
    """The chain's skills; each starts where the previous one ends."""
    skills = []
    for index, entry in enumerate(payload.get("skills") or []):
        sides = tuple(entry.get("sides", SIDES))
        if not sides or any(side not in SIDES for side in sides):
            raise ValueError(f"skill {index + 1}: sides must be a non-empty subset of {SIDES}")
        init_from, segment = entry.get("init_from"), entry.get("segment")
        skill = Skill(index, str(entry["name"]), int(entry["start"]), int(entry["end"]), sides,
                      str(init_from) if init_from else None, None if segment is None else int(segment))
        if skill.end <= skill.start:
            raise ValueError(f"skill {skill.label}: end must be after start")
        if skills and skills[-1].end != skill.start:
            raise ValueError(f"skill {skill.label} starts at {skill.start}, not where {skills[-1].label} ends")
        skills.append(skill)
    if not skills:
        raise ValueError("the chain config has no skills")
    return skills


def load_chain(path: str | Path = DEFAULT_CONFIG) -> tuple[dict[str, Any], list[Skill]]:
    payload = load_yaml_config(path)
    return payload, parse_skills(payload)


def skill_mapping(payload: Mapping[str, Any], skill: Skill, start_states: str | None = None) -> dict[str, Any]:
    """The environment mapping (YAML form) of one skill."""
    mapping = dict(payload.get("environment") or {})
    mapping.update(
        start_frame=skill.start, end_frame=skill.end, active_sides=list(skill.sides), start_states=start_states
    )
    if skill.segment is not None:
        mapping["segment"] = skill.segment
    return mapping


def skill_config(payload: Mapping[str, Any], skill: Skill, start_states: str | None = None, **overrides) -> ArcticSequenceConfig:
    return config_from_mapping("sequence", {**skill_mapping(payload, skill, start_states), **overrides})


def skill_training_payload(payload: Mapping[str, Any], skill: Skill, bank: str | None) -> dict[str, Any]:
    """The ``rl.train_grasp`` config of one skill (no curriculum: the window is the episode)."""
    return {
        "task": "sequence",
        "experiment": f"{payload.get('experiment', 'chain')}_{skill.label}",
        "environment": skill_mapping(payload, skill, bank),
        "curriculum": {"enabled": False},
        "seeds": dict(payload.get("seeds") or {}),
        "sac": {**dict(payload.get("sac") or {}), **({"init_from": skill.init_from} if skill.init_from else {})},
    }


def relative_path(path: Path) -> str:
    """``path`` relative to the project root if inside it (runs are started from there), else absolute."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def build_envs(payload: Mapping[str, Any], skills: Sequence[Skill], **overrides) -> list[ArcticSequenceEnv]:
    """One environment per skill (no state bank), all sharing the first one's scene."""
    envs: list[ArcticSequenceEnv] = []
    for skill in skills:
        config = skill_config(payload, skill, None, **overrides)
        envs.append(ArcticSequenceEnv(config, scene=envs[0].scene if envs else None))
    return envs


def close_envs(envs: Sequence[ArcticSequenceEnv]) -> None:
    for env in reversed(envs):  # the first owns the scene
        env.close()


def check_run_matches(run_dir: Path, env: ArcticSequenceEnv) -> None:
    """A trained skill must be replayed in the environment it was trained in."""
    _, trained = load_experiment(Path(run_dir), for_evaluation=False)
    expected = {key: value for key, value in asdict(env.config).items() if key not in EPISODE_KEYS}
    actual = {key: value for key, value in asdict(trained).items() if key not in EPISODE_KEYS}
    differences = sorted(key for key in expected if expected[key] != actual.get(key))
    if differences:
        raise ValueError(f"{run_dir} was trained with other settings than the chain config: {differences}")


def load_policy(run_dir: Path, env: ArcticSequenceEnv, checkpoint: str = "selected") -> Callable[[np.ndarray], np.ndarray]:
    from rl.evaluate_grasp import policy_function
    from rl.train_grasp import load_trained

    check_run_matches(run_dir, env)
    model, normalizer = load_trained(Path(run_dir), env, checkpoint)
    if model.action_space.shape[0] != env.action_size:
        raise ValueError(f"{run_dir}: {model.action_space.shape[0]} actions, the skill has {env.action_size}")
    return policy_function(model, normalizer)


@dataclass
class ChainResult:
    seed: int
    skills: list[dict[str, Any]] = field(default_factory=list)  # each skill's episode metrics, in order
    state: dict[str, Any] | None = None  # at the end of the last skill, if every skill run succeeded

    @property
    def success(self) -> bool:
        return self.state is not None

    @property
    def failed_skill(self) -> int | None:
        """Index of the skill the chain failed in (None if it succeeded)."""
        return None if self.success else len(self.skills) - 1


def run_chain(
    envs: Sequence[ArcticSequenceEnv],
    policies: Sequence[Callable | None],
    seed: int,
    *,
    options: Mapping[str, Any] | None = None,
    on_frame: Callable[[int, ArcticSequenceEnv, dict | None], None] | None = None,
) -> ChainResult:
    """One chain episode over ``envs`` (policy None = zero action, the replay). ``options``: the first
    skill's reset options, e.g. ``{"bottle": id}``; later skills continue from its state (and bottle).

    ``on_frame(skill index, env, info)`` after each reset (info None) and step."""
    result = ChainResult(seed)
    state = None
    for index, (env, policy) in enumerate(zip(envs, policies)):
        if index == 0:
            observation, _ = env.reset(seed=seed, options=dict(options) if options else None)
        else:
            observation, _ = env.reset(options={"state": state})
        if on_frame is not None:
            on_frame(index, env, None)
        total = 0.0
        while True:
            action = np.zeros(env.action_size) if policy is None else policy(observation)
            observation, reward, terminated, truncated, info = env.step(action)
            total += reward
            if on_frame is not None:
                on_frame(index, env, info)
            if terminated or truncated:
                break
        result.skills.append({**info["episode_metrics"], "return": total, "skill": index})
        if not info["episode_metrics"]["success"]:
            return result
        state = env.get_state()
    result.state = state
    return result


# --- many chain episodes, in parallel processes -------------------------------------------
_WORKER: dict[str, Any] = {}


def _init_worker(payload: Mapping[str, Any], skills: Sequence[Skill], runs: Sequence[str | None], overrides: Mapping[str, Any]) -> None:
    import torch

    torch.set_num_threads(1)
    envs = build_envs(payload, skills, **overrides)
    _WORKER["envs"] = envs
    _WORKER["policies"] = [None if run is None else load_policy(Path(run), env) for run, env in zip(runs, envs)]


def _run_seed(arguments: tuple[int, bool, str | None]) -> tuple[Any, ChainResult]:
    seed, keep_state, bottle = arguments
    result = run_chain(_WORKER["envs"], _WORKER["policies"], seed, options={"bottle": bottle} if bottle else None)
    if not keep_state:
        result.state = {} if result.success else None  # success without the (large) state
    return (seed if bottle is None else (bottle, seed)), result


def default_workers() -> int:
    return max(1, min((os.cpu_count() or 2) - 1, 16))


def run_chains(
    payload: Mapping[str, Any],
    skills: Sequence[Skill],
    runs: Sequence[str | Path | None],
    seeds: Sequence[int],
    *,
    workers: int = 1,
    overrides: Mapping[str, Any] | None = None,
    keep_states: bool = True,
    progress: Callable[[int, int], None] | None = None,
    bottles: Sequence[str] | None = None,
) -> dict[Any, ChainResult]:
    """Chain episodes through ``skills`` with the trained runs ``runs`` (selected checkpoints; None =
    zero action), one per seed, keyed by seed. Each worker process builds its own environments and
    policies. With ``bottles`` (a bottle set in the environment config): one per bottle and seed,
    keyed by (bottle, seed)."""
    runs = [None if run is None else str(run) for run in runs]
    overrides = dict(overrides or {})
    results: dict[Any, ChainResult] = {}
    jobs = [(int(seed), keep_states, bottle) for bottle in (bottles or [None]) for seed in seeds]
    if workers <= 1 or len(jobs) <= 1:
        _init_worker(payload, skills, runs, overrides)
        try:
            for job in jobs:
                key, result = _run_seed(job)
                results[key] = result
                if progress:
                    progress(len(results), len(jobs))
        finally:
            close_envs(_WORKER.pop("envs"))
            _WORKER.clear()
        return results
    context = multiprocessing.get_context("spawn")
    with context.Pool(min(workers, len(jobs)), initializer=_init_worker, initargs=(dict(payload), list(skills), runs, overrides)) as pool:
        for key, result in pool.imap_unordered(_run_seed, jobs, chunksize=1):
            results[key] = result
            if progress:
                progress(len(results), len(jobs))
    return results


# --- state banks -----------------------------------------------------------------------
def save_bank(path: Path, train: list[dict], by_seed: Mapping[int, dict], info: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        pickle.dump({"train": list(train), "by_seed": {int(k): v for k, v in by_seed.items()}, "info": dict(info)}, handle)
    temporary.replace(path)


def load_bank(path: Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def build_bank(
    payload: Mapping[str, Any],
    skills: Sequence[Skill],
    runs: Sequence[str | Path],
    path: Path,
    *,
    train_seeds: Sequence[int],
    by_seeds: Sequence[int],
    workers: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """The start states of the skill after ``skills`` (run with ``runs``): end states of the
    successful chain episodes on ``train_seeds`` (training) and on ``by_seeds`` (by seed)."""
    seeds = list(train_seeds) + [seed for seed in by_seeds if seed not in set(train_seeds)]
    results = run_chains(payload, skills, runs, seeds, workers=workers, progress=progress)
    train = [results[seed].state for seed in train_seeds if results[seed].success]
    by_seed = {seed: results[seed].state for seed in by_seeds if results[seed].success}
    failed_in = [results[seed].failed_skill for seed in train_seeds if not results[seed].success]
    info = {
        "skills": [skill.label for skill in skills],
        "runs": [str(run) for run in runs],
        "train_seeds": [int(train_seeds[0]), int(train_seeds[-1])] if len(train_seeds) else [],
        "train_states": len(train),
        "train_success_rate": len(train) / max(len(train_seeds), 1),
        "by_seed": sorted(by_seed),
        "failed_in": {skills[index].label: failed_in.count(index) for index in sorted(set(failed_in))},
    }
    save_bank(path, train, by_seed, info)
    return info
