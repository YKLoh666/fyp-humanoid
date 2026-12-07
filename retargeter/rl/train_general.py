"""Train the general one-hand carry policies of ``configs/general_carry_sac.yaml``; safe to stop and rerun.

    python -m rl.train_general --output-dir output/general            # right and left, 3 seeds each
    python -m rl.train_general --sides right --steps 3000 --seeds-per-side 1 --n-envs 1 \\
        --checkpoint-frequency 1000 --validation-seeds 60-61 --output-dir output/general_smoke
                                                                    # a quick plumbing check

One policy per hand (``policies`` in the config). Each episode plays one segment of one recording of
the demo set (``environment.demos``, built by ``python -m simulation.demos build``): the seed draws the
recording, the segment of the policy's hand, the hand source (exact or estimated) and the bottle.
For each side:

1. training: ``general.seeds_per_side`` SAC runs (``python -m rl.train_grasp`` on a generated
   ``<output>/<side>/train.yaml``), warm-started from ``init_from`` (a v2 skill's chosen run); all
   sides' runs train in parallel processes;
2. choice: ``rl.select_grasp_checkpoint`` on each run's validation seeds (they draw the validation
   people's recordings), then the best run (``<output>/<side>/done.json``).

A rerun skips finished sides and steps and resumes stopped runs from their newest checkpoint.
Logs: ``<output>/<side>/seed_<n>/train.log``; ``<output>/progress.json`` says where it is.
Then ``python -m rl.evaluate_general`` on the test people.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from environment.arctic_sequence_env import SIDES
from rl.chain import relative_path
from rl.evaluate_grasp import parse_seeds
from rl.residual_rl_utils import PROJECT_ROOT, expand_seed_range, load_yaml_config
from rl.train_chain import log, select, train_runs, write_progress
from simulation.demos import load_demo_set, resolve

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "general_carry_sac.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "general"


def chosen_run(path: str | Path) -> Path:
    """A run folder: ``path`` itself, or the run a chain skill's / a side's ``done.json`` chose."""
    folder = resolve(path)
    done = folder / "done.json"
    if done.is_file():
        return resolve(json.loads(done.read_text(encoding="utf-8"))["run"])
    if not (folder / "config.json").is_file():
        raise FileNotFoundError(f"{folder} is neither a training run (config.json) nor a chosen one (done.json)")
    return folder


def side_payload(payload: dict[str, Any], side: str, sac_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The ``rl.train_grasp`` config of one side's policy."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}")
    policy = dict((payload.get("policies") or {}).get(side) or {})
    sac = {**dict(payload.get("sac") or {}), **(sac_overrides or {})}
    if policy.get("init_from"):
        sac["init_from"] = relative_path(chosen_run(policy["init_from"]))
    return {
        "task": "sequence",
        "experiment": f"{payload.get('experiment', 'general')}_{side}",
        "environment": {**dict(payload.get("environment") or {}), "active_sides": [side]},
        "curriculum": {"enabled": False},
        "seeds": dict(payload.get("seeds") or {}),
        "sac": sac,
    }


def segment_counts(payload: dict[str, Any], side: str) -> dict[str, int]:
    """The side's segments in each split of the demo set (any usable source)."""
    environment = payload.get("environment") or {}
    demos = load_demo_set(environment["demos"])
    kinds = tuple(environment.get("segment_kinds") or ("carry", "pickup"))
    counts: dict[str, int] = {}
    for demo in demos.values():
        counts[demo.split] = counts.get(demo.split, 0) + len(demo.side_segments(side, kinds))
    return counts


def choose(side_dir: Path, run_dirs: list[Path], validation: list[int], side: str) -> Path:
    log(f"{side}: choosing checkpoints on validation seeds {validation[0]}-{validation[-1]}")
    selections = select(run_dirs, validation)
    for run_dir, selection in selections.items():
        log(f"  {run_dir.name}: {selection['checkpoint']}  score {selection['score']:.2f}  "
            f"success {selection['success_rate']:.0%}  held {selection['held_fraction']:.2f}")
    best_dir, best = max(selections.items(), key=lambda item: (item[1]["score"], -run_dirs.index(item[0])))
    (side_dir / "done.json").write_text(
        json.dumps(
            {
                "side": side,
                "run": relative_path(best_dir),
                "checkpoint": best["checkpoint"],
                "score": best["score"],
                "success_rate": best["success_rate"],
                "validation_seeds": validation,
                "runs": {relative_path(path): selection for path, selection in selections.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    log(f"{side}: chose {relative_path(best_dir)} ({best['checkpoint']}, validation success {best['success_rate']:.0%})")
    return best_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the general one-hand carry policies on a demo set.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sides", default=",".join(SIDES), help="Comma-separated: right, left.")
    parser.add_argument("--seeds-per-side", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None, help="Steps per run (default: the config's).")
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--checkpoint-frequency", type=int, default=None)
    parser.add_argument("--validation-seeds", default=None, help="Default: the config's seeds.validation.")
    parser.add_argument("--device", default=None, help="The learner's device (cpu, cuda); default: the config's.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    payload = load_yaml_config(args.config)
    sides = [side.strip() for side in args.sides.split(",") if side.strip()]
    if not sides or any(side not in SIDES for side in sides):
        raise ValueError(f"--sides: a comma-separated subset of {SIDES}")
    overrides: dict[str, Any] = {}
    if args.steps is not None:
        overrides["total_timesteps"] = args.steps
    if args.n_envs is not None:
        overrides.update(n_envs=args.n_envs, gradient_steps=args.n_envs)
    if args.checkpoint_frequency is not None:
        overrides["checkpoint_frequency"] = args.checkpoint_frequency
    if args.device is not None:
        overrides["device"] = args.device
    sac = {**dict(payload.get("sac") or {}), **overrides}
    if int(sac["checkpoint_frequency"]) % int(sac["n_envs"]):
        raise ValueError("checkpoint_frequency must be a multiple of n_envs")
    validation = (
        parse_seeds(args.validation_seeds) if args.validation_seeds else sorted(expand_seed_range(payload, "validation"))
    )
    if not validation:
        raise ValueError("no validation seeds (seeds.validation or --validation-seeds)")
    seeds_per_side = args.seeds_per_side or int((payload.get("general") or {}).get("seeds_per_side", 3))
    output = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    pending: dict[str, list[Path]] = {}
    runs = []
    for side in sides:
        side_dir = output / side
        if (side_dir / "done.json").is_file():
            log(f"{side}: done ({relative_path(chosen_run(side_dir))})")
            continue
        counts = segment_counts(payload, side)
        log(f"{side}: segments by split {counts}")
        if not counts.get("train"):
            raise RuntimeError(f"{side}: the demo set has no training segment of this hand")
        side_dir.mkdir(parents=True, exist_ok=True)
        config_path = side_dir / "train.yaml"
        config_path.write_text(yaml.safe_dump(side_payload(payload, side, overrides), sort_keys=False), encoding="utf-8")
        run_dirs = [side_dir / f"seed_{seed}" for seed in range(seeds_per_side)]
        pending[side] = run_dirs
        runs += [(config_path, seed, run_dir) for seed, run_dir in enumerate(run_dirs)]
    if runs:
        write_progress(output, {"stage": "training", "sides": list(pending)})
        train_runs(runs)
    for side, run_dirs in pending.items():
        write_progress(output, {"stage": f"choosing a checkpoint ({side})"})
        choose(output / side, run_dirs, validation, side)
    write_progress(output, {"stage": "trained", "sides": sides})
    log(f"done; evaluate with: python -m rl.evaluate_general --output-dir {relative_path(output)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
