"""Choose a trained grasp policy's checkpoint on validation seeds, never on the test seeds.

    python -m rl.select_grasp_checkpoint --experiment-dir output/rl/ketchup_grasp_held_seed_0
    python -m rl.evaluate_grasp --experiment-dir output/rl/ketchup_grasp_held_seed_0 --checkpoint selected

Why: the deterministic SAC policy (the mean action) changes a lot between
checkpoints, even while the training episodes (stochastic actions) improve
steadily. On ketchup_grab_01, one run's deterministic policy succeeded on 100%
of the test seeds with the bottle held firmly 97% of the carry at 100k steps,
and on 65% with 41% at 200k. So the last checkpoint is not reliably the best.

Every saved ``sac_step_<n>.zip`` of the run is evaluated (deterministic) on the
validation episode seeds, by default ``seeds.validation`` of the run's config
(60-79: inside the training range, disjoint from the test seeds 80-99). The
score is success rate + mean held fraction (both 0-1), and for a whole
sequence also + the mean fraction of it survived (success is rare early on);
ties go to the later checkpoint. Writes ``model/checkpoint_selection.csv`` and
``model/selected_checkpoint.json``, which ``--checkpoint selected`` reads.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rl.evaluate_grasp import parse_seeds, policy_function, run_episode, summarize
from rl.residual_rl_utils import expand_seed_range
from rl.train_grasp import SELECTED_CHECKPOINT, load_experiment, load_trained, make_environment


def checkpoint_names(experiment_dir: Path) -> list[str]:
    """The run's step checkpoints that have their normalisation saved, in training order."""
    names = []
    for path in sorted((experiment_dir / "model").glob("sac_step_*.zip")):
        name = path.stem.removeprefix("sac_")
        if (experiment_dir / "normalization" / f"vecnormalize_{name}.pkl").is_file():
            names.append(name)
    return names


def score(summary: dict[str, object]) -> float:
    value = float(summary["success_rate"]) + float(summary["mean_held_fraction"])
    if "mean_survived_fraction" in summary:
        value += float(summary["mean_survived_fraction"])
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Choose a grasp policy checkpoint on validation seeds.")
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--seeds", default=None, help="Validation episode seeds (default: the config's seeds.validation).")
    args = parser.parse_args()
    payload = json.loads((args.experiment_dir / "config.json").read_text(encoding="utf-8"))
    if args.seeds is not None:
        seeds = parse_seeds(args.seeds)
    else:
        seeds = sorted(expand_seed_range(payload, "validation"))
        if not seeds:
            parser.error("the run's config has no seeds.validation; pass --seeds")
    test = expand_seed_range(payload, "test")
    if test and not test.isdisjoint(seeds):
        parser.error("validation seeds overlap the test seeds")
    names = checkpoint_names(args.experiment_dir)
    if not names:
        parser.error(f"no step checkpoints in {args.experiment_dir / 'model'}")

    task, config = load_experiment(args.experiment_dir)
    environment = make_environment(task, config)
    rows = []
    try:
        for name in names:
            policy = policy_function(*load_trained(args.experiment_dir, environment, name))
            summary = summarize([run_episode(environment, seed, policy) for seed in seeds], task)
            row = {
                "checkpoint": name,
                "score": score(summary),
                "success_rate": summary["success_rate"],
                "held_fraction": summary["mean_held_fraction"],
                "survived_fraction": summary.get("mean_survived_fraction"),
            }
            rows.append(row)
            survived = "" if row["survived_fraction"] is None else f"  survived {row['survived_fraction']:.2f}"
            print(
                f"{name}: score {row['score']:.2f}  success {row['success_rate']:.0%}  "
                f"held {row['held_fraction']:.2f}{survived}",
                flush=True,
            )
    finally:
        environment.close()

    best = max(reversed(rows), key=lambda row: row["score"])  # ties: the later checkpoint
    with (args.experiment_dir / "model" / "checkpoint_selection.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.experiment_dir / "model" / SELECTED_CHECKPOINT).write_text(
        json.dumps({"checkpoint": best["checkpoint"], "validation_seeds": seeds, **best}, indent=2), encoding="utf-8"
    )
    print(f"selected {best['checkpoint']} (score {best['score']:.2f} on seeds {seeds[0]}-{seeds[-1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
