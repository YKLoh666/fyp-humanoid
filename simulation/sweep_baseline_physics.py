"""Baseline success of one reference grasp over friction and bottle mass.

Every episode goes through the same randomization path the RL environment uses
(the hand-to-bottle friction override and the bottle mass), with the ranges
pinned to one value, so the table shows exactly what randomized training and
evaluation will see.

Run from the repository root:

    python -m simulation.sweep_baseline_physics --q-ref-path output/grasp_search/best_01/q_ref_sequence.npy

Output: <output-dir>/baseline_sweep.csv plus a printed friction x mass table.
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CSV_COLUMNS = [
    "friction",
    "mass",
    "success",
    "failure_reason",
    "maximum_lift_height",
    "maximum_stable_hold_time",
    "mean_tracking_error",
    "mean_torque",
    "slip_rate",
    "total_reward",
]
_WORKER: dict[str, object] = {}


def _init_worker(config_path: str, q_ref_path: str) -> None:
    import torch

    from rl.residual_rl_utils import load_or_retarget_frames, load_yaml_config, residual_environment_config_from_mapping

    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    config = residual_environment_config_from_mapping(load_yaml_config(config_path).get("environment", {}))
    config = replace(config, record_episode_artifacts=False)
    frames, _, _ = load_or_retarget_frames(
        q_ref_path=q_ref_path, oakink_hand=None, mano_root=None, urdf_path=config.scene_config.urdf_path
    )
    _WORKER.update(config=config, frames=frames)


def _run(condition: tuple[float, float]) -> dict[str, object]:
    from rl.residual_rl_utils import build_residual_environment

    friction, mass = condition
    config = replace(
        _WORKER["config"],
        randomization=("friction", "mass"),
        friction_range=(friction, friction),
        mass_range=(mass, mass),
    )
    environment = build_residual_environment(_WORKER["frames"], environment_config=config)
    try:
        environment.reset(seed=0)
        action = np.zeros(environment.action_space.shape, dtype=np.float32)
        terminated = truncated = False
        info: dict[str, object] = {}
        while not terminated and not truncated:
            _, _, terminated, truncated, info = environment.step(action)
        metrics = info["episode_metrics"]
    finally:
        environment.close()
    row = {column: metrics.get(column, "") for column in CSV_COLUMNS}
    row.update(friction=friction, mass=mass, failure_reason="" if metrics["success"] else metrics["failure_reason"])
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description="Baseline success over friction and bottle mass.")
    parser.add_argument("--q-ref-path", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "residual_sac.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "baseline_sweep")
    parser.add_argument("--friction", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0])
    parser.add_argument("--mass", type=float, nargs="+", default=[0.03, 0.045, 0.06, 0.08, 0.10, 0.13, 0.16, 0.20])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    conditions = [(friction, mass) for friction in args.friction for mass in args.mass]
    print(f"{len(conditions)} episodes with {args.workers} workers")
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(str(args.config), str(args.q_ref_path))
    ) as pool:
        rows = list(pool.map(_run, conditions))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "baseline_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    outcome = {(row["friction"], row["mass"]): row for row in rows}
    print("baseline result per condition (OK = lift and 5 s hold; otherwise the failure, abbreviated)")
    print("friction \\ mass " + "".join(f"{mass * 1000:7.0f}g" for mass in args.mass))
    short = {
        "GRASP_NOT_ESTABLISHED": "noGrasp",
        "GRASP_LOST_DURING_LIFT": "lost",
        "LIFT_THRESHOLD_NOT_REACHED": "noLift",
        "FIVE_SECOND_HOLD_NOT_ACHIEVED": "noHold",
        "BOTTLE_ESCAPED_HAND": "escaped",
        "EXCESSIVE_CONTACT_PENETRATION": "penetr",
        "BOTTLE_TOUCHED_FLOOR": "floor",
        "TIME_LIMIT": "time",
    }
    for friction in args.friction:
        cells = []
        for mass in args.mass:
            row = outcome[(friction, mass)]
            cells.append("OK" if row["success"] else short.get(str(row["failure_reason"]), str(row["failure_reason"])[:7]))
        print(f"{friction:15.2f} " + "".join(f"{cell:>8s}" for cell in cells))
    successes = sum(bool(row["success"]) for row in rows)
    print(f"success in {successes}/{len(rows)} conditions; table saved to {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
