"""Search the OakInk bottle grasps for ones that hold the bottle in the fixed scene.

For every ``hand_param.pkl`` under the given folders this script

1. retargets the grasp with ``Dex5Retargeter`` (palm alignment),
2. skips it if the retargeting itself is poor (wrong hand side, palm fit or
   fingertip error above the limits),
3. otherwise runs one fixed-physics baseline episode (zero residual action)
   through ``build_residual_environment``, which uses the unchanged
   ``IncrementalGraspEvaluator`` success protocol and the hand/bottle placement
   from the config file,
4. appends one row to a CSV.

The CSV is written row by row and the script skips grasps that are already in
it, so a run can be stopped and started again.

Run from the repository root:

    python -m simulation.search_oakink_bottle_grasps --mano-root D:/MANO --limit 200 --workers 6

Print the ranking of an existing CSV without simulating anything:

    python -m simulation.search_oakink_bottle_grasps --mano-root D:/MANO --report-only

Re-test every successful grasp over a grid of friction and bottle mass, to find
the ones that hold with margin (written to grasp_robustness.csv):

    python -m simulation.search_oakink_bottle_grasps --mano-root D:/MANO --robustness --workers 6

Save the q_ref of the best grasps for the evaluator:

    python -m simulation.search_oakink_bottle_grasps --mano-root D:/MANO --report-only --export-best 3
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
Q_REF_COLUMNS = [f"q_ref_{index:02d}" for index in range(16)]
CSV_COLUMNS = [
    "path",
    "status",
    "side",
    "palm_fit_mm",
    "worst_tip_mm",
    "scale",
    "retarget_loss",
    "success",
    "failure_reason",
    "phase_reached",
    "finger_contact_count",
    "thumb_contact_duration",
    "contact_duration",
    "mean_tracking_error",
    "maximum_tracking_error",
    "mean_torque",
    "maximum_torque",
    "torque_saturation",
    "mean_normal_force",
    "maximum_normal_force",
    "maximum_penetration",
    "maximum_lift_height",
    "maximum_stable_hold_time",
    "object_displacement",
    "simulation_time",
    *Q_REF_COLUMNS,
]
DEFAULT_OAKINK_DIRS = (
    Path("D:/OakInk/oakink_shape_v2/bottle"),
    Path("D:/OakInk/oakink_shape_v2/cylinder_bottle"),
)

# Per-process state, created once in every worker.
_WORKER: dict[str, object] = {}


def _init_worker(mano_root: str, config_path: str, steps: int, limits: dict[str, float]) -> None:
    import torch

    from retargeter.dex5_retargeting import Dex5Retargeter
    from retargeter.oakink_to_dex5 import load_mano_model
    from rl.residual_rl_utils import load_yaml_config, residual_environment_config_from_mapping

    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    payload = load_yaml_config(config_path)
    environment_config = residual_environment_config_from_mapping(payload.get("environment", {}))
    # Fixed physics, no artefacts: only the grasp changes between episodes.
    environment_config = replace(environment_config, randomization=(), record_episode_artifacts=False)
    urdf_path = Path(environment_config.scene_config.urdf_path)
    retargeter = Dex5Retargeter(urdf_path)
    mano, backend = load_mano_model(mano_root, side=retargeter.kinematics.side)
    _WORKER.update(
        environment_config=environment_config,
        retargeter=retargeter,
        mano=mano,
        backend=backend,
        steps=steps,
        limits=limits,
    )


def _evaluate_grasp(path: str) -> dict[str, object]:
    from retargeter.dex5_retargeting import extract_human_hand_state_from_mano_vertices
    from retargeter.oakink_to_dex5 import extract_oakink_mano_frames, generate_mano_vertices, load_oakink_hand_param
    from rl.residual_rl_utils import build_residual_environment
    from simulation.oakink_dex5_grasp_eval import RetargetedFrame

    row: dict[str, object] = {column: "" for column in CSV_COLUMNS}
    row["path"] = path
    try:
        retargeter = _WORKER["retargeter"]
        limits = _WORKER["limits"]
        frame = extract_oakink_mano_frames(load_oakink_hand_param(path))[0]
        vertices = generate_mano_vertices(
            _WORKER["mano"], _WORKER["backend"], frame.pose_axis_angle, frame.shape, frame.translation
        )
        state = extract_human_hand_state_from_mano_vertices(vertices)
        result = retargeter.retarget(state, steps=_WORKER["steps"])
        worst_tip_mm = max(result.tip_errors.values()) * 1000.0
        palm_fit_mm = result.alignment_rmse * 1000.0
        row.update(
            side=state.side,
            palm_fit_mm=palm_fit_mm,
            worst_tip_mm=worst_tip_mm,
            scale=result.scale,
            retarget_loss=result.loss,
            **{column: float(value) for column, value in zip(Q_REF_COLUMNS, result.q_ref)},
        )
        if state.side != retargeter.kinematics.side:
            row["status"] = "skipped_wrong_side"
            return row
        if palm_fit_mm > limits["palm_fit_mm"]:
            row["status"] = "skipped_palm_fit"
            return row
        if worst_tip_mm > limits["worst_tip_mm"]:
            row["status"] = "skipped_tip_error"
            return row

        environment_config = _WORKER["environment_config"]
        frames = [
            RetargetedFrame(
                source_index=0,
                q_ref=result.q_ref,
                loss=result.loss,
                target_fingertips=result.target_fingertips,
                robot_fingertips=result.robot_fingertips,
            )
        ]
        environment = build_residual_environment(frames, environment_config=environment_config)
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
        torque_limit = max(float(environment_config.scene_config.torque_limit), 1e-9)
        row.update(
            status="simulated",
            success=bool(metrics["success"]),
            failure_reason="" if metrics["success"] else metrics["failure_reason"],
            phase_reached=metrics["phase_reached"],
            finger_contact_count=metrics["finger_contact_count"],
            thumb_contact_duration=metrics["thumb_contact_duration"],
            contact_duration=metrics["contact_duration"],
            mean_tracking_error=metrics["mean_tracking_error"],
            maximum_tracking_error=metrics["maximum_tracking_error"],
            mean_torque=metrics["mean_torque"],
            maximum_torque=metrics["maximum_torque"],
            # 1.0 means the joint motors were at their torque limit on average.
            torque_saturation=float(metrics["mean_torque"]) / torque_limit,
            mean_normal_force=metrics["mean_normal_force"],
            maximum_normal_force=metrics["maximum_normal_force"],
            maximum_penetration=metrics["maximum_penetration"],
            maximum_lift_height=metrics["maximum_lift_height"],
            maximum_stable_hold_time=metrics["maximum_stable_hold_time"],
            object_displacement=metrics["object_displacement"],
            simulation_time=metrics["simulation_time"],
        )
    except Exception as error:  # Keep the search running; the row records what went wrong.
        row["status"] = f"error: {type(error).__name__}: {error}"[:200]
    return row


def _evaluate_robustness(task: tuple[str, list[float], float, float, float]) -> dict[str, object]:
    """One episode of a known q_ref with a different friction and bottle mass.

    Friction is changed on every geom (the same contact model as the fixed
    scene), not through the per-pair override used by episode randomization.
    """
    from rl.residual_rl_utils import build_residual_environment
    from simulation.oakink_dex5_grasp_eval import RetargetedFrame

    path, q_ref, loss, friction, mass = task
    row: dict[str, object] = {"path": path, "friction": friction, "mass": mass, "success": False, "failure_reason": ""}
    try:
        base_config = _WORKER["environment_config"]
        scene = base_config.scene_config
        environment_config = replace(
            base_config,
            scene_config=replace(scene, friction=(friction, scene.friction[1], scene.friction[2]), bottle_mass=mass),
        )
        frame = RetargetedFrame(
            source_index=0,
            q_ref=np.asarray(q_ref, dtype=np.float32),
            loss=loss,
            target_fingertips={name: np.zeros(3, dtype=np.float32) for name in FINGER_NAMES},
            robot_fingertips={},
        )
        environment = build_residual_environment([frame], environment_config=environment_config)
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
        row["success"] = bool(metrics["success"])
        row["failure_reason"] = "" if metrics["success"] else metrics["failure_reason"]
    except Exception as error:
        row["failure_reason"] = f"error: {type(error).__name__}: {error}"[:200]
    return row


ROBUSTNESS_COLUMNS = ["path", "friction", "mass", "success", "failure_reason"]


def robustness_scores(robustness_rows: list[dict[str, str]]) -> dict[str, tuple[int, int]]:
    """Per grasp: (conditions passed, conditions tested)."""
    scores: dict[str, tuple[int, int]] = {}
    for row in robustness_rows:
        passed, tested = scores.get(row["path"], (0, 0))
        scores[row["path"]] = (passed + (row["success"] == "True"), tested + 1)
    return scores


def find_grasps(directories: list[Path], limit: int | None, seed: int) -> list[str]:
    paths: list[str] = []
    for directory in directories:
        if not directory.is_dir():
            print(f"warning: {directory} does not exist, skipped")
            continue
        paths.extend(str(path) for path in sorted(directory.rglob("hand_param.pkl")))
    # A fixed shuffle makes any prefix of the list a fair sample of all objects,
    # and keeps the order identical between runs so resuming works.
    order = np.random.default_rng(seed).permutation(len(paths))
    paths = [paths[index] for index in order]
    return paths if limit is None else paths[:limit]


def read_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        return []
    with csv_path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def _number(row: dict[str, str], column: str, default: float = float("nan")) -> float:
    try:
        return float(row[column])
    except (KeyError, ValueError):
        return default


def rank_successes(
    rows: list[dict[str, str]],
    scores: dict[str, tuple[int, int]] | None = None,
) -> list[dict[str, str]]:
    """Successful grasps, best margin first.

    When robustness scores are given, grasps that pass more friction/mass
    conditions rank first. Ties (and the ranking without scores) prefer a grasp
    that holds the bottle without motors pushed to their limit against an
    unreachable pose: low torque saturation and low tracking error.
    """
    scores = scores or {}
    successes = [row for row in rows if row.get("success") == "True"]
    return sorted(
        successes,
        key=lambda row: (
            -scores.get(row["path"], (0, 0))[0],
            _number(row, "torque_saturation", 9.0) + _number(row, "mean_tracking_error", 9.0),
        ),
    )


def print_report(rows: list[dict[str, str]], top: int, scores: dict[str, tuple[int, int]] | None = None) -> None:
    if not rows:
        print("No rows yet.")
        return
    counts: dict[str, int] = {}
    for row in rows:
        if row["status"] == "simulated":
            key = "success" if row["success"] == "True" else f"failed: {row['failure_reason']}"
        else:
            key = row["status"].split(":")[0]
        counts[key] = counts.get(key, 0) + 1
    simulated = sum(row["status"] == "simulated" for row in rows)
    print(f"grasps processed: {len(rows)}   simulated: {simulated}")
    for key, count in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"  {count:6d}  {key}")
    scores = scores or {}
    ranked = rank_successes(rows, scores)
    if not ranked:
        print("No successful grasp yet.")
        closest = sorted(
            (row for row in rows if row["status"] == "simulated"),
            key=lambda row: (-_number(row, "maximum_stable_hold_time", 0.0), -_number(row, "maximum_lift_height", 0.0)),
        )[:top]
        if closest:
            print("closest failures (longest hold, then highest lift):")
            for row in closest:
                print(
                    f"  {row['failure_reason']:32s} lift {_number(row, 'maximum_lift_height') * 100:5.1f} cm  "
                    f"hold {_number(row, 'maximum_stable_hold_time'):4.1f} s  "
                    f"thumb {_number(row, 'thumb_contact_duration'):5.2f} s  {row['path']}"
                )
        return
    order = "robustness, then torque saturation + tracking error" if scores else "torque saturation + tracking error"
    print(f"successful grasps: {len(ranked)}; best {min(top, len(ranked))} by {order}:")
    print("   rank  robust  torque_sat  track_err  fingers  tip_err_mm  path")
    for index, row in enumerate(ranked[:top], start=1):
        passed, tested = scores.get(row["path"], (0, 0))
        robust = f"{passed}/{tested}" if tested else "-"
        print(
            f"   {index:4d}  {robust:>6s}  {_number(row, 'torque_saturation'):10.2f}  "
            f"{_number(row, 'mean_tracking_error'):9.3f}  {row['finger_contact_count']:>7s}  "
            f"{_number(row, 'worst_tip_mm'):10.1f}  {row['path']}"
        )


def export_best(
    rows: list[dict[str, str]],
    count: int,
    output_dir: Path,
    scores: dict[str, tuple[int, int]] | None = None,
) -> None:
    ranked = rank_successes(rows, scores)[:count]
    if not ranked:
        print("Nothing to export: no successful grasp.")
        return
    for index, row in enumerate(ranked, start=1):
        grasp_dir = output_dir / f"best_{index:02d}"
        grasp_dir.mkdir(parents=True, exist_ok=True)
        q_ref = np.asarray([[float(row[column]) for column in Q_REF_COLUMNS]], dtype=np.float32)
        np.save(grasp_dir / "q_ref_sequence.npy", q_ref)
        np.save(grasp_dir / "retarget_losses.npy", np.asarray([_number(row, "retarget_loss", 0.0)]))
        (grasp_dir / "source.txt").write_text(row["path"] + "\n", encoding="utf-8")
        print(f"exported rank {index}: {grasp_dir / 'q_ref_sequence.npy'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Search OakInk bottle grasps that pass the fixed grasp protocol.")
    parser.add_argument("--oakink-dir", type=Path, nargs="+", default=list(DEFAULT_OAKINK_DIRS))
    parser.add_argument("--mano-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "residual_sac.yaml")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "grasp_search")
    parser.add_argument("--limit", type=int, default=None, help="Process at most this many grasps in total.")
    parser.add_argument("--shuffle-seed", type=int, default=0, help="Fixed order of the grasps; keep it to resume.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retarget-steps", type=int, default=250)
    parser.add_argument("--max-palm-fit-mm", type=float, default=10.0)
    parser.add_argument("--max-tip-error-mm", type=float, default=15.0)
    parser.add_argument("--top", type=int, default=10, help="Rows shown in the ranking.")
    parser.add_argument("--report-only", action="store_true", help="Only summarise the existing CSV.")
    parser.add_argument(
        "--robustness",
        action="store_true",
        help="Re-test the successful grasps over --robust-friction x --robust-mass instead of searching.",
    )
    parser.add_argument("--robust-friction", type=float, nargs="+", default=[0.6, 0.9, 1.2])
    parser.add_argument("--robust-mass", type=float, nargs="+", default=[0.05, 0.075, 0.10])
    parser.add_argument("--export-best", type=int, default=0, help="Save q_ref of the N best successful grasps.")
    args = parser.parse_args()
    if args.workers <= 0 or args.retarget_steps <= 0:
        parser.error("--workers and --retarget-steps must be positive")

    csv_path = args.output_dir / "grasp_search.csv"
    rows = read_rows(csv_path)
    robustness_path = args.output_dir / "grasp_robustness.csv"
    if args.robustness:
        done_conditions = {
            (row["path"], round(float(row["friction"]), 6), round(float(row["mass"]), 6))
            for row in read_rows(robustness_path)
        }
        tasks = [
            (
                row["path"],
                [float(row[column]) for column in Q_REF_COLUMNS],
                _number(row, "retarget_loss", 0.0),
                friction,
                mass,
            )
            for row in rows
            if row.get("success") == "True"
            for friction in args.robust_friction
            for mass in args.robust_mass
            if (row["path"], round(friction, 6), round(mass, 6)) not in done_conditions
        ]
        print(f"robustness: {len(tasks)} episodes to run with {args.workers} workers")
        if tasks:
            write_header = not robustness_path.is_file()
            started = time.time()
            with robustness_path.open("a", newline="", encoding="utf-8") as csv_file, ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(str(args.mano_root), str(args.config), args.retarget_steps, {}),
            ) as pool:
                writer = csv.DictWriter(csv_file, fieldnames=ROBUSTNESS_COLUMNS)
                if write_header:
                    writer.writeheader()
                futures = [pool.submit(_evaluate_robustness, task) for task in tasks]
                for index, future in enumerate(as_completed(futures), start=1):
                    writer.writerow(future.result())
                    csv_file.flush()
                    if index % 50 == 0 or index == len(tasks):
                        print(f"  {index}/{len(tasks)} done, {(time.time() - started) / index:.1f} s per episode", flush=True)
    scores = robustness_scores(read_rows(robustness_path))

    if not args.report_only and not args.robustness:
        done = {row["path"] for row in rows}
        pending = [path for path in find_grasps(args.oakink_dir, args.limit, args.shuffle_seed) if path not in done]
        print(f"{len(done)} grasps already in {csv_path}; {len(pending)} to process with {args.workers} workers")
        if pending:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            limits = {"palm_fit_mm": args.max_palm_fit_mm, "worst_tip_mm": args.max_tip_error_mm}
            write_header = not csv_path.is_file()
            started = time.time()
            with csv_path.open("a", newline="", encoding="utf-8") as csv_file, ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(str(args.mano_root), str(args.config), args.retarget_steps, limits),
            ) as pool:
                writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
                if write_header:
                    writer.writeheader()
                futures = [pool.submit(_evaluate_grasp, path) for path in pending]
                successes = 0
                for index, future in enumerate(as_completed(futures), start=1):
                    row = future.result()
                    writer.writerow(row)
                    csv_file.flush()
                    successes += row["success"] is True
                    if index % 25 == 0 or index == len(pending):
                        elapsed = time.time() - started
                        print(
                            f"  {index}/{len(pending)} done, {successes} successes, "
                            f"{elapsed / index:.1f} s per grasp, about {elapsed / index * (len(pending) - index) / 60:.0f} min left",
                            flush=True,
                        )
            rows = read_rows(csv_path)

    print_report(rows, args.top, scores)
    if args.export_best > 0:
        export_best(rows, args.export_best, args.output_dir, scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
