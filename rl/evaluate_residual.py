from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl.residual_rl_utils import (
    PROJECT_ROOT,
    build_residual_environment,
    load_or_retarget_frames,
    residual_environment_config_from_mapping,
    save_evaluation_rows,
    validate_seed_ranges,
)
from simulation.oakink_dex5_grasp_eval import parse_randomization


def _parse_seed_list(value: str) -> list[int]:
    seeds: list[int] = []
    for part in value.split(","):
        normalized = part.strip()
        if not normalized:
            continue
        if "-" in normalized:
            start, end = (int(item.strip()) for item in normalized.split("-", maxsplit=1))
            if end < start:
                raise argparse.ArgumentTypeError("Seed ranges must be ascending")
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(normalized))
    if not seeds:
        raise argparse.ArgumentTypeError("At least one seed is required")
    return seeds


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate baseline and/or residual SAC Dex5 grasp control on paired seeds."
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        required=True,
        help="Training directory containing config.json, model, and normalization state.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Defaults to experiment-dir/model/sac_final.zip.",
    )
    parser.add_argument(
        "--normalization",
        type=Path,
        default=None,
        help="Defaults to experiment-dir/normalization/vecnormalize.pkl.",
    )
    parser.add_argument(
        "--controller",
        choices=("baseline", "residual_rl", "both"),
        default="both",
    )
    parser.add_argument("--seeds", type=_parse_seed_list, default=list(range(80, 100)))
    parser.add_argument(
        "--randomization",
        default=None,
        help="Override episode randomization: none, friction, mass, or friction,mass.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--q-ref-path",
        type=Path,
        default=None,
        help="Use this q_ref sequence (.npy) instead of the one saved with the experiment.",
    )
    parser.add_argument(
        "--oakink-hand",
        type=Path,
        default=None,
        help="Retarget this OakInk hand_param.pkl again with the current retargeter (needs --mano-root).",
    )
    parser.add_argument("--mano-root", type=Path, default=None)
    parser.add_argument(
        "--calibration",
        choices=("none", "neutral"),
        default="none",
        help="Used with --oakink-hand. 'none' uses the retargeter's palm alignment.",
    )
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--save-episodes", action="store_true")
    args = parser.parse_args()
    if (args.oakink_hand is None) != (args.mano_root is None):
        parser.error("--oakink-hand and --mano-root must be given together")
    if args.oakink_hand is not None and args.q_ref_path is not None:
        parser.error("Use either --q-ref-path or --oakink-hand, not both")
    if args.viewer and len(args.seeds) != 1:
        parser.error("--viewer requires exactly one evaluation seed")
    if args.viewer and args.controller == "both":
        parser.error("--viewer requires --controller baseline or residual_rl")
    if args.randomization is not None:
        try:
            args.randomization_modes = parse_randomization(args.randomization)
        except ValueError as error:
            parser.error(str(error))
    else:
        args.randomization_modes = None
    return args


def _load_training_payload(experiment_dir: Path) -> dict[str, Any]:
    config_path = experiment_dir / "config.json"
    with config_path.open(encoding="utf-8") as config_file:
        return json.load(config_file)


def _seed_range(payload: dict[str, Any], name: str) -> set[int]:
    ranges = payload.get("seeds", {}).get(name, {})
    if not isinstance(ranges, dict) or "start" not in ranges or "end" not in ranges:
        return set()
    start = int(ranges["start"])
    end = int(ranges["end"])
    if end < start:
        raise ValueError(f"seeds.{name}.end must be >= start")
    return set(range(start, end + 1))


def _resolve_saved_path(value: str | Path, experiment_dir: Path) -> Path:
    path = Path(value)
    if path.is_file():
        return path
    candidate = experiment_dir / path.name
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Could not resolve saved artifact: {value}")


def _make_normalizer(
    frames,
    environment_config,
    normalization_path: Path,
) -> VecNormalize:
    base = DummyVecEnv(
        [
            lambda: build_residual_environment(
                frames,
                environment_config=environment_config,
            )
        ]
    )
    normalizer = VecNormalize.load(str(normalization_path), base)
    normalizer.training = False
    normalizer.norm_reward = False
    return normalizer


def _evaluate_controller(
    controller: Literal["baseline", "residual_rl"],
    *,
    frames,
    environment_config,
    seeds: list[int],
    model: SAC | None,
    normalizer: VecNormalize | None,
    output_directory: Path,
    viewer: bool,
    save_episodes: bool,
) -> list[dict[str, object]]:
    controller_config = replace(
        environment_config,
        artifact_root=output_directory,
        record_episode_artifacts=save_episodes,
    )
    environment = build_residual_environment(
        frames,
        environment_config=controller_config,
        render_mode="human" if viewer else None,
    )
    rows: list[dict[str, object]] = []
    try:
        for seed in seeds:
            observation, _ = environment.reset(seed=seed)
            terminated = False
            truncated = False
            while not terminated and not truncated:
                if controller == "baseline":
                    action = np.zeros(environment.action_space.shape, dtype=np.float32)
                else:
                    if model is None or normalizer is None:
                        raise RuntimeError("Residual evaluation requires model and normalization state")
                    policy_observation = normalizer.normalize_obs(observation)
                    action, _ = model.predict(policy_observation, deterministic=True)
                observation, _, terminated, truncated, info = environment.step(action)
            metrics = dict(info["episode_metrics"])
            metrics.update(
                {
                    "evaluation_seed": seed,
                    "controller": controller,
                    "terminated": terminated,
                    "truncated": truncated,
                }
            )
            rows.append(metrics)
    finally:
        environment.close()
    return rows


def _summary(rows: list[dict[str, object]], *, controller: str) -> dict[str, object]:
    successes = sum(bool(row["success"]) for row in rows)
    failure_reasons: dict[str, int] = {}
    for row in rows:
        reason = str(row.get("failure_reason") or "")
        if reason:
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
    numeric_keys = (
        "total_reward",
        "stable_hold_time",
        "maximum_lift_height",
        "maximum_object_velocity",
        "object_displacement",
        "maximum_tracking_error",
        "mean_tracking_error",
        "maximum_residual",
        "mean_residual",
        "maximum_torque",
        "mean_torque",
    )
    means = {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in numeric_keys
    }
    return {
        "controller": controller,
        "episodes": len(rows),
        "successes": successes,
        "failures": len(rows) - successes,
        "success_rate": successes / len(rows) if rows else 0.0,
        "failure_reasons": failure_reasons,
        "means": means,
        "test_seeds": [int(row["evaluation_seed"]) for row in rows],
        "q_ref_sha256": rows[0]["q_ref_sha256"] if rows else None,
    }


def _write_comparison(
    output_directory: Path,
    baseline_rows: list[dict[str, object]],
    rl_rows: list[dict[str, object]],
) -> Path:
    by_seed_baseline = {int(row["evaluation_seed"]): row for row in baseline_rows}
    by_seed_rl = {int(row["evaluation_seed"]): row for row in rl_rows}
    shared_seeds = sorted(set(by_seed_baseline) & set(by_seed_rl))
    rows: list[dict[str, object]] = []
    for seed in shared_seeds:
        baseline = by_seed_baseline[seed]
        residual = by_seed_rl[seed]
        rows.append(
            {
                "evaluation_seed": seed,
                "same_q_ref": baseline["q_ref_sha256"] == residual["q_ref_sha256"],
                "same_friction": baseline["friction"] == residual["friction"],
                "same_mass": baseline["mass"] == residual["mass"],
                "baseline_success": baseline["success"],
                "residual_rl_success": residual["success"],
                "baseline_reward": baseline["total_reward"],
                "residual_rl_reward": residual["total_reward"],
                "reward_delta": float(residual["total_reward"]) - float(baseline["total_reward"]),
                "baseline_failure_reason": baseline["failure_reason"],
                "residual_rl_failure_reason": residual["failure_reason"],
            }
        )
    output_directory.mkdir(parents=True, exist_ok=True)
    path = output_directory / "paired_comparison.csv"
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]) if rows else ["evaluation_seed"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> int:
    args = _parse_args()
    payload = _load_training_payload(args.experiment_dir)
    _, test_seeds = validate_seed_ranges(payload)
    if test_seeds and not set(args.seeds).issubset(test_seeds):
        raise ValueError("Evaluation seeds must be contained in configured seeds.test")
    environment_config = residual_environment_config_from_mapping(payload["environment"])
    if args.randomization_modes is not None:
        environment_config = replace(
            environment_config,
            randomization=args.randomization_modes,
        )
    output_dir = args.output_dir or args.experiment_dir / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.oakink_hand is not None:
        # Retarget again with the current retargeter instead of the saved q_ref.
        frames, _, urdf_path = load_or_retarget_frames(
            q_ref_path=None,
            oakink_hand=args.oakink_hand,
            mano_root=args.mano_root,
            urdf_path=environment_config.scene_config.urdf_path,
            calibration=args.calibration,
        )
        new_q_ref_path = output_dir / "q_ref_sequence.npy"
        np.save(new_q_ref_path, np.stack([frame.q_ref for frame in frames]))
        np.save(output_dir / "retarget_losses.npy", np.asarray([frame.loss for frame in frames]))
        print(f"Retargeted q_ref ({args.calibration} calibration): {new_q_ref_path}")
    else:
        q_ref_path = args.q_ref_path or _resolve_saved_path(payload["q_ref"]["path"], args.experiment_dir)
        frames, _, urdf_path = load_or_retarget_frames(
            q_ref_path=q_ref_path,
            oakink_hand=None,
            mano_root=None,
            urdf_path=environment_config.scene_config.urdf_path,
        )
    environment_config = replace(
        environment_config,
        scene_config=replace(environment_config.scene_config, urdf_path=urdf_path),
    )
    model: SAC | None = None
    normalizer: VecNormalize | None = None
    if args.controller in {"residual_rl", "both"}:
        model_path = args.model or args.experiment_dir / "model" / "sac_final.zip"
        normalization_path = args.normalization or args.experiment_dir / "normalization" / "vecnormalize.pkl"
        normalizer = _make_normalizer(frames, environment_config, normalization_path)
        model = SAC.load(str(model_path), device="auto")

    all_results: dict[str, list[dict[str, object]]] = {}
    if args.controller in {"baseline", "both"}:
        rows = _evaluate_controller(
            "baseline",
            frames=frames,
            environment_config=environment_config,
            seeds=args.seeds,
            model=None,
            normalizer=None,
            output_directory=output_dir / "baseline",
            viewer=args.viewer,
            save_episodes=args.save_episodes,
        )
        save_evaluation_rows(output_dir / "baseline", rows, summary=_summary(rows, controller="baseline"))
        all_results["baseline"] = rows
    if args.controller in {"residual_rl", "both"}:
        rows = _evaluate_controller(
            "residual_rl",
            frames=frames,
            environment_config=environment_config,
            seeds=args.seeds,
            model=model,
            normalizer=normalizer,
            output_directory=output_dir / "residual_rl",
            viewer=args.viewer,
            save_episodes=args.save_episodes,
        )
        save_evaluation_rows(output_dir / "residual_rl", rows, summary=_summary(rows, controller="residual_rl"))
        all_results["residual_rl"] = rows
    if args.controller == "both":
        comparison_path = _write_comparison(
            output_dir,
            all_results["baseline"],
            all_results["residual_rl"],
        )
        print(f"Paired comparison: {comparison_path}")
    for controller, rows in all_results.items():
        summary = _summary(rows, controller=controller)
        print(
            f"{controller}: success_rate={summary['success_rate']:.1%} "
            f"episodes={summary['episodes']}"
        )
    if normalizer is not None:
        normalizer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())