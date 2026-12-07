"""Compare the baseline, the grip rule and a trained residual policy on an ARCTIC grasp or sequence.

    python -m rl.evaluate_grasp --experiment-dir output/rl/ketchup_grasp_held_seed_0 --seeds 80-99 --video 80
    python -m rl.evaluate_grasp --experiment-dir output/rl/ketchup_sequence_seed_0 --checkpoint selected --video 83

The task (``grasp`` or ``sequence``) comes from the run's ``config.json``; a
sequence is always evaluated over the whole recording from the start.
Controllers, each on the same seeds (same mass, friction and rest-pose error):

* ``replay``: the retargeted motion replayed open loop (zero residual).
* ``grip_rule``: the replay plus the hand-tuned contact-aware grip of
  ``simulation/arctic_grab.py`` (``--grip``, default 0.6).
* ``residual_rl``: the replay plus the trained policy's residuals (deterministic).

Writes ``<experiment>/evaluation/episodes.csv`` (one row per controller and
seed) and ``summary.json`` (success rate and mean metrics per controller, and
stability over successful episodes only), and prints the comparison.
``--video SEED`` also renders each controller on that seed.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from rl.train_grasp import load_experiment, load_trained, make_environment, resolve_checkpoint


# Per task: metrics averaged in the summary, those also averaged over successful
# episodes, the printed columns (label, summary key, format) and the video's
# camera distance and frame rate.
TASKS = {
    "grasp": {
        "summary": (
            "lift_ratio", "held_fraction", "mean_drift_cm", "max_drift_cm", "max_rotation_drift_deg",
            "max_swing_deg", "mean_slip_speed_cm_s", "mean_fingers_in_contact", "thumb_contact_fraction",
            "mean_grip_force_n", "carry_frames",
        ),
        "successful": ("held_fraction", "mean_drift_cm", "max_rotation_drift_deg", "max_swing_deg", "mean_slip_speed_cm_s"),
        "columns": (
            ("lift", "mean_lift_ratio", "6.2f"), ("held", "mean_held_fraction", "6.2f"),
            ("drift cm", "mean_mean_drift_cm", "9.1f"), ("rot deg", "mean_max_rotation_drift_deg", "8.1f"),
            ("swing", "mean_max_swing_deg", "6.1f"), ("slip cm/s", "mean_mean_slip_speed_cm_s", "10.1f"),
            ("fingers", "mean_mean_fingers_in_contact", "8.1f"),
        ),
        "camera_distance": 0.6,
        "fps": 10.0,  # 3x slow motion
    },
    "sequence": {
        "summary": (
            "survived_fraction", "segments_completed", "following_fraction", "held_fraction",
            "mean_position_error_cm", "max_position_error_cm", "max_rotation_error_deg",
            "max_in_hand_rotation_deg", "mean_slip_speed_cm_s", "mean_fingers_in_contact", "mean_grip_force_n",
            "lost_frame", "first_carry_rise_ratio", "last_carry_rise_ratio",
        ),
        "successful": ("held_fraction", "mean_position_error_cm", "max_in_hand_rotation_deg", "mean_slip_speed_cm_s"),
        "columns": (
            ("survived", "mean_survived_fraction", "9.2f"), ("lost at", "mean_lost_frame", "8.0f"),
            ("carries", "mean_segments_completed", "8.1f"), ("rise 1st", "mean_first_carry_rise_ratio", "9.2f"),
            ("rise last", "mean_last_carry_rise_ratio", "10.2f"),
            ("follow", "mean_following_fraction", "7.2f"), ("held", "mean_held_fraction", "6.2f"),
            ("err cm", "mean_mean_position_error_cm", "7.1f"), ("in-hand rot", "mean_max_in_hand_rotation_deg", "12.1f"),
            ("slip cm/s", "mean_mean_slip_speed_cm_s", "10.1f"),
        ),
        "camera_distance": 0.9,
        "fps": 30.0,  # real time
    },
}


def parse_seeds(text: str) -> list[int]:
    seeds: list[int] = []
    for part in text.split(","):
        if "-" in part:
            first, last = (int(value) for value in part.split("-"))
            seeds.extend(range(first, last + 1))
        elif part.strip():
            seeds.append(int(part))
    return seeds


def run_episode(environment, seed: int, policy=None, on_frame=None) -> dict[str, object]:
    """One episode; ``policy(observation) -> action`` or None for zero residual.

    ``on_frame(environment, info)`` is called after the reset (info None) and every step."""
    observation, _ = environment.reset(seed=seed)
    if on_frame is not None:
        on_frame(environment, None)
    total = 0.0
    while True:
        action = np.zeros(environment.action_size) if policy is None else policy(observation)
        observation, reward, terminated, truncated, info = environment.step(action)
        total += reward
        if on_frame is not None:
            on_frame(environment, info)
        if terminated or truncated:
            return {**info["episode_metrics"], "return": total}


def policy_function(model, normalizer):
    def policy(observation):
        action, _ = model.predict(normalizer.normalize_obs(observation[None]), deterministic=True)
        return action[0]

    return policy


def record_episode(
    environment, seed: int, policy, path: Path, label: str, *, fps: float = 10.0, distance: float = 0.6
) -> None:
    """MP4 of one episode, one image per sequence frame: the object from the person's side
    and from the side, the camera aimed above where it starts."""
    import cv2
    import mujoco

    scene = environment.scene
    width, height = 640, 480
    scene.model.vis.global_.offwidth = max(scene.model.vis.global_.offwidth, width)
    scene.model.vis.global_.offheight = max(scene.model.vis.global_.offheight, height)
    renderer = mujoco.Renderer(scene.model, height=height, width=width)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (2 * width, height))
    cameras = []

    def on_frame(env, info) -> None:
        if not cameras:
            for azimuth, elevation in ((-90.0, -20.0), (180.0, -10.0)):
                camera = mujoco.MjvCamera()
                camera.lookat[:] = env.scene.object_pose()[:3, 3] + np.array([0.0, 0.0, 0.08])
                camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
                cameras.append(camera)
        images = []
        for camera in cameras:
            renderer.update_scene(env.scene.data, camera)
            images.append(renderer.render())
        image = cv2.cvtColor(np.concatenate(images, axis=1), cv2.COLOR_RGB2BGR)
        state = "" if info is None else ("carrying" if info["carrying"] else "") + (", held" if info["held"] else "")
        cv2.putText(image, f"{label}  seed {seed}  frame {env.frame}  {state}", (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(image)

    try:
        metrics = run_episode(environment, seed, policy, on_frame)
        verdict = "success" if metrics["success"] else ("lost" if metrics["lost"] else "failed")
        print(f"{label}: {path} ({verdict}, held {metrics['held_fraction']:.2f})")
    finally:
        writer.release()
        renderer.close()


def summarize(rows: list[dict[str, object]], task: str = "grasp") -> dict[str, object]:
    spec = TASKS[task]
    summary: dict[str, object] = {
        "episodes": len(rows),
        "success_rate": float(np.mean([row["success"] for row in rows])),
        "lost_rate": float(np.mean([row["lost"] for row in rows])),
    }
    for key in spec["summary"]:
        values = np.asarray([row[key] for row in rows], dtype=float)
        # A metric undefined in an episode (NaN, e.g. no carry reached) is left out of its mean.
        summary[f"mean_{key}"] = float(np.nanmean(values)) if np.isfinite(values).any() else None
    # Stability where the object was actually carried: a controller that never
    # lifts it is not "stable" because it barely moves in the hand.
    carried = [row for row in rows if row["success"]]
    for key in spec["successful"]:
        summary[f"successful_mean_{key}"] = float(np.mean([row[key] for row in carried])) if carried else None
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate replay, grip rule and residual RL on an ARCTIC grasp or sequence.")
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--seeds", default="80-99")
    parser.add_argument("--grip", type=float, default=0.6, help="Grip of the grip-rule baseline.")
    parser.add_argument(
        "--controllers", default="replay,grip_rule,residual_rl", help="Comma-separated subset to evaluate."
    )
    parser.add_argument(
        "--checkpoint",
        default="final",
        help="final, step_<n>, or selected (chosen on validation seeds by rl.select_grasp_checkpoint). "
        "Results go to evaluation/ for final, evaluation_<checkpoint>/ otherwise.",
    )
    parser.add_argument(
        "--video", type=int, default=None, metavar="SEED",
        help="Also write <controller>_seed<SEED>.mp4 of each controller on this seed.",
    )
    args = parser.parse_args()
    task, config = load_experiment(args.experiment_dir)
    spec = TASKS[task]
    if task == "sequence" and args.video is not None:
        config = replace(config, ghost=True)  # the person's bottle in the video
    seeds = parse_seeds(args.seeds)
    controllers = [name.strip() for name in args.controllers.split(",") if name.strip()]

    output = args.experiment_dir / ("evaluation" if args.checkpoint == "final" else f"evaluation_{args.checkpoint}")
    checkpoint = resolve_checkpoint(args.experiment_dir, args.checkpoint)
    rows: list[dict[str, object]] = []
    summaries: dict[str, object] = {}
    for controller in controllers:
        environment = make_environment(task, replace(config, grip=args.grip) if controller == "grip_rule" else config)
        try:
            policy = None
            if controller == "residual_rl":
                policy = policy_function(*load_trained(args.experiment_dir, environment, args.checkpoint))
            controller_rows = []
            for seed in seeds:
                row = {"controller": controller, "seed": seed, **run_episode(environment, seed, policy)}
                controller_rows.append(row)
            rows.extend(controller_rows)
            summaries[controller] = summarize(controller_rows, task)
            if args.video is not None:
                video = output / f"{controller}_seed{args.video}.mp4"
                record_episode(
                    environment, args.video, policy, video, controller,
                    fps=spec["fps"], distance=spec["camera_distance"],
                )
        finally:
            environment.close()

    output.mkdir(parents=True, exist_ok=True)
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(
        json.dumps(
            {"task": task, "seeds": seeds, "checkpoint": checkpoint, "grip_rule_grip": args.grip, "controllers": summaries},
            indent=2,
        ),
        encoding="utf-8",
    )
    print_comparison(summaries, task)
    print(f"episodes: {output / 'episodes.csv'}")
    return 0


def print_comparison(summaries: dict[str, dict[str, object]], task: str) -> None:
    """One line per controller with the task's columns, then stability over its successful episodes."""
    spec = TASKS[task]
    columns = spec["columns"]
    print(f"{'controller':12s} {'success':>8s} " + " ".join(f"{label:>{int(fmt.split('.')[0])}s}" for label, _, fmt in columns))
    for controller, summary in summaries.items():
        values = " ".join(
            format(summary[key], fmt) if summary[key] is not None else "-".rjust(int(fmt.split(".")[0]))
            for _, key, fmt in columns
        )
        print(f"{controller:12s} {summary['success_rate']:8.0%} {values}")
    print("successful episodes only:")
    for controller, summary in summaries.items():
        if summary[f"successful_mean_{spec['successful'][0]}"] is None:
            print(f"{controller:12s} (none)")
            continue
        print(f"{controller:12s} " + "  ".join(f"{key} {summary[f'successful_mean_{key}']:.2f}" for key in spec["successful"]))


if __name__ == "__main__":
    raise SystemExit(main())
