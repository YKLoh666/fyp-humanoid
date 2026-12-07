"""Watch a controller on the ARCTIC grasp or sequence in the MuJoCo viewer.

    python -m rl.view_grasp                                   # the trained policy, seed 83, looping
    python -m rl.view_grasp --controller replay               # the baseline on the same episode
    python -m rl.view_grasp --controller grip_rule --seed 90 --slow 1

Controllers as in ``rl/evaluate_grasp.py``: ``residual_rl`` (the policy,
deterministic; ``--checkpoint selected`` by default), ``replay`` and
``grip_rule``. The episode (frames 34-74, 1.3 s) plays at ``--slow`` times
slower than real time and repeats until the window is closed (``--once`` plays
it once and holds the last frame). The overlay shows the frame, whether the
hand is carrying and whether the bottle is held firmly; the terminal prints
the episode's metrics. For a whole-sequence run (``task: sequence``) the
recorded bottle is shown as a translucent green ghost.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from mujoco import viewer as mujoco_viewer

from rl.residual_rl_utils import PROJECT_ROOT
from rl.train_grasp import load_experiment, load_trained, make_environment, resolve_checkpoint


CONTROLLERS = ("residual_rl", "replay", "grip_rule")


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch a controller on the ARCTIC grasp in the MuJoCo viewer.")
    parser.add_argument(
        "--experiment-dir", type=Path, default=PROJECT_ROOT / "output" / "rl" / "ketchup_grasp_held_seed_0"
    )
    parser.add_argument("--checkpoint", default="selected", help="final, step_<n> or selected.")
    parser.add_argument("--controller", choices=CONTROLLERS, default="residual_rl")
    parser.add_argument("--seed", type=int, default=83, help="Episode seed (mass, friction, bottle pose).")
    parser.add_argument("--grip", type=float, default=0.6, help="Grip of the grip_rule controller.")
    parser.add_argument("--slow", type=float, default=3.0, help="Slow-motion factor (1 = real time).")
    parser.add_argument("--once", action="store_true", help="Play the episode once, then hold the last frame.")
    args = parser.parse_args()
    if args.slow <= 0:
        parser.error("--slow must be positive")

    task, config = load_experiment(args.experiment_dir)
    if task == "sequence":
        config = replace(config, ghost=True)
    if args.controller == "grip_rule":
        config = replace(config, grip=args.grip)
    environment = make_environment(task, config)
    label = args.controller
    policy = None
    if args.controller == "residual_rl":
        checkpoint = resolve_checkpoint(args.experiment_dir, args.checkpoint)
        model, normalizer = load_trained(args.experiment_dir, environment, checkpoint)
        label = f"residual_rl ({args.experiment_dir.name}, {checkpoint})"

        def policy(observation):
            action, _ = model.predict(normalizer.normalize_obs(observation[None]), deterministic=True)
            return action[0]

    scene = environment.scene
    frame_time = args.slow / scene.config.fps
    try:
        observation, info = environment.reset(seed=args.seed)
        conditions = info["conditions"]
        print(
            f"{label}, seed {args.seed}: mass {conditions['mass']:.3f} kg, friction {conditions['friction']:.2f}, "
            f"bottle offset {conditions['dx'] * 1000:+.1f}/{conditions['dy'] * 1000:+.1f} mm "
            f"{np.degrees(conditions['dyaw']):+.1f} deg; {args.slow:g}x slow motion",
            flush=True,
        )
        with mujoco_viewer.launch_passive(scene.model, scene.data) as handle:
            handle.cam.lookat[:] = scene.object_pose()[:3, 3] + np.array([0.0, 0.0, 0.08])
            handle.cam.distance = 0.9 if task == "sequence" else 0.6
            handle.cam.azimuth, handle.cam.elevation = -90.0, -20.0
            episode = 0
            while handle.is_running():
                if episode > 0:
                    observation, _ = environment.reset(seed=args.seed)
                episode += 1
                status = "approach and grasp"
                _show(handle, label, environment.frame, status)
                start = time.perf_counter()
                steps = 0
                while handle.is_running():
                    action = np.zeros(environment.action_size) if policy is None else policy(observation)
                    observation, _, terminated, truncated, info = environment.step(action)
                    steps += 1
                    if info["carrying"]:
                        status = "carrying, held firmly" if info["held"] else "carrying, NOT held firmly"
                    elif steps > 1 and environment.carry_reference is not None:
                        status = "setting down"
                    _show(handle, label, environment.frame, status)
                    lag = steps * frame_time - (time.perf_counter() - start)
                    if lag > 0:
                        time.sleep(lag)
                    if terminated or truncated:
                        break
                else:
                    break
                metrics = info["episode_metrics"]
                verdict = "SUCCESS" if metrics["success"] else ("LOST the bottle" if metrics["lost"] else "failed")
                if task == "sequence":
                    where = f" at frame {metrics['lost_frame']}" if metrics["lost"] else ""
                    detail = (
                        f"{verdict}{where}, {metrics['segments_completed']}/{metrics['segments_total']} carries, "
                        f"held {metrics['held_fraction']:.0%} of the carrying, "
                        f"mean error {metrics['mean_position_error_cm']:.1f} cm"
                    )
                else:
                    detail = (
                        f"{verdict}, lift {metrics['lift_ratio']:.2f}, held {metrics['held_fraction']:.0%} of the carry, "
                        f"drift {metrics['mean_drift_cm']:.1f} cm, max rotation {metrics['max_rotation_drift_deg']:.0f} deg"
                    )
                print(f"episode {episode}: {detail}", flush=True)
                _show(handle, label, environment.frame, verdict)
                # Hold the last frame (for good with --once, else for a moment).
                hold_until = time.perf_counter() + (float("inf") if args.once else 1.5)
                while handle.is_running() and time.perf_counter() < hold_until:
                    handle.sync()
                    time.sleep(1.0 / 30.0)
    finally:
        environment.close()
    return 0


def _show(handle, label: str, frame: int, status: str) -> None:
    """Overlay text (MuJoCo >= 3.2 viewers), then draw the frame."""
    if hasattr(handle, "set_texts"):
        handle.set_texts(
            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, label, f"frame {frame}  {status}")
        )
    handle.sync()


if __name__ == "__main__":
    raise SystemExit(main())
