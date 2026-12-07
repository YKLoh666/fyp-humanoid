"""The whole-sequence policy with a single-grasp policy driving one hand during its grasp.

    python -m rl.evaluate_pickup_in_sequence --sequence-dir output/rl/ketchup_sequence_seed_0 \\
        --pickup-dir output/rl/ketchup_left_pickup_seed_0 --seeds 80-99

Nothing is trained here. The sequence policy (``rl.train_grasp``, task
``sequence``) drives both hands as usual, except from the pickup's
``start_frame`` until its ``end_frame``: there the pickup policy (task
``grasp``, e.g. ``configs/arctic_left_pickup_sac.yaml``) drives its hand. It
gets the observation it was trained on, computed from the sequence's scene by
``GraspObservation``. Both tasks use the same residual scale, hand shift and
smoothing, so its actions go straight into that hand's outputs of the
sequence task.

``--other-hand`` sets what the other hand does during the pickup: it follows
the sequence policy (``policy``, the default) or gets zero action
(``replay``), as in the pickup's training.

Controllers, on the same seeds (sequence evaluation: the whole recording from
the start):

* ``sequence_rl``: the sequence policy alone, as ``rl.evaluate_grasp`` runs it.
* ``with_pickup``: the sequence policy with the pickup policy in its window.
* ``anchored``: as ``with_pickup``, and the pickup hand's retargeted trajectory
  is first moved to where the robot put the object down (``with_pickup``'s
  ``anchor``). The pickup policy was trained with the object within 5 mm of
  the person's, and the sequence policies put it down 4-13 cm away.

Writes ``episodes.csv`` and ``summary.json`` to ``--output`` (default
``<sequence-dir>/evaluation_with_<pickup run>``) and prints the comparison,
with the share of episodes whose bottle is still followed at the pickup's
end frame. ``--video SEED`` also renders both controllers on that seed.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from environment.arctic_grasp_env import ArcticGraspConfig, _rotation_angle
from rl.evaluate_grasp import TASKS, parse_seeds, policy_function, print_comparison, record_episode, run_episode, summarize
from rl.train_grasp import SEQUENCE_SIDES, hand_outputs, load_experiment, load_trained, make_environment, resolve_checkpoint

Policy = Callable[[np.ndarray], np.ndarray]
ANCHOR_FRAMES = 8  # frames before the pickup in which its hand's trajectory moves to the robot's object
ANCHOR_SPEED = 0.015  # m per frame (45 cm/s), per axis


class GraspObservation:
    """``ArcticGraspEnv``'s observation of its hand and window, computed from an ``ArcticSequenceEnv``.

    The grasp task's carrying frames come from the same retargeted hand
    height; its drift is measured from the hand's first carrying frame after
    the window's start, as ``ArcticGraspEnv.step`` does.
    """

    def __init__(self, config: ArcticGraspConfig, scene) -> None:
        self.config = config
        height = scene.hand_poses[config.side][:, 2, 3]
        window = height[config.start_frame : config.end_frame + 1]
        self.hand_rise = height - float(window[: max(1, len(window) // 2)].min())
        self.carrying = self.hand_rise >= config.carry_rise
        self.carry_reference: np.ndarray | None = None

    def reset(self) -> None:
        self.carry_reference = None

    def __call__(self, env) -> np.ndarray:
        """``env`` has just been stepped to (or reset at) a frame of the window."""
        config, scene, side = self.config, env.scene, self.config.side
        frame = min(env.frame, len(scene.q_ref[side]) - 1)
        relative = env._relative_pose(side)
        drift, rotation_drift = np.zeros(3), 0.0
        if env.frame > config.start_frame and self.carrying[env.frame]:
            if self.carry_reference is None:
                self.carry_reference = relative
            drift = relative[:3, 3] - self.carry_reference[:3, 3]
            rotation_drift = _rotation_angle(self.carry_reference[:3, :3].T @ relative[:3, :3])
        q, q_dot = scene.command_positions(side)
        slip = env.slip_velocity[side] if config.observe_slip else np.zeros(3)
        phase = (env.frame - config.start_frame) / (config.end_frame - config.start_frame)
        observation = np.concatenate(
            [
                q,
                q_dot,
                scene.q_ref[side][frame],
                env.finger_residual[side] / max(config.residual_scale, 1e-9),
                env.hand_offset[side] * 100.0,
                scene.finger_forces(side),
                relative[:3, 3] * 100.0,
                relative[:3, :2].T.reshape(6),
                slip * 100.0,
                drift * 100.0,
                [rotation_drift],
                [phase, self.hand_rise[frame] * 100.0, float(self.carrying[frame])],
            ]
        )
        return observation.astype(np.float32)


def check_compatible(sequence_config, pickup_config: ArcticGraspConfig) -> None:
    """The pickup's actions mean the same in the sequence task."""
    for name in ("object_name", "residual_scale", "hand_offset_scale", "residual_smoothing", "grip"):
        if getattr(sequence_config, name) != getattr(pickup_config, name):
            raise ValueError(f"{name} differs: sequence {getattr(sequence_config, name)}, pickup {getattr(pickup_config, name)}")
    if pickup_config.hand_offset_scale <= 0:
        raise ValueError("the pickup policy has no hand shift")


def with_pickup(env, sequence_policy: Policy, pickup_policy: Policy, pickup_config: ArcticGraspConfig, *,
                other_hand: str = "policy", anchor: bool = False) -> Policy:
    """A policy for ``env`` (an ArcticSequenceEnv): the sequence policy, with the pickup policy's
    hand from ``start_frame`` to ``end_frame``.

    ``anchor``: in the ``ANCHOR_FRAMES`` frames up to the pickup's start, the pickup hand's
    whole retargeted trajectory moves (at most ``ANCHOR_SPEED`` per frame, horizontally)
    to the robot's object's offset from the person's, and stays there. The object then
    lies in the hand where the pickup policy was trained to find it.
    """
    if other_hand not in ("policy", "replay"):
        raise ValueError("other_hand must be policy or replay")
    side = pickup_config.side
    observe = GraspObservation(pickup_config, env.scene)
    hand = hand_outputs(env.action_size, side)
    other = hand_outputs(env.action_size, next(name for name in SEQUENCE_SIDES if name != side))
    offset = np.zeros(3)

    def policy(observation: np.ndarray) -> np.ndarray:
        if env.frame == env.episode_start:
            observe.reset()
            offset[:] = 0.0
        if anchor and pickup_config.start_frame - ANCHOR_FRAMES <= env.frame <= pickup_config.start_frame:
            target = env.scene.object_pose()[:3, 3] - env.reference_com[min(env.frame, env.reference.frame_count - 1)]
            target[2] = 0.0
            offset[:] += np.clip(target - offset, -ANCHOR_SPEED, ANCHOR_SPEED)
            env.scene.set_hand_anchor(side, offset)
        action = np.array(sequence_policy(observation), dtype=np.float64)
        if pickup_config.start_frame <= env.frame < pickup_config.end_frame:
            action[hand] = pickup_policy(observe(env))
            if other_hand == "replay":
                action[other] = 0.0
        return action

    return policy


class _Spaces(gym.Env):
    """Only a trained run's spaces: enough to load its normalisation without building its environment."""

    def __init__(self, observation_space: spaces.Space, action_space: spaces.Space) -> None:
        self.observation_space, self.action_space = observation_space, action_space


def load_policy(experiment_dir: Path, checkpoint: str) -> Policy:
    """A trained run's deterministic policy (with its observation normalisation)."""
    name = resolve_checkpoint(experiment_dir, checkpoint)
    model = SAC.load(str(experiment_dir / "model" / f"sac_{name}.zip"), device="cpu")
    normalizer = VecNormalize.load(
        str(experiment_dir / "normalization" / f"vecnormalize_{name}.pkl"),
        DummyVecEnv([lambda: _Spaces(model.observation_space, model.action_space)]),
    )
    normalizer.training = False
    normalizer.norm_reward = False
    return policy_function(model, normalizer)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the sequence policy with a pickup policy driving one hand in its window.")
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--pickup-dir", type=Path, required=True)
    parser.add_argument("--sequence-checkpoint", default="selected")
    parser.add_argument("--pickup-checkpoint", default="selected")
    parser.add_argument("--seeds", default="80-99")
    parser.add_argument("--other-hand", choices=("policy", "replay"), default="policy")
    parser.add_argument("--controllers", default="sequence_rl,with_pickup,anchored")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--video", type=int, default=None, metavar="SEED")
    args = parser.parse_args()

    task, sequence_config = load_experiment(args.sequence_dir)
    pickup_task, pickup_config = load_experiment(args.pickup_dir)
    if (task, pickup_task) != ("sequence", "grasp"):
        raise ValueError(f"need a sequence run and a grasp run, got {task} and {pickup_task}")
    check_compatible(sequence_config, pickup_config)
    if args.video is not None:
        sequence_config = replace(sequence_config, ghost=True)  # the person's bottle in the video
    seeds = parse_seeds(args.seeds)
    controllers = [name.strip() for name in args.controllers.split(",") if name.strip()]
    suffix = "" if args.other_hand == "policy" else "_other_hand_replay"
    output = args.output or args.sequence_dir / f"evaluation_with_{args.pickup_dir.name}{suffix}"
    checkpoints = {
        "sequence": resolve_checkpoint(args.sequence_dir, args.sequence_checkpoint),
        "pickup": resolve_checkpoint(args.pickup_dir, args.pickup_checkpoint),
    }

    environment = make_environment(task, sequence_config)
    rows: list[dict[str, object]] = []
    summaries: dict[str, dict[str, object]] = {}
    try:
        if not environment.start_frame < pickup_config.start_frame < pickup_config.end_frame <= environment.end_frame:
            raise ValueError(f"the pickup window {pickup_config.start_frame}-{pickup_config.end_frame} is not inside the sequence")
        sequence_policy = policy_function(*load_trained(args.sequence_dir, environment, args.sequence_checkpoint))
        pickup_policy = load_policy(args.pickup_dir, args.pickup_checkpoint)
        policies = {
            "sequence_rl": sequence_policy,
            "with_pickup": with_pickup(environment, sequence_policy, pickup_policy, pickup_config, other_hand=args.other_hand),
            "anchored": with_pickup(
                environment, sequence_policy, pickup_policy, pickup_config, other_hand=args.other_hand, anchor=True
            ),
        }
        for controller in controllers:
            controller_rows = [
                {"controller": controller, "seed": seed, **run_episode(environment, seed, policies[controller])}
                for seed in seeds
            ]
            rows.extend(controller_rows)
            summary = summarize(controller_rows, task)
            # Still followed when the pickup's window ends (lost later or never).
            summary["past_pickup_rate"] = float(
                np.mean([not row["lost"] or row["lost_frame"] > pickup_config.end_frame for row in controller_rows])
            )
            summaries[controller] = summary
            if args.video is not None:
                record_episode(
                    environment, args.video, policies[controller], output / f"{controller}_seed{args.video}.mp4", controller,
                    fps=TASKS[task]["fps"], distance=TASKS[task]["camera_distance"],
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
            {
                "sequence_dir": str(args.sequence_dir),
                "pickup_dir": str(args.pickup_dir),
                "checkpoints": checkpoints,
                "other_hand": args.other_hand,
                "pickup_window": [pickup_config.start_frame, pickup_config.end_frame],
                "seeds": seeds,
                "controllers": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print_comparison(summaries, task)
    for controller, summary in summaries.items():
        print(f"{controller:12s} still followed at frame {pickup_config.end_frame}: {summary['past_pickup_rate']:.0%}")
    print(f"episodes: {output / 'episodes.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
