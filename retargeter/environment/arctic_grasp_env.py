"""Residual RL for grasping an ARCTIC object with the retargeted Dex5 hand (e.g. ketchup_grab_01).

Baseline
--------
The baseline replays the retargeted human grasp (``retargeter.arctic_to_dex5``)
open loop in ``simulation/arctic_grab.py``: the H2 forearm follows the
retargeted hand path, the wrist and the 16 finger commands follow the
retargeted angles. On ketchup_grab_01 that replay touches the bottle but never
lifts it.

Why the policy also moves the hand
----------------------------------
Finger corrections alone cannot rescue this grasp. Closing every finger by a
further 0.3-0.8 rad, even with the motors' full 0.93 N m, lifts the bottle
by at most 35% of the hand's rise: the retargeted grip sits high on the tall
bottle (where the person held it), and the bottle pivots out of it when the
hand rises and tilts. The Dex5 is about 35% bigger than the person's hand, so
the person's grip height is not the right one for it; gripping 4-6 cm lower
carries the bottle. So the action also shifts the hand within ``hand_offset_scale``
in its own (retargeted) frame, which the arm would execute.

Action and episode
------------------
Once per sequence frame (30 Hz), with ``a`` in [-1, 1]^19:

    finger_residual_t = s * finger_residual_(t-1) + (1 - s) * residual_scale    * a[:16]
    hand_offset_t     = s * hand_offset_(t-1)     + (1 - s) * hand_offset_scale * a[16:]
    finger command    = q_ref(t) + finger_residual_t   (clipped to the joint limits)
    hand target       = retargeted hand pose(t), moved by hand_offset_t in its frame

With a zero action both stay zero and the episode is the baseline.

An episode runs over frames ``start_frame`` .. ``end_frame`` of the sequence,
for one hand. "Carrying" frames are those where the retargeted hand is at
least ``carry_rise`` above the height it grasps at.

Success and stability
---------------------
* Lost: the object's pose relative to the hand drifts more than ``drop_drift``
  from the pose it had when carrying began, or it falls off the pedestal. The
  episode ends.
* Grasp success: not lost, off the pedestal in every carrying frame, and
  lifted to at least ``min_lift_ratio`` of the hand's rise.
* Stability: the fraction of carrying frames with the object held firmly
  (drift within ``max_drift`` and ``max_rotation_drift_deg``), mean drift,
  maximum rotation in the hand and its swing (tilt of the object's long axis,
  without the spin about it), slip speed and fingers in contact.

Reward per frame (``GraspRewardWeights``): carrying, following the hand up and
holding firmly are paid each carrying frame; drift and rotation in the hand are
charged; a small bonus for thumb-plus-finger contact before carrying; small
action costs; success at the end, a penalty when lost. Without the ``held``
term (and with rotation at 1 per rad) policies learned to lift the bottle but
let it swing 30-75 degrees in the grip.

Each reset samples what the simulation is unsure of: object mass and friction
(both assumed) and a few millimetres of error in the fitted object rest pose.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from simulation.arctic_grab import SIDES, ArcticGrabScene, grab_config
from simulation.arctic_object import object_module


CONTACT_FORCE = 0.2  # N; a finger counts as touching the object above this


@dataclass(frozen=True)
class GraspRewardWeights:
    # Every carrying frame the object is not lost and off the pedestal.
    carry: float = 1.0
    # Object rise / hand rise in a carrying frame (up to 1).
    follow: float = 1.0
    # Every carrying frame the object is held firmly (within max_drift and
    # max_rotation_drift_deg of its in-hand pose when carrying began).
    held: float = 1.0
    # Per centimetre / per radian of drift from the in-hand pose when carrying began.
    drift: float = 0.2
    rotation_drift: float = 2.0
    # Before carrying: thumb plus other fingers on the object (up to 1).
    contact: float = 0.1
    # Size and change of the action (mean over its components).
    action: float = 0.02
    action_change: float = 0.05
    success: float = 20.0
    lost: float = 10.0


@dataclass(frozen=True)
class ArcticGraspConfig:
    object_name: str = "ketchup"
    # Retargeted sequence folder (right/ left/); None = the object module's RETARGET_DIR.
    retarget_dir: str | None = None
    side: str = "right"
    start_frame: int = 34
    end_frame: int = 74
    # Hand height above its grasp height (m) from which the hand is carrying.
    carry_rise: float = 0.03
    # Residual on the 16 finger commands (rad), hand shift (m, 0 = fingers only),
    # and their first-order filter per frame.
    residual_scale: float = 0.5
    hand_offset_scale: float = 0.06
    residual_smoothing: float = 0.5
    # Success and stability limits.
    min_lift_ratio: float = 0.7
    max_drift: float = 0.03
    max_rotation_drift_deg: float = 25.0
    drop_drift: float = 0.06
    # The hand-tuned contact-aware grip of simulation/arctic_grab.py (0 = off: the pure replay).
    grip: float = 0.0
    # Where the object starts: its rest pose fitted from the hands (False), or
    # ARCTIC's recorded pose at start_frame (True; needs <sequence>.object.npy,
    # see simulation/arctic_reference.py), e.g. where the person put it down
    # before a later grasp.
    recorded_object: bool = False
    # Also replay the other retargeted hand (zero residual), as in the whole
    # sequence; otherwise only ``side`` is in the scene.
    replay_other_hand: bool = False
    # The object's velocity in the hand (slip) in the observation. Up to
    # 2026-12-04 it was always observed as 0 (by mistake); runs trained then
    # load with False (rl.train_grasp.load_experiment), as their policies expect.
    observe_slip: bool = True
    # Randomisation of each episode (None / 0 = nominal).
    mass_range: tuple[float, float] | None = (0.15, 0.35)
    friction_range: tuple[float, float] | None = (0.8, 1.4)
    position_noise: float = 0.005
    yaw_noise_deg: float = 10.0
    rewards: GraspRewardWeights = field(default_factory=GraspRewardWeights)

    def __post_init__(self) -> None:
        if self.end_frame <= self.start_frame:
            raise ValueError("end_frame must be after start_frame")
        if not 0.0 <= self.residual_smoothing < 1.0:
            raise ValueError("residual_smoothing must be in [0, 1)")
        if self.residual_scale < 0 or self.hand_offset_scale < 0:
            raise ValueError("residual_scale and hand_offset_scale must be nonnegative")
        if self.side not in ("right", "left"):
            raise ValueError("side must be 'right' or 'left'")


def _rotation_angle(rotation: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))


class ArcticGraspEnv(gym.Env):
    """Gymnasium environment: residual finger commands and hand shift on a retargeted ARCTIC grasp."""

    metadata = {"render_modes": []}

    def __init__(self, config: ArcticGraspConfig = ArcticGraspConfig()) -> None:
        super().__init__()
        self.config = config
        module = object_module(config.object_name)
        retarget_dir = Path(config.retarget_dir) if config.retarget_dir else module.RETARGET_DIR
        object_settings: dict[str, Any] = {"object_config": module.config(texture=False)}
        self.start_pose: np.ndarray | None = None
        if config.recorded_object:
            from simulation.arctic_reference import build_reference

            reference = build_reference(config.object_name)
            if config.end_frame >= reference.frame_count:
                raise ValueError(f"end_frame {config.end_frame} is beyond the recording ({reference.frame_count} frames)")
            # As in the sequence task: the block under the recorded first pose, the recorded cap angle.
            object_settings = {"object_config": reference.object_config, "rest_pose": reference.poses[0]}
            self.start_pose = reference.poses[config.start_frame]
        grab = grab_config(
            config.object_name,
            **object_settings,
            start_frame=config.start_frame,
            grip=config.grip,
            sides=SIDES if config.replay_other_hand else (config.side,),
        )
        self.scene = ArcticGrabScene(retarget_dir, grab)
        if config.end_frame >= self.scene.frame_count:
            raise ValueError(f"end_frame {config.end_frame} is beyond the sequence ({self.scene.frame_count} frames)")
        self.steps_per_frame = int(round(1.0 / (grab.fps * grab.timestep)))
        # Carrying frames, from the retargeted hand height.
        height = self.scene.hand_poses[config.side][:, 2, 3]
        window = height[config.start_frame : config.end_frame + 1]
        self.grasp_height = float(window[: max(1, len(window) // 2)].min())
        self.hand_rise = height - self.grasp_height
        self.carrying = self.hand_rise >= config.carry_rise
        if not self.carrying[config.start_frame : config.end_frame + 1].any():
            raise ValueError("The hand never rises by carry_rise in this window: nothing is carried")
        self.q_ref = self.scene.q_ref[config.side]
        # The object's long axis (least principal moment of inertia) in its body
        # frame; its tilt in the hand is the "swing", rotation without the spin
        # about that axis.
        body = self.scene.object_body
        inertial = np.zeros(9)
        mujoco.mju_quat2Mat(inertial, self.scene.model.body_iquat[body])
        self.object_axis = inertial.reshape(3, 3)[:, int(np.argmin(self.scene.model.body_inertia[body]))]
        self.action_size = 16 + (3 if config.hand_offset_scale > 0 else 0)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.action_size,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self._observation_size(),), dtype=np.float32)
        self._episode_conditions: dict[str, float | None] = {}

    # --- gymnasium -------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        config = self.config
        rng = self.np_random
        conditions: dict[str, float | None] = {"mass": None, "friction": None, "dx": 0.0, "dy": 0.0, "dyaw": 0.0}
        if config.mass_range is not None:
            conditions["mass"] = float(rng.uniform(*config.mass_range))
        if config.friction_range is not None:
            conditions["friction"] = float(rng.uniform(*config.friction_range))
        if config.position_noise > 0:
            conditions["dx"], conditions["dy"] = (float(v) for v in rng.uniform(-1, 1, size=2) * config.position_noise)
        if config.yaw_noise_deg > 0:
            conditions["dyaw"] = float(np.radians(rng.uniform(-1, 1) * config.yaw_noise_deg))
        self._episode_conditions = conditions
        self.scene.set_object_physics(mass=conditions["mass"], friction=conditions["friction"])
        self.scene.reset(object_offset=(conditions["dx"], conditions["dy"], conditions["dyaw"]), object_pose=self.start_pose)
        self.rest_object_height = float(self.scene.object_pose()[2, 3])
        self.frame = config.start_frame
        self.finger_residual = np.zeros(16)
        self.hand_offset = np.zeros(3)
        self.action = np.zeros(self.action_size)
        self.carry_reference: np.ndarray | None = None
        self.previous_relative = self._relative_pose()
        self.slip_velocity = np.zeros(3)  # m/s of the object in the hand frame, over the last frame
        self.metrics = {
            "carry_frames": 0,
            "held_frames": 0,
            "drift_sum_cm": 0.0,
            "max_drift_cm": 0.0,
            "max_rotation_drift_deg": 0.0,
            "max_swing_deg": 0.0,
            "thumb_contact_frames": 0,
            "fingers_in_contact_sum": 0.0,
            "grip_force_sum": 0.0,
            "slip_speed_sum": 0.0,
            "residual_abs_sum": 0.0,
            "hand_offset_sum_cm": 0.0,
            "max_object_rise_cm": 0.0,
            "max_hand_rise_cm": 0.0,
            "steps": 0,
        }
        self.carried_off_pedestal = True
        self.lost = False
        return self._observation(np.zeros(3), 0.0), {"conditions": dict(conditions)}

    def step(self, action: np.ndarray):
        config = self.config
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(self.action_size), -1.0, 1.0)
        previous_action = self.action
        self.action = action
        smoothing = config.residual_smoothing
        self.finger_residual = smoothing * self.finger_residual + (1.0 - smoothing) * config.residual_scale * action[:16]
        self.scene.set_command_offset(config.side, self.finger_residual)
        if self.action_size > 16:
            self.hand_offset = smoothing * self.hand_offset + (1.0 - smoothing) * config.hand_offset_scale * action[16:]
            self.scene.set_hand_offset(config.side, self.hand_offset)
        for _ in range(self.steps_per_frame):
            self.scene.step()
        self.frame += 1

        relative = self._relative_pose()
        self.slip_velocity = (relative[:3, 3] - self.previous_relative[:3, 3]) * self.scene.config.fps
        slip = float(np.linalg.norm(self.slip_velocity))
        self.previous_relative = relative
        forces = self.scene.finger_forces(config.side)
        touching = forces[:5] > CONTACT_FORCE
        _, pedestal = self.scene.contact_counts()
        carrying = bool(self.carrying[self.frame])
        object_rise = self.scene.object_pose()[2, 3] - self.rest_object_height
        hand_rise = float(self.hand_rise[self.frame])

        drift = np.zeros(3)
        distance = 0.0
        rotation_drift = 0.0
        held = False
        if carrying:
            if self.carry_reference is None:
                self.carry_reference = relative
            drift = relative[:3, 3] - self.carry_reference[:3, 3]
            distance = float(np.linalg.norm(drift))
            rotation_drift = _rotation_angle(self.carry_reference[:3, :3].T @ relative[:3, :3])
            axis_cosine = (self.carry_reference[:3, :3] @ self.object_axis) @ (relative[:3, :3] @ self.object_axis)
            swing = float(np.degrees(np.arccos(np.clip(axis_cosine, -1.0, 1.0))))
            self.metrics["max_swing_deg"] = max(self.metrics["max_swing_deg"], swing)
            held = distance <= config.max_drift and rotation_drift <= np.radians(config.max_rotation_drift_deg)
            held = held and not pedestal
            self.carried_off_pedestal &= not pedestal
            self.lost = distance > config.drop_drift
        self.lost |= object_rise < -0.03  # fell off the pedestal

        weights = config.rewards
        follow = float(np.clip(object_rise / hand_rise, 0.0, 1.0)) if carrying and hand_rise > 0 else 0.0
        terms = {
            "carry": weights.carry * float(carrying and not pedestal and not self.lost),
            "follow": weights.follow * follow,
            "held": weights.held * float(held),
            "drift": -weights.drift * distance * 100.0,
            "rotation_drift": -weights.rotation_drift * rotation_drift,
            "contact": 0.0
            if self.carry_reference is not None
            else weights.contact * float(touching[0]) * min(1.0, float(touching[1:].sum()) / 2.0),
            "action": -weights.action * float(np.mean(action**2)),
            "action_change": -weights.action_change * float(np.mean((action - previous_action) ** 2)),
            "success": 0.0,
            "lost": 0.0,
        }

        metrics = self.metrics
        metrics["steps"] += 1
        metrics["residual_abs_sum"] += float(np.mean(np.abs(self.finger_residual)))
        metrics["hand_offset_sum_cm"] += float(np.linalg.norm(self.hand_offset)) * 100.0
        if carrying:
            metrics["carry_frames"] += 1
            metrics["held_frames"] += int(held)
            metrics["drift_sum_cm"] += distance * 100.0
            metrics["max_drift_cm"] = max(metrics["max_drift_cm"], distance * 100.0)
            metrics["max_rotation_drift_deg"] = max(metrics["max_rotation_drift_deg"], float(np.degrees(rotation_drift)))
            metrics["thumb_contact_frames"] += int(touching[0])
            metrics["fingers_in_contact_sum"] += float(touching.sum())
            metrics["grip_force_sum"] += float(forces.sum())
            metrics["slip_speed_sum"] += float(slip)
            metrics["max_object_rise_cm"] = max(metrics["max_object_rise_cm"], object_rise * 100.0)
            metrics["max_hand_rise_cm"] = max(metrics["max_hand_rise_cm"], hand_rise * 100.0)

        terminated = False
        if self.lost:
            terms["lost"] = -weights.lost
            terminated = True
        elif self.frame >= config.end_frame:
            terminated = True
            if self._succeeded():
                terms["success"] = weights.success

        info: dict[str, Any] = {"reward_terms": terms, "frame": self.frame, "carrying": carrying, "held": held}
        if terminated:
            info["episode_metrics"] = self.episode_metrics()
        return self._observation(drift, rotation_drift), float(sum(terms.values())), terminated, False, info

    def close(self) -> None:
        if getattr(self, "scene", None) is not None:
            self.scene.close()
            self.scene = None

    # --- task -------------------------------------------------------------------
    def _relative_pose(self) -> np.ndarray:
        """Object pose in the hand (Dex5 base) frame."""
        return np.linalg.inv(self.scene.hand_pose(self.config.side)) @ self.scene.object_pose()

    def _lift_ratio(self) -> float:
        metrics = self.metrics
        return metrics["max_object_rise_cm"] / metrics["max_hand_rise_cm"] if metrics["max_hand_rise_cm"] > 0 else 0.0

    def _succeeded(self) -> bool:
        return (
            not self.lost
            and self.carried_off_pedestal
            and self.metrics["carry_frames"] > 0
            and self._lift_ratio() >= self.config.min_lift_ratio
        )

    def episode_metrics(self) -> dict[str, object]:
        metrics = self.metrics
        carry = max(metrics["carry_frames"], 1)
        steps = max(metrics["steps"], 1)
        return {
            "success": bool(self._succeeded()),
            "lost": bool(self.lost),
            "frames": int(metrics["steps"]),
            "carry_frames": int(metrics["carry_frames"]),
            "lift_ratio": self._lift_ratio(),
            "held_fraction": metrics["held_frames"] / carry,
            "mean_drift_cm": metrics["drift_sum_cm"] / carry,
            "max_drift_cm": metrics["max_drift_cm"],
            "max_rotation_drift_deg": metrics["max_rotation_drift_deg"],
            "max_swing_deg": metrics["max_swing_deg"],
            "thumb_contact_fraction": metrics["thumb_contact_frames"] / carry,
            "mean_fingers_in_contact": metrics["fingers_in_contact_sum"] / carry,
            "mean_grip_force_n": metrics["grip_force_sum"] / carry,
            "mean_slip_speed_cm_s": 100.0 * metrics["slip_speed_sum"] / carry,
            "mean_abs_finger_residual_rad": metrics["residual_abs_sum"] / steps,
            "mean_hand_offset_cm": metrics["hand_offset_sum_cm"] / steps,
            **{f"condition_{key}": value for key, value in self._episode_conditions.items()},
        }

    # --- observation ---------------------------------------------------------------
    def _observation_size(self) -> int:
        # q, q_dot, q_ref, finger residual (16 each); hand offset (3); finger forces (6);
        # object pose in the hand (3 + 6); slip velocity in the hand (3); drift (3) and
        # rotation drift (1); phase, hand rise, carrying (3).
        return 16 * 4 + 3 + 6 + 9 + 3 + 4 + 3

    def _observation(self, drift: np.ndarray, rotation_drift: float) -> np.ndarray:
        config = self.config
        q, q_dot = self.scene.command_positions(config.side)
        frame = min(self.frame, len(self.q_ref) - 1)
        relative = self._relative_pose()
        slip = self.slip_velocity if config.observe_slip else np.zeros(3)
        phase = (self.frame - config.start_frame) / (config.end_frame - config.start_frame)
        observation = np.concatenate(
            [
                q,
                q_dot,
                self.q_ref[frame],
                self.finger_residual / max(config.residual_scale, 1e-9),
                self.hand_offset * 100.0,
                self.scene.finger_forces(config.side),
                relative[:3, 3] * 100.0,
                relative[:3, :2].T.reshape(6),
                slip * 100.0,
                np.asarray(drift) * 100.0,
                [rotation_drift],
                [phase, self.hand_rise[frame] * 100.0, float(self.carrying[frame])],
            ]
        )
        return observation.astype(np.float32)

    def interface_spec(self) -> dict[str, object]:
        return {
            "observation_size": self._observation_size(),
            "action_size": self.action_size,
            "config": asdict(self.config),
            "grasp_height": self.grasp_height,
            "carrying_frames": [
                int(frame) for frame in range(self.config.start_frame, self.config.end_frame + 1) if self.carrying[frame]
            ],
        }
