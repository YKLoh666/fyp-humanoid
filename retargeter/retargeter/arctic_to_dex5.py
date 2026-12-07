"""Retarget ARCTIC hand keypoints (npz exports such as data/ketchup_grab_01.npz) to two Dex5 hands.

Input: an ARCTIC export with ``right_gt_world`` and ``left_gt_world``, each
(T, 21, 3) hand keypoints in metres in the ARCTIC world frame (z up), in
OpenPose order: wrist, thumb CMC/MCP/IP/tip, then MCP/PIP/DIP/tip of the
index, middle, ring and little fingers. The export is 30 frames per second.

Method
------
For each hand the whole sequence is solved at once. Unknowns per frame: the
16 commanded Dex5 joint angles and the pose of the Dex5 base in the world
(6-DoF, no scaling). The cost compares, in the world and at true size, the
robot's 21 keypoints (``retargeter/dex5_hand.py``) with the person's:

    sum_k w_k |R_t r_k(q_t) + p_t - h_k(t)|^2      (k = 21 keypoints)
    + w_palm |F(robot) - F(person)|^2               (palm orientation)
    + clearance: fingers must stay a finger width apart
    + speed: joint speeds within the URDF velocity limits
    + smoothness of q, p and R between frames + a small pull of the four
      finger-spread joints towards 0

The Dex5 is about 35% bigger than a human hand with differently proportioned
fingers (all four the same length, a long thumb), so not every point can
match. Two weight profiles choose what matters most:

* ``precision`` (default): the fingertips carry the largest weight, so the
  robot fingertips land on the person's (where an object is touched).
* ``power``: the palm placement and orientation and the finger joints come
  first, for grasps held against the palm.

In both, joint limits hold exactly; fingers may touch but not pass through
each other (sample points along adjacent finger centre lines stay two finger
radii apart, ``retargeter/dex5_hand.py``); and a final pass clamps every
frame-to-frame change to the URDF velocity limit, so no command exceeds it.
Finally the H2 wrist (``retargeter/h2_wrist.py``): the Dex5 base pose of every
frame is split into a freely moving forearm and three wrist angles within
their limits, so the hand always reaches its rotation.

Run from the repository root:

    python -m retargeter.arctic_to_dex5 data/ketchup_grab_01.npz
    python -m retargeter.arctic_to_dex5 data/ketchup_grab_01.npz --profile power
    python -m retargeter.arctic_to_dex5 data/ketchup_grab_01.npz --viewer
    python -m retargeter.arctic_to_dex5 data/ketchup_grab_01.npz --play-only --snapshot out.png --frame 60

Output, in ``--output-dir`` (default ``output/keypoints/<sequence>``, or
``<sequence>_power`` for the power profile), one folder per hand:

    q_ref_sequence.npy            (T, 16) commanded joint angles, radians, Dex5 command order
    robot_base_pose.npy           (T, 4, 4) Dex5 base pose in the ARCTIC world frame
    q_wrist_ref_sequence.npy      (T, 3) H2 wrist roll, pitch, yaw, radians (within limits)
    forearm_pose.npy              (T, 4, 4) H2 forearm (wrist roll frame) pose in the world
    robot_keypoints.npy           (T, 21, 3) robot keypoints in the world, metres
    keypoint_error.npy            (T, 21) distance robot - human keypoint, metres
    retarget_summary.json         (in --output-dir) errors and settings of both hands
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from retargeter.dex5_hand import (
    BONES,
    FINGERS,
    KEYPOINT_COUNT,
    SIDES,
    TIP_KEYPOINTS,
    Dex5Hand,
    finger_samples,
    rpy_matrix,
)
from retargeter.h2_wrist import decompose_hand_poses, summarize_decomposition


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FPS = 30.0
KEYPOINT_ARRAY = "{side}_{keypoints}"
# Which keypoints of the export to retarget: the motion-capture ground truth by default; e.g.
# "pred_world" for the raw WiLoR estimate in the same export, or "est_world" for a video
# estimate written by simulation/demos.py (from_video).
DEFAULT_KEYPOINTS = "gt_world"
# Keypoint groups (OpenPose order).
WRIST = (0,)
THUMB_BASE = (1,)
KNUCKLES = (5, 9, 13, 17)
MIDDLE_JOINTS = (2, 6, 10, 14, 18)  # thumb MCP, finger PIP
DISTAL_JOINTS = (3, 7, 11, 15, 19)  # thumb IP, finger DIP
SPREAD_COMMANDS = (4, 7, 10, 13)  # Roll_21, _31, _41, _51 in q_ref


@dataclass(frozen=True)
class RetargetSettings:
    """Weights of the keypoint groups (relative) and of the regularisers."""

    tip: float = 8.0
    knuckle: float = 0.3
    middle_joint: float = 0.15
    distal_joint: float = 0.15
    thumb_base: float = 0.2
    wrist: float = 0.3
    # Palm orientation: |F_robot - F_person|_F^2 of the palm frames (see palm_frames).
    palm: float = 0.5
    # Finger clearance (per cm^2 that two finger centre lines come closer than a finger width).
    clearance: float = 2000.0
    # Extra gap beyond one finger width (m): the link meshes are deeper than they are wide.
    clearance_margin: float = 0.005
    # The clearance weight grows geometrically from clearance * clearance_start to clearance
    # over the iterations: the fit settles first, then the fingers are pushed apart. A stiff
    # weight from the start stalls the optimiser; a soft one lets the fit push through.
    clearance_start: float = 0.01
    # Joint speed above velocity_margin x the URDF limit (per (rad/frame)^2).
    speed: float = 1.0e4
    velocity_margin: float = 0.95
    # Penalties on frame-to-frame change: joints (rad^2), position (cm^2), rotation (|dR|_F^2).
    smooth_joints: float = 0.5
    smooth_position: float = 0.02
    smooth_rotation: float = 20.0
    spread_prior: float = 0.02
    iterations: int = 1500

    def weights(self) -> np.ndarray:
        weights = np.zeros(KEYPOINT_COUNT)
        for group, value in (
            (TIP_KEYPOINTS, self.tip),
            (KNUCKLES, self.knuckle),
            (MIDDLE_JOINTS, self.middle_joint),
            (DISTAL_JOINTS, self.distal_joint),
            (THUMB_BASE, self.thumb_base),
            (WRIST, self.wrist),
        ):
            weights[list(group)] = value
        return weights


PROFILES = {
    "precision": RetargetSettings(),
    "power": RetargetSettings(
        tip=2.0, knuckle=3.0, middle_joint=0.5, distal_joint=0.5, thumb_base=0.5, wrist=1.0, palm=10.0
    ),
}


@dataclass
class HandResult:
    side: str
    q_ref: np.ndarray  # (T, 16)
    base_pose: np.ndarray  # (T, 4, 4)
    robot_keypoints: np.ndarray  # (T, 21, 3) world
    human_keypoints: np.ndarray  # (T, 21, 3) world
    q_wrist: np.ndarray | None = None  # (T, 3)
    forearm_pose: np.ndarray | None = None  # (T, 4, 4)
    wrist_summary: dict | None = None
    speed_clamp_mm: float = 0.0  # median fingertip change caused by the final speed clamp

    @property
    def keypoint_error(self) -> np.ndarray:
        return np.linalg.norm(self.robot_keypoints - self.human_keypoints, axis=2)


def load_sequence(path: Path, keypoints: str = DEFAULT_KEYPOINTS) -> dict[str, np.ndarray]:
    """Both hands' world keypoints (``<side>_<keypoints>``) from an ARCTIC export, checked."""
    names = {side: KEYPOINT_ARRAY.format(side=side, keypoints=keypoints) for side in SIDES}
    with np.load(path) as archive:
        hands = {}
        for side in SIDES:
            key = names[side]
            if key not in archive.files:
                raise ValueError(f"{path} has no {key}; expected an ARCTIC export like data/ketchup_grab_01.npz")
            keypoints = np.asarray(archive[key], dtype=np.float64)
            if keypoints.ndim != 3 or keypoints.shape[1:] != (KEYPOINT_COUNT, 3):
                raise ValueError(f"{key} must have shape (T, 21, 3), got {keypoints.shape}")
            if not np.all(np.isfinite(keypoints)):
                raise ValueError(f"{key} has missing (non-finite) keypoints")
            hands[side] = keypoints
    return hands


def _kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation with target ~= R source + t (no scaling, no mirroring)."""
    source_centre, target_centre = source.mean(axis=0), target.mean(axis=0)
    left, _, right = np.linalg.svd((target - target_centre).T @ (source - source_centre))
    rotation = left @ np.diag([1.0, 1.0, np.sign(np.linalg.det(left @ right))]) @ right
    return rotation, target_centre - rotation @ source_centre


def palm_frames(points):
    """(..., 3, 3) palm frames (columns: across, along the fingers, normal) of (..., 21, 3) keypoints.

    across = index knuckle - little knuckle; along = knuckle-row centre - wrist;
    orthonormalised. Works on numpy arrays and torch tensors.
    """
    if isinstance(points, torch.Tensor):
        norm = lambda x: torch.linalg.norm(x, dim=-1, keepdim=True)  # noqa: E731
        cross = lambda a, b: torch.cross(a, b, dim=-1)  # noqa: E731
        stack = lambda items: torch.stack(items, dim=-1)  # noqa: E731
    else:
        norm = lambda x: np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
        cross = lambda a, b: np.cross(a, b, axis=-1)  # noqa: E731
        stack = lambda items: np.stack(items, axis=-1)  # noqa: E731
    along = points[..., [5, 9, 13, 17], :].mean(-2) - points[..., 0, :]
    along = along / norm(along)
    across = points[..., 5, :] - points[..., 17, :]
    across = across - (across * along).sum(-1)[..., None] * along
    across = across / norm(across)
    return stack([across, along, cross(across, along)])


def _clearance(points: torch.Tensor, radius: float) -> torch.Tensor:
    """Sum over frames of squared overlap (cm^2) between the four fingers' centre lines (points in cm)."""
    samples = finger_samples(points)  # (T, 4, S, 3)
    total = torch.zeros((), dtype=points.dtype)
    for first in range(4):
        for second in range(first + 1, 4):
            distance = torch.cdist(samples[:, first], samples[:, second])
            total = total + (torch.relu(2.0 * radius - distance) ** 2).sum()
    return total


def _limit_speed(q_ref: np.ndarray, hand: Dex5Hand) -> np.ndarray:
    """Clamp every frame-to-frame change to the URDF velocity limit (forward pass)."""
    step = hand.command_velocity / FPS
    limited = q_ref.copy()
    for frame in range(1, len(limited)):
        limited[frame] = np.clip(limited[frame], limited[frame - 1] - step, limited[frame - 1] + step)
    return np.clip(limited, hand.command_lower, hand.command_upper)


def _so3_exp(vector: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(vector, dim=-1, keepdim=True).clamp_min(1e-12)[..., None]
    axis = vector / angle[..., 0]
    skew = torch.zeros(vector.shape[:-1] + (3, 3), dtype=vector.dtype)
    skew[..., 0, 1], skew[..., 0, 2], skew[..., 1, 2] = -axis[..., 2], axis[..., 1], -axis[..., 0]
    skew = skew - skew.transpose(-1, -2)
    return torch.eye(3, dtype=vector.dtype) + torch.sin(angle) * skew + (1 - torch.cos(angle)) * (skew @ skew)


def retarget_hand(
    human: np.ndarray,
    hand: Dex5Hand,
    settings: RetargetSettings = RetargetSettings(),
    *,
    progress: bool = False,
) -> HandResult:
    """Joint angles and base poses for every frame of one hand (see the module docstring)."""
    human = np.asarray(human, dtype=np.float64)
    frames = len(human)
    # The robot's wrist point sits as far behind the centre of its knuckle row as the person's wrist does.
    knuckle_centre = human[:, list(KNUCKLES)].mean(axis=1)
    hand.wrist_distance = float(np.median(np.linalg.norm(human[:, 0] - knuckle_centre, axis=1)))
    start_q = hand.clamp(torch.full((16,), 0.2, dtype=torch.float64)).numpy()
    rest_points = hand.keypoints(start_q)
    palm = list(WRIST + THUMB_BASE + KNUCKLES)
    start_rotation = np.zeros((frames, 3, 3))
    start_position = np.zeros((frames, 3))
    for frame in range(frames):
        start_rotation[frame], start_position[frame] = _kabsch(rest_points[palm], human[frame, palm])

    # Lengths in centimetres, so a 1 cm miss of a unit-weight point costs about 1.
    target = torch.as_tensor(human * 100.0)
    weights = torch.as_tensor(settings.weights())[None, :, None]
    weight_sum = float(weights.sum()) * frames
    human_palm = palm_frames(torch.as_tensor(human))
    speed_limit = torch.as_tensor(settings.velocity_margin * hand.command_velocity / FPS)
    radius_cm = (hand.finger_radius + 0.5 * settings.clearance_margin) * 100.0
    base_rotation = torch.as_tensor(start_rotation)
    q = torch.nn.Parameter(torch.as_tensor(np.tile(start_q, (frames, 1))))
    rotation_update = torch.nn.Parameter(torch.zeros(frames, 3, dtype=torch.float64))
    position = torch.nn.Parameter(torch.as_tensor(start_position * 100.0))
    optimizer = torch.optim.Adam(
        [{"params": [q], "lr": 0.03}, {"params": [rotation_update], "lr": 0.01}, {"params": [position], "lr": 0.1}]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, settings.iterations, eta_min=3e-5)
    spread = list(SPREAD_COMMANDS)
    started = time.perf_counter()
    for iteration in range(settings.iterations):
        optimizer.zero_grad()
        rotation = base_rotation @ _so3_exp(rotation_update)
        local = hand.keypoints(q) * 100.0
        robot = (rotation[:, None] @ local[..., None])[..., 0] + position[:, None]
        fit = (weights * (robot - target) ** 2).sum() / weight_sum
        palm = settings.palm * ((palm_frames(robot) - human_palm) ** 2).sum() / frames
        ramp = settings.clearance_start ** (1.0 - iteration / max(settings.iterations - 1, 1))
        clearance = settings.clearance * ramp * _clearance(local, radius_cm) / frames
        speed = settings.speed * (torch.relu((q[1:] - q[:-1]).abs() - speed_limit) ** 2).sum() / frames
        smooth = (
            settings.smooth_joints * ((q[1:] - q[:-1]) ** 2).sum()
            + settings.smooth_position * ((position[1:] - position[:-1]) ** 2).sum()
            + settings.smooth_rotation * ((rotation[1:] - rotation[:-1]) ** 2).sum()
        ) / frames
        prior = settings.spread_prior * (q[:, spread] ** 2).sum() / frames
        (fit + palm + clearance + speed + smooth + prior).backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            q.copy_(hand.clamp(q))
        if progress and (iteration % 200 == 0 or iteration == settings.iterations - 1):
            print(f"  {hand.side}: iteration {iteration}, fit {fit.item():.3f} cm^2 ({time.perf_counter() - started:.0f} s)")

    with torch.no_grad():
        rotation = (base_rotation @ _so3_exp(rotation_update)).numpy()
        translation = position.numpy() / 100.0
        optimised = q.numpy().copy()
    # The speed penalty leaves at most a little over the limit; clamp it exactly.
    q_ref = _limit_speed(optimised, hand)
    base_pose = np.tile(np.eye(4), (frames, 1, 1))
    base_pose[:, :3, :3] = rotation
    base_pose[:, :3, 3] = translation

    def world_points(q_values: np.ndarray) -> np.ndarray:
        return np.einsum("tij,tkj->tki", rotation, hand.keypoints(q_values)) + translation[:, None]

    robot_keypoints = world_points(q_ref)
    tips = list(TIP_KEYPOINTS)
    clamp_change = np.linalg.norm(robot_keypoints[:, tips] - world_points(optimised)[:, tips], axis=2)
    return HandResult(
        hand.side, q_ref, base_pose, robot_keypoints, human, speed_clamp_mm=float(np.median(clamp_change) * 1000.0)
    )


def add_wrist(result: HandResult) -> None:
    """H2 wrist angles and forearm poses that put the Dex5 base exactly at its retargeted poses."""
    wrist = decompose_hand_poses(result.base_pose, result.side)
    result.q_wrist = wrist.q_wrist
    result.forearm_pose = wrist.forearm_poses
    result.wrist_summary = summarize_decomposition(wrist, FPS)


def palm_angle_deg(result: HandResult) -> np.ndarray:
    """(T,) angle between the robot's and the person's palm frames, degrees."""
    relative = np.einsum("tji,tjk->tik", palm_frames(result.human_keypoints), palm_frames(result.robot_keypoints))
    cosine = np.clip((np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def summarize(result: HandResult, *, check_meshes: bool = True) -> dict:
    hand = Dex5Hand(result.side)
    error = result.keypoint_error * 1000.0
    tips = error[:, list(TIP_KEYPOINTS)]
    others = error[:, [k for k in range(KEYPOINT_COUNT) if k not in TIP_KEYPOINTS]]
    worst = tips.max(axis=1)
    step = np.abs(np.diff(result.q_ref, axis=0)).max(axis=1) if len(result.q_ref) > 1 else np.zeros(1)
    speed = np.abs(np.diff(result.q_ref, axis=0)) * FPS
    over_speed = np.any(speed > hand.command_velocity * (1.0 + 1e-6), axis=1) if len(result.q_ref) > 1 else np.zeros(1, bool)
    at_limit = (result.q_ref <= hand.command_lower + 0.01) | (result.q_ref >= hand.command_upper - 0.01)
    palm = palm_angle_deg(result)
    knuckles = [5, 9, 13, 17]
    knuckle_offset = np.linalg.norm(
        result.robot_keypoints[:, knuckles].mean(axis=1) - result.human_keypoints[:, knuckles].mean(axis=1), axis=1
    )
    summary = {
        "side": result.side,
        "frames": int(len(result.q_ref)),
        "tip_error_mm_median": {finger: float(np.median(tips[:, i])) for i, finger in enumerate(FINGERS)},
        "tip_error_mm_p90": {finger: float(np.percentile(tips[:, i], 90)) for i, finger in enumerate(FINGERS)},
        "worst_tip_mm_median": float(np.median(worst)),
        "worst_tip_mm_p90": float(np.percentile(worst, 90)),
        "worst_tip_mm_max": float(worst.max()),
        "other_keypoints_mm_median": float(np.median(others)),
        "palm_angle_deg_median": float(np.median(palm)),
        "palm_angle_deg_p90": float(np.percentile(palm, 90)),
        "knuckle_offset_mm_median": float(np.median(knuckle_offset) * 1000.0),
        "joint_change_per_frame_rad_max": float(step.max()),
        "over_speed_frames": int(over_speed.sum()),
        "speed_clamp_tip_change_mm_median": result.speed_clamp_mm,
        "joint_at_limit_percent": {
            name: float(at_limit[:, index].mean() * 100.0) for index, name in enumerate(hand.command_joint_names)
        },
    }
    if check_meshes:
        overlapping, deepest = hand.self_overlap(result.q_ref)
        summary["finger_overlap_frames"] = int(overlapping.sum())
        summary["finger_overlap_mm_max"] = deepest * 1000.0
    if result.wrist_summary is not None:
        summary["wrist"] = result.wrist_summary
    return summary


def save(results: dict[str, HandResult], output_dir: Path, source: Path, settings: RetargetSettings) -> Path:
    for side, result in results.items():
        folder = output_dir / side
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "q_ref_sequence.npy", result.q_ref.astype(np.float32))
        np.save(folder / "robot_base_pose.npy", result.base_pose)
        np.save(folder / "robot_keypoints.npy", result.robot_keypoints)
        np.save(folder / "keypoint_error.npy", result.keypoint_error)
        if result.q_wrist is not None:
            np.save(folder / "q_wrist_ref_sequence.npy", result.q_wrist.astype(np.float32))
            np.save(folder / "forearm_pose.npy", result.forearm_pose)
        # Left over from the fixed-forearm wrist of earlier versions.
        (folder / "wrist_orientation_error.npy").unlink(missing_ok=True)
    path = output_dir / "retarget_summary.json"
    path.write_text(
        json.dumps(
            {"source": str(source), "fps": FPS, "settings": asdict(settings), "hands": [summarize(r) for r in results.values()]},
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def load_saved(output_dir: Path, sequence: dict[str, np.ndarray]) -> dict[str, HandResult]:
    """Results saved by an earlier run, matched with the sequence's human keypoints."""
    results = {}
    for side in SIDES:
        folder = output_dir / side
        if not (folder / "q_ref_sequence.npy").is_file():
            continue
        q_ref = np.load(folder / "q_ref_sequence.npy").astype(np.float64)
        if len(q_ref) != len(sequence[side]):
            raise ValueError(f"{folder} has {len(q_ref)} frames, the sequence {len(sequence[side])}")
        results[side] = HandResult(
            side,
            q_ref,
            np.load(folder / "robot_base_pose.npy"),
            np.load(folder / "robot_keypoints.npy"),
            sequence[side],
        )
    if not results:
        raise FileNotFoundError(f"No retargeted hands in {output_dir}")
    return results


# --- viewing ------------------------------------------------------------------


class OverlayScene:
    """Both Dex5 hands in the ARCTIC world with the person's keypoints drawn on top (see ``draw_keypoints``)."""

    def __init__(self, results: dict[str, HandResult]) -> None:
        import mujoco

        self.mujoco = mujoco
        self.results = results
        self.hands = {side: Dex5Hand(side) for side in results}
        spec = mujoco.MjSpec()
        spec.compiler.degree = False
        spec.visual.global_.offwidth = 1600
        spec.visual.global_.offheight = 900
        spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
        spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
        all_points = np.concatenate([r.human_keypoints.reshape(-1, 3) for r in results.values()])
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[2.0, 2.0, 0.05],
            pos=[0.0, 0.0, float(all_points[:, 2].min()) - 0.10],
            rgba=[0.22, 0.24, 0.27, 1.0],
        )
        for side, hand in self.hands.items():
            for link, path in hand.link_meshes.items():
                spec.add_mesh(name=f"{side}_{link}", file=str(path.resolve().as_posix()))
            base = spec.worldbody.add_body(name=f"{side}_base", mocap=True)
            bodies = {hand.root_link: base}
            visual = dict(contype=0, conaffinity=0, rgba=[0.82, 0.84, 0.88, 0.55])
            base.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{side}_{hand.root_link}", **visual)
            for joint in hand.joints:
                quaternion = np.zeros(4)
                mujoco.mju_mat2Quat(quaternion, rpy_matrix(joint.rpy).reshape(9))
                body = bodies[joint.parent].add_body(name=f"{side}_{joint.child}", pos=list(joint.xyz), quat=list(quaternion))
                body.add_joint(name=f"{side}_{joint.name}", axis=list(joint.axis))
                if joint.child in hand.link_meshes:
                    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{side}_{joint.child}", **visual)
                bodies[joint.child] = body
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.qpos = {
            side: np.asarray([self.model.joint(f"{side}_{name}").qposadr[0] for name in hand.joint_names])
            for side, hand in self.hands.items()
        }
        self.mocap = {side: int(self.model.body(f"{side}_base").mocapid[0]) for side in self.hands}
        self.frame_count = min(len(r.q_ref) for r in results.values())
        self.centre = all_points.mean(axis=0)

    def set_frame(self, frame: int) -> None:
        mujoco = self.mujoco
        for side, result in self.results.items():
            self.data.qpos[self.qpos[side]] = self.hands[side].full_qpos(result.q_ref[frame]).numpy()
            quaternion = np.zeros(4)
            mujoco.mju_mat2Quat(quaternion, result.base_pose[frame, :3, :3].reshape(9))
            self.data.mocap_pos[self.mocap[side]] = result.base_pose[frame, :3, 3]
            self.data.mocap_quat[self.mocap[side]] = quaternion
        mujoco.mj_kinematics(self.model, self.data)

    def draw(self, scene, frame: int) -> None:
        for result in self.results.values():
            draw_keypoints(scene, result.human_keypoints[frame], result.robot_keypoints[frame])


def draw_keypoints(scene, human: np.ndarray, robot: np.ndarray | None = None) -> None:
    """Add a hand's keypoints to a MuJoCo scene (``MjvScene``), all (21, 3) in the scene's world.

    Red: the person's fingertips; blue: the person's other keypoints and bones;
    green (translucent, larger): the robot fingertips, so a matched tip shows as
    a red dot inside a green halo; yellow: the robot's other keypoints.
    """
    import mujoco

    def sphere(position, radius, rgba):
        if scene.ngeom < scene.maxgeom:
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]),
                np.asarray(position, dtype=np.float64), np.eye(3).reshape(9), np.asarray(rgba, dtype=np.float32),
            )
            scene.ngeom += 1

    for first, second in BONES:
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).reshape(9),
            np.asarray((0.2, 0.55, 1.0, 1.0), dtype=np.float32),
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0012, human[first], human[second])
        scene.ngeom += 1
    for index in range(KEYPOINT_COUNT):
        tip = index in TIP_KEYPOINTS
        sphere(human[index], 0.004 if tip else 0.0035, (1.0, 0.1, 0.1, 1.0) if tip else (0.2, 0.55, 1.0, 1.0))
        if robot is not None:
            sphere(robot[index], 0.0065 if tip else 0.003, (0.1, 0.9, 0.1, 0.45) if tip else (1.0, 0.85, 0.1, 1.0))


def render_snapshot(results: dict[str, HandResult], frame: int, path: Path) -> Path:
    """PNG of one frame: per hand (one row each) the person's view (from +y, above) and a side view."""
    import mujoco
    from PIL import Image

    overlay = OverlayScene(results)
    frame = int(np.clip(frame, 0, overlay.frame_count - 1))
    overlay.set_frame(frame)
    rows = []
    with mujoco.Renderer(overlay.model, height=480, width=640) as renderer:
        for result in results.values():
            camera = mujoco.MjvCamera()
            camera.lookat[:] = 0.5 * (result.human_keypoints[frame].mean(axis=0) + result.robot_keypoints[frame].mean(axis=0))
            camera.distance = 0.38
            views = []
            # Side view from outside the hand: the right hand is at -x, the left at +x.
            for azimuth, elevation in ((-90.0, -45.0), (0.0 if result.side == "right" else 180.0, -15.0)):
                camera.azimuth, camera.elevation = azimuth, elevation
                renderer.update_scene(overlay.data, camera)
                overlay.draw(renderer.scene, frame)
                views.append(renderer.render())
            rows.append(np.concatenate(views, axis=1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)
    return path


def play(results: dict[str, HandResult], fps: float = FPS) -> None:
    from mujoco import viewer

    overlay = OverlayScene(results)
    print("viewer: red = person's fingertips, blue = person's joints, green = Dex5 fingertips, yellow = Dex5 joints")
    with viewer.launch_passive(overlay.model, overlay.data) as handle:
        handle.cam.lookat[:] = overlay.centre
        handle.cam.distance, handle.cam.azimuth, handle.cam.elevation = 0.9, -90.0, -35.0
        started = time.perf_counter()
        while handle.is_running():
            frame = int((time.perf_counter() - started) * fps) % overlay.frame_count
            with handle.lock():
                overlay.set_frame(frame)
                handle.user_scn.ngeom = 0
                overlay.draw(handle.user_scn, frame)
            handle.sync()
            time.sleep(1.0 / 60.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Retarget an ARCTIC hand-keypoint export to two Dex5 hands.")
    parser.add_argument("sequence", type=Path, help="ARCTIC export, e.g. data/ketchup_grab_01.npz")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: output/keypoints/<sequence name>.")
    parser.add_argument("--side", choices=("right", "left", "both"), default="both")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES),
        default="precision",
        help="precision: fingertips first (default); power: palm placement and posture first.",
    )
    parser.add_argument("--iterations", type=int, default=None, help="Optimiser steps (default 1500).")
    parser.add_argument(
        "--keypoints",
        default=DEFAULT_KEYPOINTS,
        help="Which keypoints of the export: <side>_<this> (default gt_world; e.g. pred_world for raw WiLoR).",
    )
    parser.add_argument("--play-only", action="store_true", help="Do not retarget; show the results saved in --output-dir.")
    parser.add_argument("--viewer", action="store_true", help="Play both hands with the person's keypoints on top.")
    parser.add_argument("--snapshot", type=Path, default=None, help="Write one frame of the overlay to this PNG.")
    parser.add_argument("--frame", type=int, default=0, help="Frame for --snapshot.")
    args = parser.parse_args()
    if args.iterations is not None and args.iterations <= 0:
        parser.error("--iterations must be positive")
    suffix = ("" if args.profile == "precision" else f"_{args.profile}") + (
        "" if args.keypoints == DEFAULT_KEYPOINTS else f"_{args.keypoints}"
    )
    output_dir = args.output_dir or PROJECT_ROOT / "output" / "keypoints" / f"{args.sequence.stem}{suffix}"
    sequence = load_sequence(args.sequence, args.keypoints)
    sides = SIDES if args.side == "both" else (args.side,)

    if args.play_only:
        results = {side: r for side, r in load_saved(output_dir, sequence).items() if side in sides}
    else:
        settings = PROFILES[args.profile]
        if args.iterations is not None:
            settings = replace(settings, iterations=args.iterations)
        results = {}
        for side in sides:
            print(f"{side}: retargeting {len(sequence[side])} frames")
            result = retarget_hand(sequence[side], Dex5Hand(side), settings, progress=True)
            add_wrist(result)
            results[side] = result
            summary = summarize(result)
            print(
                f"{side}: fingertip error median "
                + ", ".join(f"{finger} {value:.1f}" for finger, value in summary["tip_error_mm_median"].items())
                + f" mm; worst fingertip median {summary['worst_tip_mm_median']:.1f} / p90 {summary['worst_tip_mm_p90']:.1f} mm; "
                f"other keypoints median {summary['other_keypoints_mm_median']:.1f} mm; "
                f"palm angle median {summary['palm_angle_deg_median']:.1f} deg; "
                f"finger overlap {summary['finger_overlap_frames']}/{summary['frames']} frames; "
                f"over speed {summary['over_speed_frames']} frames; "
                f"wrist at limit {summary['wrist']['wrist_at_limit_frames']} frames"
            )
        print(f"summary: {save(results, output_dir, args.sequence, settings)}")
    if args.snapshot is not None:
        print(f"snapshot of frame {args.frame}: {render_snapshot(results, args.frame, args.snapshot)}")
    if args.viewer:
        play(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
