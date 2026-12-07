"""Unitree H2 3-DOF wrists (right and left) carrying the Dex5-1P hands.

Each H2 wrist is a roll (x), pitch (y), yaw (z) chain at the end of the
forearm (``assets/h2_description/H2.urdf`` lines 855-935 for the right arm and
641-746 for the left, on the ``origin/robosuite`` branch, commit a77d28a). This
module is the single source of truth for both chains, used by the MuJoCo scene
builder (``simulation/dex5_physics_scene.py``) and by the retargeter. The notes
below describe the right side; the left side is its mirror image.

Frames
------
* Forearm stub: the frame of ``right_wrist_roll_joint``. The forearm runs
  along its +x; there is no elbow, so ``H2_RIGHT_ELBOW_TO_WRIST_ROLL_XYZ`` is
  kept only for reference.
* Dex5 base: ``base_link00`` of ``Dex5-URDF-R.urdf``. Fingers point along +y,
  the thumb chain along +x, the palm normal is +z.

Mount
-----
The mount rotation maps Dex5 +y (fingers) to wrist +x (continuing the
forearm), Dex5 +x (thumb) to wrist +z and Dex5 +z (palm normal) to wrist +y.
With it, yaw (+-1.22 rad) is flexion/extension and pitch (+-0.576 rad) is
radial/ulnar deviation, as in a human wrist. The translation puts the centre
of the Dex5 wrist-end boss (y = -0.0398, x = -0.0230, z = -0.01365 in the Dex5
frame) on the centre of the yaw-link flange (x = 0.0544 in the yaw frame).
Both centres come from the STL meshes; ``simulation/h2_wrist_preview.py
--measure`` recomputes them.

The branch's own ``right_dex5_mount_joint`` (rpy -pi/2, 0, 0) is not used: it
points the fingers along wrist -z and leaves the palm about 4.6 cm off the
flange.

Wrist retargeting
-----------------
Hand keypoints have no forearm, so the forearm is not fixed: it moves freely
(as an arm would carry it) and the three wrist joints stay within their
limits. ``decompose_hand_poses`` splits every Dex5 base pose into a forearm
pose ``F_t`` and wrist angles ``q_t`` with ``R_hand = F_t W(q_t) R_m`` exactly,
so the hand always reaches its rotation. Of all such splits it picks the one
whose forearm moves most smoothly, with the wrist kept near the middle of its
range: the forearm takes the slow, large turns and the wrist the quick ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
H2_WRIST_MESH_DIR = PROJECT_ROOT / "assets" / "robots" / "H2-wrist" / "R" / "meshes"
H2_LEFT_WRIST_MESH_DIR = PROJECT_ROOT / "assets" / "robots" / "H2-wrist" / "L" / "meshes"
# Where the roll joint sits on the H2 elbow link. Unused while the model stops
# at a forearm stub; kept for when the elbow is added.
H2_RIGHT_ELBOW_TO_WRIST_ROLL_XYZ = (0.13119, 0.021497, -0.013769)
H2_LEFT_ELBOW_TO_WRIST_ROLL_XYZ = (0.13119, -0.021497, -0.013769)


@dataclass(frozen=True)
class H2WristJoint:
    name: str
    # Joint frame origin in the parent link frame (all joint rpy are zero).
    origin_xyz: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float
    upper: float
    effort: float
    velocity: float


@dataclass(frozen=True)
class H2WristLink:
    name: str
    mass: float
    com: tuple[float, float, float]
    # MJCF fullinertia order: ixx iyy izz ixy ixz iyz (URDF lists ixx ixy ixz iyy iyz izz).
    fullinertia: tuple[float, float, float, float, float, float]
    mesh_file: str
    collision: bool


@dataclass(frozen=True)
class H2WristModel:
    side: str
    joints: tuple[H2WristJoint, H2WristJoint, H2WristJoint]
    links: tuple[H2WristLink, H2WristLink, H2WristLink]
    # Pose of the Dex5 base_link00 in the yaw link frame.
    mount_xyz: tuple[float, float, float]
    mount_quat_wxyz: tuple[float, float, float, float]
    mesh_dir: Path
    source: str

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(joint.name for joint in self.joints)

    @property
    def lower(self) -> np.ndarray:
        return np.asarray([joint.lower for joint in self.joints], dtype=np.float64)

    @property
    def upper(self) -> np.ndarray:
        return np.asarray([joint.upper for joint in self.joints], dtype=np.float64)

    @property
    def effort(self) -> np.ndarray:
        return np.asarray([joint.effort for joint in self.joints], dtype=np.float64)

    @property
    def mass(self) -> float:
        return float(sum(link.mass for link in self.links))


H2_RIGHT_WRIST = H2WristModel(
    side="right",
    joints=(
        # The roll joint frame is the forearm stub frame itself.
        H2WristJoint("right_wrist_roll_joint", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -2.618, 2.618, 60.0, 18.7),
        H2WristJoint(
            "right_wrist_pitch_joint", (0.037994, -0.031144, 0.00045104), (0.0, 1.0, 0.0), -0.576, 0.576, 10.0, 37.7
        ),
        H2WristJoint(
            "right_wrist_yaw_joint", (0.069283, 0.031045, -0.0006247), (0.0, 0.0, 1.0), -1.22, 1.22, 10.0, 37.7
        ),
    ),
    links=(
        H2WristLink(
            "right_wrist_roll_link",
            0.77426501,
            (0.03591366, 0.00155865, 0.00014187),
            (0.00065477, 0.00063944, 0.00071586, -1.231e-05, 5.5e-07, 2.62e-06),
            "right_wrist_roll_link.stl",
            True,
        ),
        H2WristLink(
            "right_wrist_pitch_link",
            0.61583659,
            (0.06511306, 0.03175232, 0.00231986),
            (0.00040172, 0.0004185, 0.00041927, 9.63e-06, 4e-06, 9.4e-07),
            "right_wrist_pitch_link.stl",
            True,
        ),
        H2WristLink(
            "right_wrist_yaw_link",
            0.19722487,
            (0.02744548, -0.00000876, 0.00236406),
            (0.00021241, 0.00025742, 0.00016802, 0.00000006, 0.00000721, -0.00000019),
            "right_wrist_yaw_link.stl",
            True,
        ),
    ),
    mount_xyz=(0.0943, 0.01365, 0.0230),
    mount_quat_wxyz=(0.5, -0.5, -0.5, -0.5),
    mesh_dir=H2_WRIST_MESH_DIR,
    source="origin/robosuite a77d28a assets/h2_description/H2.urdf lines 855-935",
)

# The left chain mirrors the right one across the H2 sagittal (x-z) plane: same
# axes and limits, y offsets negated. The left Dex5 mirrors the right Dex5 across
# its own x-y plane (palm normal -z), so the same mount rotation sends the left
# fingers along the forearm, the thumb up and the palm medially (-y). The left
# yaw-link flange sits 3.3 mm further out (x = 0.0578) than the right one, as
# H2's own left_hand_joint does.
H2_LEFT_WRIST = H2WristModel(
    side="left",
    joints=(
        H2WristJoint("left_wrist_roll_joint", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -2.618, 2.618, 60.0, 18.7),
        H2WristJoint(
            "left_wrist_pitch_joint", (0.037994, 0.031144, 0.00045104), (0.0, 1.0, 0.0), -0.576, 0.576, 10.0, 37.7
        ),
        H2WristJoint(
            "left_wrist_yaw_joint", (0.069283, -0.031045, -0.0006247), (0.0, 0.0, 1.0), -1.22, 1.22, 10.0, 37.7
        ),
    ),
    links=(
        H2WristLink(
            "left_wrist_roll_link",
            0.77425984,
            (0.03591503, -0.00154506, 0.00012879),
            (0.00065434, 0.00063941, 0.00071548, 1.222e-05, 5.9e-07, -2.24e-06),
            "left_wrist_roll_link.stl",
            True,
        ),
        H2WristLink(
            "left_wrist_pitch_link",
            0.61525753,
            (0.06510927, -0.03176065, 0.00235463),
            (0.00040102, 0.00041766, 0.000419, -9.65e-06, 3.88e-06, -9.3e-07),
            "left_wrist_pitch_link.stl",
            True,
        ),
        H2WristLink(
            "left_wrist_yaw_link",
            0.19722487,
            (0.02744548, -0.00000876, 0.00236406),
            (0.00021241, 0.0002574, 0.00016801, -0.00000006, 0.00000719, 0.00000020),
            "left_wrist_yaw_link.stl",
            True,
        ),
    ),
    mount_xyz=(0.0976, -0.01365, 0.02285),
    mount_quat_wxyz=(0.5, -0.5, -0.5, -0.5),
    mesh_dir=H2_LEFT_WRIST_MESH_DIR,
    source="origin/robosuite a77d28a assets/h2_description/H2.urdf lines 641-746",
)

H2_WRISTS = {"right": H2_RIGHT_WRIST, "left": H2_LEFT_WRIST}


def h2_wrist_model(side: str) -> H2WristModel:
    """The H2 wrist for a Dex5 hand side ('right' or 'left')."""
    try:
        return H2_WRISTS[side]
    except KeyError as exc:
        raise ValueError(f"side must be 'right' or 'left', got {side!r}") from exc


# --------------------------------------------------------------------------- #
# Rotation helpers
# --------------------------------------------------------------------------- #


def quat_wxyz_to_matrix(quaternion: Sequence[float]) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat_wxyz(rotation: np.ndarray) -> np.ndarray:
    """Unit quaternion (w >= 0) of a rotation matrix (Shepperd's method)."""
    m = np.asarray(rotation, dtype=np.float64)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return -q if q[0] < 0.0 else q


def rotation_log(rotation: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle, angle in [0, pi]) of a rotation matrix."""
    w, x, y, z = matrix_to_quat_wxyz(rotation)
    vector = np.array([x, y, z])
    sine = float(np.linalg.norm(vector))
    if sine < 1e-12:
        return 2.0 * vector
    return vector * (2.0 * math.atan2(sine, w) / sine)


def rotation_angle(rotation: np.ndarray) -> float:
    return float(np.linalg.norm(rotation_log(rotation)))


def rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def project_to_rotation(matrix: np.ndarray) -> np.ndarray:
    """Closest rotation matrix (in Frobenius norm) to a 3x3 matrix."""
    u, _, vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    d = np.sign(np.linalg.det(u @ vt)) or 1.0
    return u @ np.diag([1.0, 1.0, d]) @ vt


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


# --------------------------------------------------------------------------- #
# Kinematics and inverse kinematics
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class WristSolution:
    # Joint angles within limits (roll, pitch, yaw), radians.
    q: np.ndarray
    # Exact XYZ Euler angles of the target before any limit is applied.
    unclamped_q: np.ndarray
    # Angle of the rotation left between the reached and the target rotation.
    error_rad: float
    # True when the target lies outside the joint limits.
    clamped: bool


class H2WristKinematics:
    def __init__(self, model: H2WristModel = H2_RIGHT_WRIST) -> None:
        self.model = model
        self.mount_rotation = quat_wxyz_to_matrix(model.mount_quat_wxyz)
        self.mount_translation = np.asarray(model.mount_xyz, dtype=np.float64)
        self.origins = [np.asarray(joint.origin_xyz, dtype=np.float64) for joint in model.joints]
        self.lower = model.lower
        self.upper = model.upper
        axes = [tuple(joint.axis) for joint in model.joints]
        if axes != [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]:
            raise ValueError(f"H2WristKinematics expects an x-y-z joint chain, got axes {axes}")

    # -- forward kinematics ------------------------------------------------- #

    def joint_rotation(self, q: Sequence[float]) -> np.ndarray:
        """W(q) = Rx(roll) Ry(pitch) Rz(yaw): yaw-link rotation in the stub frame."""
        roll, pitch, yaw = (float(value) for value in q)
        return rot_x(roll) @ rot_y(pitch) @ rot_z(yaw)

    def hand_transform(self, q: Sequence[float]) -> np.ndarray:
        """4x4 pose of the Dex5 base in the forearm stub frame."""
        roll, pitch, yaw = (float(value) for value in q)
        r_roll = rot_x(roll)
        r_pitch = r_roll @ rot_y(pitch)
        r_yaw = r_pitch @ rot_z(yaw)
        transform = np.eye(4)
        transform[:3, :3] = r_yaw @ self.mount_rotation
        transform[:3, 3] = (
            self.origins[0] + r_roll @ self.origins[1] + r_pitch @ self.origins[2] + r_yaw @ self.mount_translation
        )
        return transform

    def forearm_pose_for_hand(
        self,
        hand_position: Sequence[float],
        hand_quaternion: Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stub pose (position, WXYZ quaternion) that puts the Dex5 base at the
        given pose when all wrist angles are zero."""
        hand_rotation = quat_wxyz_to_matrix(hand_quaternion)
        stub_rotation = hand_rotation @ self.mount_rotation.T
        offset = self.hand_transform((0.0, 0.0, 0.0))[:3, 3]
        stub_position = np.asarray(hand_position, dtype=np.float64) - stub_rotation @ offset
        return stub_position, matrix_to_quat_wxyz(stub_rotation)

    def body_jacobian(self, q: Sequence[float]) -> np.ndarray:
        """Maps joint rates to the angular velocity of W(q) in its own frame."""
        roll, pitch, yaw = (float(value) for value in q)
        r_z = rot_z(yaw)
        r_y = rot_y(pitch)
        return np.column_stack(
            [
                r_z.T @ r_y.T @ np.array([1.0, 0.0, 0.0]),
                r_z.T @ np.array([0.0, 1.0, 0.0]),
                np.array([0.0, 0.0, 1.0]),
            ]
        )

    # -- inverse kinematics ------------------------------------------------- #

    def target_from_base_rotation(self, base_rotation: np.ndarray, reference_rotation: np.ndarray) -> np.ndarray:
        """W* for a Dex5 base rotation relative to the reference one (both in the
        same, arbitrary human frame)."""
        delta = np.asarray(reference_rotation, dtype=np.float64).T @ np.asarray(base_rotation, dtype=np.float64)
        return self.mount_rotation @ delta @ self.mount_rotation.T

    @staticmethod
    def euler_xyz(rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Both XYZ Euler solutions (roll, pitch, yaw) of R = Rx Ry Rz."""
        r = np.asarray(rotation, dtype=np.float64)
        pitch = math.asin(float(np.clip(r[0, 2], -1.0, 1.0)))
        if math.cos(pitch) < 1e-9:
            # Gimbal lock: only roll + yaw (or roll - yaw) is defined.
            roll = math.atan2(r[2, 1], r[1, 1])
            primary = np.array([roll, pitch, 0.0])
            return primary, primary.copy()
        roll = math.atan2(-r[1, 2], r[2, 2])
        yaw = math.atan2(-r[0, 1], r[0, 0])
        primary = np.array([roll, pitch, yaw])
        alternate = np.array([_wrap_angle(roll + math.pi), _wrap_angle(math.pi - pitch), _wrap_angle(yaw + math.pi)])
        return primary, alternate

    def orientation_error(self, q: Sequence[float], target: np.ndarray) -> float:
        return rotation_angle(self.joint_rotation(q).T @ target)

    def _refine(self, q: np.ndarray, target: np.ndarray, iterations: int = 30) -> np.ndarray:
        """Box-constrained Gauss-Newton on the rotation error log(W(q)^T W*)."""
        q = np.clip(q, self.lower, self.upper)
        for _ in range(iterations):
            error = rotation_log(self.joint_rotation(q).T @ target)
            if np.linalg.norm(error) < 1e-14:
                break
            jacobian = self.body_jacobian(q)
            free = np.ones(3, dtype=bool)
            step = np.zeros(3)
            for _ in range(3):
                if not free.any():
                    break
                sub = jacobian[:, free]
                step[:] = 0.0
                step[free] = np.linalg.solve(sub.T @ sub + 1e-12 * np.eye(int(free.sum())), sub.T @ error)
                pushing_out = ((q <= self.lower + 1e-12) & (step < 0.0)) | ((q >= self.upper - 1e-12) & (step > 0.0))
                if not np.any(pushing_out & free):
                    break
                free &= ~pushing_out
            candidate = np.clip(q + step, self.lower, self.upper)
            if self.orientation_error(candidate, target) > self.orientation_error(q, target) - 1e-15:
                # Halve the step once before giving up: the linearisation can
                # overshoot far from the solution.
                candidate = np.clip(q + 0.5 * step, self.lower, self.upper)
                if self.orientation_error(candidate, target) >= self.orientation_error(q, target):
                    break
            if np.linalg.norm(candidate - q) < 1e-15:
                break
            q = candidate
        return q

    def solve(self, target: np.ndarray, *, initial: Sequence[float] | None = None) -> WristSolution:
        """Wrist angles whose rotation W(q) is closest to ``target``."""
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (3, 3) or not np.all(np.isfinite(target)):
            raise ValueError(f"Wrist target must be a finite 3x3 rotation, got shape {target.shape}")
        primary, alternate = self.euler_xyz(target)
        if np.all(primary >= self.lower) and np.all(primary <= self.upper):
            return WristSolution(q=primary, unclamped_q=primary.copy(), error_rad=0.0, clamped=False)
        candidates = [primary, alternate]
        if initial is not None:
            candidates.append(np.asarray(initial, dtype=np.float64))
        best_q: np.ndarray | None = None
        best_error = math.inf
        reference = np.zeros(3) if initial is None else np.asarray(initial, dtype=np.float64)
        for start in candidates:
            refined = self._refine(np.asarray(start, dtype=np.float64), target)
            error = self.orientation_error(refined, target)
            if error < best_error - 1e-9 or (
                abs(error - best_error) <= 1e-9
                and best_q is not None
                and np.linalg.norm(refined - reference) < np.linalg.norm(best_q - reference)
            ):
                best_q, best_error = refined, error
        assert best_q is not None
        return WristSolution(q=best_q, unclamped_q=primary, error_rad=float(best_error), clamped=True)


# --------------------------------------------------------------------------- #
# Sequences: free forearm + wrist
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class WristDecomposition:
    # (T, 3) wrist angles (roll, pitch, yaw), within the joint limits.
    q_wrist: np.ndarray
    # (T, 4, 4) forearm stub poses in the hand poses' frame.
    forearm_poses: np.ndarray
    # (T,) True where a wrist joint is at its limit (within 1 mrad).
    at_limit: np.ndarray


def wrist_rotations(q, xp=None):
    """W(q) = Rx(roll) Ry(pitch) Rz(yaw) for (..., 3) angles; torch tensors in, torch out."""
    import torch

    roll, pitch, yaw = q[..., 0], q[..., 1], q[..., 2]
    one, zero = torch.ones_like(roll), torch.zeros_like(roll)

    def stack(rows):
        return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)

    c, s = torch.cos(roll), torch.sin(roll)
    rx = stack([[one, zero, zero], [zero, c, -s], [zero, s, c]])
    c, s = torch.cos(pitch), torch.sin(pitch)
    ry = stack([[c, zero, s], [zero, one, zero], [-s, zero, c]])
    c, s = torch.cos(yaw), torch.sin(yaw)
    rz = stack([[c, -s, zero], [s, c, zero], [zero, zero, one]])
    return rx @ ry @ rz


def _decomposition_loss(shared, q, half_range, smooth: float, smooth_acceleration: float, centre: float):
    forearm = shared @ wrist_rotations(q).transpose(-1, -2)
    velocity = forearm[1:] - forearm[:-1]
    acceleration = velocity[1:] - velocity[:-1]
    return (
        smooth * (velocity**2).sum()
        + smooth_acceleration * (acceleration**2).sum()
        + centre * ((q / half_range) ** 2).sum()
    ) / len(q)


def decomposition_cost(
    hand_poses: np.ndarray,
    q_wrist: np.ndarray,
    side: str = "right",
    *,
    smooth: float = 1.0,
    smooth_acceleration: float = 4.0,
    centre: float = 0.002,
) -> float:
    """The cost ``decompose_hand_poses`` minimises, for given wrist angles."""
    import torch

    kinematics = H2WristKinematics(h2_wrist_model(side))
    poses = np.asarray(hand_poses, dtype=np.float64)
    shared = torch.as_tensor(poses[:, :3, :3] @ kinematics.mount_rotation.T)
    half_range = torch.as_tensor(0.5 * (kinematics.upper - kinematics.lower))
    q = torch.as_tensor(np.asarray(q_wrist, dtype=np.float64))
    return float(_decomposition_loss(shared, q, half_range, smooth, smooth_acceleration, centre))


def decompose_hand_poses(
    hand_poses: np.ndarray,
    side: str = "right",
    *,
    smooth: float = 1.0,
    smooth_acceleration: float = 4.0,
    centre: float = 0.002,
    iterations: int = 1000,
) -> WristDecomposition:
    """Forearm poses and wrist angles that put the Dex5 base exactly at ``hand_poses``.

    ``hand_poses`` is (T, 4, 4), e.g. ``robot_base_pose`` of the retargeter.
    The cost is the forearm's frame-to-frame change and change of change
    (|dF|^2, |d^2F|^2) plus ``centre`` times the wrist angles squared, as a
    fraction of each joint's half range. The wrist angles are
    ``mid + half_range * tanh(u)``, so they never leave the joint limits, and
    ``u`` is solved with L-BFGS (the frames are coupled through the forearm's
    smoothness, which first-order steps resolve only slowly).
    """
    import torch

    kinematics = H2WristKinematics(h2_wrist_model(side))
    poses = np.asarray(hand_poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or not np.all(np.isfinite(poses)):
        raise ValueError(f"hand_poses must be finite with shape (T, 4, 4), got {poses.shape}")
    frames = len(poses)
    # F W(q) = R_hand R_m^T: the rotation the forearm and the wrist share.
    shared = torch.as_tensor(poses[:, :3, :3] @ kinematics.mount_rotation.T)
    lower = torch.as_tensor(kinematics.lower)
    upper = torch.as_tensor(kinematics.upper)
    middle = 0.5 * (upper + lower)
    half_range = 0.5 * (upper - lower)
    u = torch.zeros(frames, 3, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [u],
        lr=1.0,
        max_iter=iterations,
        history_size=50,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12,
        tolerance_change=1e-15,
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        q = middle + half_range * torch.tanh(u)
        loss = _decomposition_loss(shared, q, half_range, smooth, smooth_acceleration, centre)
        loss.backward()
        return loss

    optimizer.step(closure)
    q_wrist = (middle + half_range * torch.tanh(u)).detach().numpy().copy()
    forearm_poses = np.tile(np.eye(4), (frames, 1, 1))
    for frame in range(frames):
        hand = kinematics.hand_transform(q_wrist[frame])
        rotation = poses[frame, :3, :3] @ hand[:3, :3].T
        forearm_poses[frame, :3, :3] = rotation
        forearm_poses[frame, :3, 3] = poses[frame, :3, 3] - rotation @ hand[:3, 3]
    at_limit = np.any((q_wrist <= kinematics.lower + 1e-3) | (q_wrist >= kinematics.upper - 1e-3), axis=1)
    return WristDecomposition(q_wrist=q_wrist, forearm_poses=forearm_poses, at_limit=at_limit)


def summarize_decomposition(result: WristDecomposition, fps: float = 30.0) -> dict[str, object]:
    q = np.degrees(result.q_wrist)
    rotations = result.forearm_poses[:, :3, :3]
    turns = [rotation_angle(first.T @ second) for first, second in zip(rotations[:-1], rotations[1:])]
    speed = np.degrees(np.asarray(turns)) * fps if turns else np.zeros(1)
    return {
        "wrist_at_limit_frames": int(result.at_limit.sum()),
        "q_wrist_deg_min": [float(value) for value in q.min(axis=0)],
        "q_wrist_deg_max": [float(value) for value in q.max(axis=0)],
        "forearm_turn_deg_per_s_median": float(np.median(speed)),
        "forearm_turn_deg_per_s_p99": float(np.percentile(speed, 99)),
    }
