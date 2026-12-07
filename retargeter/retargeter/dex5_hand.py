"""Unitree Dex5-1P hand kinematics, batched over frames, and its 21 hand keypoints.

The URDFs are ``assets/robots/Dex5-1P/{R,L}/Dex5-URDF-{R,L}.urdf``. Frames:
the root link ``base_link00`` has the fingers along +y, the thumb chain along
+x and the palm normal along +z (right hand; the left hand mirrors it).

Joints: 20 revolute joints, 16 of them commanded (``q_ref`` order below). The
last joint of each finger (``Pitch_x4``) is passive and follows the joint
before it at ``PASSIVE_RATIO`` (the ratio of their upper limits, so both reach
their limit together).

Keypoints: ``Dex5Hand.keypoints`` returns, for each frame, the robot points
that stand for the 21 ARCTIC/OpenPose hand keypoints:

    0 wrist   thumb 1 CMC 2 MCP 3 IP 4 tip   index 5 MCP 6 PIP 7 DIP 8 tip
    middle 9-12   ring 13-16   little 17-20

Joint keypoints are joint origins (on the joint axis, in the middle of the
finger); fingertips are the centre of the end cap of the last link, read from
its STL mesh; the wrist is ``wrist_distance`` behind the centre of the knuckle
row, along the fingers' direction (the robot has no wrist joint of its own).

Limits: position, velocity and effort limits come from the URDF, which is the
Unitree release (``unitree_ros/robots/dexterous_hand_description/dex5_1``,
byte-identical). The right URDF leaves some of them at 0 (``velocity`` of
Roll_41R and Roll_51R, ``effort`` of every finger joint); the mirrored left
URDF gives them (0.76794 rad/s, 0.93 N m), so a missing value is taken from
the same joint of the other hand.

Fingers: the four fingers are 16.4 mm wide across the spread direction
(``finger_radius`` is half of that, measured from the link meshes) on
knuckles 22 mm apart. ``finger_samples`` gives points along each finger's
centre line for a clearance check; ``self_overlap`` checks the link meshes.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINGERS = ("thumb", "index", "middle", "ring", "little")
SIDES = ("right", "left")
# Commanded joints in q_ref order, by URDF joint number.
COMMAND_JOINT_IDS = ("11", "12", "13", "14", "21", "22", "23", "31", "32", "33", "41", "42", "43", "51", "52", "53")
# Passive distal joint -> the joint it follows.
PASSIVE_JOINT_IDS = {"24": "23", "34": "33", "44": "43", "54": "53"}
PASSIVE_RATIO = 0.83
# Link whose origin is each keypoint (the tips get the mesh end point instead).
KEYPOINT_LINK_IDS = (
    None,  # wrist
    "12", "13", "14", "14",  # thumb CMC, MCP, IP, tip
    "22", "23", "24", "24",  # index MCP, PIP, DIP, tip
    "32", "33", "34", "34",
    "42", "43", "44", "44",
    "52", "53", "54", "54",
)
TIP_KEYPOINTS = (4, 8, 12, 16, 20)
KEYPOINT_COUNT = 21
# Bones of the 21-keypoint skeleton, for drawing.
BONES = tuple(
    (chain[index], chain[index + 1])
    for chain in ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
    for index in range(4)
)


def default_urdf(side: str) -> Path:
    letter = "R" if side == "right" else "L"
    return PROJECT_ROOT / "assets" / "robots" / "Dex5-1P" / letter / f"Dex5-URDF-{letter}.urdf"


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str
    child: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float
    velocity: float
    effort: float


def _joint_id(name: str) -> str:
    """URDF joint number ("Pitch_23R" -> "23")."""
    return name.rsplit("_", 1)[1][:-1]


def _urdf_limits(path: Path) -> dict[str, tuple[float, float]]:
    """Joint number -> (velocity, effort) of a Dex5 URDF."""
    limits = {}
    for element in ET.parse(path).getroot().findall("joint"):
        limit = element.find("limit")
        if limit is not None:
            limits[_joint_id(element.attrib["name"])] = (
                float(limit.attrib.get("velocity", "0")),
                float(limit.attrib.get("effort", "0")),
            )
    return limits


def _vector(element: ET.Element | None, attribute: str, default: tuple[float, float, float]) -> np.ndarray:
    text = element.attrib.get(attribute) if element is not None else None
    return np.asarray([float(value) for value in text.split()] if text else default, dtype=np.float64)


def rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = rpy
    rx = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])
    ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
    rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    return rz @ ry @ rx


def read_binary_stl(path: Path) -> np.ndarray:
    """Vertices (N, 3) of a binary STL file."""
    raw = Path(path).read_bytes()
    count = int(np.frombuffer(raw, dtype="<u4", count=1, offset=80)[0])
    if len(raw) != 84 + 50 * count or count == 0:
        raise ValueError(f"Not a binary STL file: {path}")
    record = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    return np.frombuffer(raw, dtype=record, count=count, offset=84)["vertices"].reshape(-1, 3).astype(np.float64)


def _tip_point(vertices: np.ndarray, band: float = 0.003) -> np.ndarray:
    """Centre of the end cap of a finger link (link frame): the last ``band`` metres along it."""
    direction = vertices[np.argmax(np.linalg.norm(vertices, axis=1))]
    direction = direction / np.linalg.norm(direction)
    projection = vertices @ direction
    return vertices[projection >= projection.max() - band].mean(axis=0)


class Dex5Hand:
    """One Dex5 hand: ``Dex5Hand("right")``, or ``Dex5Hand(urdf_path=...)`` (side read from the URDF)."""

    def __init__(self, side: str | None = None, urdf_path: Path | None = None) -> None:
        if side is None and urdf_path is None:
            raise ValueError("Give the side or a URDF path")
        self.urdf_path = Path(urdf_path) if urdf_path is not None else default_urdf(side)
        root = ET.parse(self.urdf_path).getroot()
        self.robot_name = root.attrib.get("name", self.urdf_path.stem)
        if side is None:
            side = "left" if self.robot_name.endswith("L") or self.urdf_path.stem.endswith("L") else "right"
        if side not in SIDES:
            raise ValueError(f"side must be 'right' or 'left', got {side!r}")
        self.side = side
        self.suffix = "R" if side == "right" else "L"
        joints = []
        for element in root.findall("joint"):
            if element.attrib.get("type") == "fixed":
                continue
            limit = element.find("limit")
            joints.append(
                Joint(
                    name=element.attrib["name"],
                    parent=element.find("parent").attrib["link"],
                    child=element.find("child").attrib["link"],
                    xyz=_vector(element.find("origin"), "xyz", (0.0, 0.0, 0.0)),
                    rpy=_vector(element.find("origin"), "rpy", (0.0, 0.0, 0.0)),
                    axis=_vector(element.find("axis"), "xyz", (0.0, 0.0, 1.0)),
                    lower=float(limit.attrib.get("lower", "-inf")) if limit is not None else -math.inf,
                    upper=float(limit.attrib.get("upper", "inf")) if limit is not None else math.inf,
                    velocity=float(limit.attrib.get("velocity", "0")) if limit is not None else 0.0,
                    effort=float(limit.attrib.get("effort", "0")) if limit is not None else 0.0,
                )
            )
        children = {joint.child for joint in joints}
        roots = [link.attrib["name"] for link in root.findall("link") if link.attrib["name"] not in children]
        if len(roots) != 1:
            raise ValueError(f"Expected one root link in {self.urdf_path}, got {roots}")
        self.root_link = roots[0]
        # Parents before children, otherwise in URDF order.
        ordered, known = [], {self.root_link}
        while len(ordered) < len(joints):
            added = 0
            for joint in joints:
                if joint.parent in known and joint not in ordered:
                    ordered.append(joint)
                    known.add(joint.child)
                    added += 1
            if not added:
                raise ValueError(f"Joint tree of {self.urdf_path} is not connected")
        self.joints = ordered
        self.joint_names = [joint.name for joint in ordered]
        index_by_id = {_joint_id(name): index for index, name in enumerate(self.joint_names)}
        self.command_indices = [index_by_id[joint_id] for joint_id in COMMAND_JOINT_IDS]
        self.command_joint_names = [self.joint_names[index] for index in self.command_indices]
        self.passive_pairs = [(index_by_id[passive], index_by_id[active]) for passive, active in PASSIVE_JOINT_IDS.items()]
        self.lower = np.asarray([joint.lower for joint in ordered])
        self.upper = np.asarray([joint.upper for joint in ordered])
        self.command_lower = self.lower[self.command_indices]
        self.command_upper = self.upper[self.command_indices]
        # Velocity (rad/s) and effort (N m) limits; a 0 in this URDF is taken from the other hand's.
        other = None
        velocity, effort = [], []
        for joint in ordered:
            joint_velocity, joint_effort = joint.velocity, joint.effort
            if joint_velocity <= 0 or joint_effort <= 0:
                if other is None:
                    other = _urdf_limits(default_urdf("left" if side == "right" else "right"))
                other_velocity, other_effort = other[_joint_id(joint.name)]
                joint_velocity = joint_velocity if joint_velocity > 0 else other_velocity
                joint_effort = joint_effort if joint_effort > 0 else other_effort
            velocity.append(joint_velocity)
            effort.append(joint_effort)
        self.velocity = np.asarray(velocity)
        self.effort = np.asarray(effort)
        self.command_velocity = self.velocity[self.command_indices]

        # Meshes (for drawing) and fingertip points.
        self.link_meshes: dict[str, Path] = {}
        for link in root.findall("link"):
            mesh = link.find("visual/geometry/mesh")
            if mesh is not None and mesh.attrib.get("filename"):
                self.link_meshes[link.attrib["name"]] = self.urdf_path.parent / mesh.attrib["filename"]
        self.tip_link_names = {
            finger: f"Link_{tip}{self.suffix}" for finger, tip in zip(FINGERS, ("14", "24", "34", "44", "54"))
        }
        self.tip_offsets = {
            finger: _tip_point(read_binary_stl(self.link_meshes[link])) for finger, link in self.tip_link_names.items()
        }

        # Torch constants for forward kinematics.
        self._link_index = {self.root_link: -1}
        self._parent_index = []
        for index, joint in enumerate(ordered):
            self._parent_index.append(self._link_index[joint.parent])
            self._link_index[joint.child] = index
        self._origin_rotation = torch.as_tensor(np.stack([rpy_matrix(joint.rpy) for joint in ordered]))
        self._origin_translation = torch.as_tensor(np.stack([joint.xyz for joint in ordered]))
        axes = np.stack([joint.axis / np.linalg.norm(joint.axis) for joint in ordered])
        skew = np.zeros((len(ordered), 3, 3))
        skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = -axes[:, 2], axes[:, 1], -axes[:, 0]
        skew -= skew.transpose(0, 2, 1)
        self._skew = torch.as_tensor(skew)
        self._skew_squared = self._skew @ self._skew
        self._lower = torch.as_tensor(self.lower)
        self._upper = torch.as_tensor(self.upper)

        # Keypoints: (joint index of the link, offset in the link frame).
        self._keypoint_links = []
        offsets = []
        for keypoint, link_id in enumerate(KEYPOINT_LINK_IDS):
            if link_id is None:
                self._keypoint_links.append(-1)
                offsets.append(np.zeros(3))
                continue
            self._keypoint_links.append(self._link_index[f"Link_{link_id}{self.suffix}"])
            finger = FINGERS[(keypoint - 1) // 4]
            offsets.append(self.tip_offsets[finger] if keypoint in TIP_KEYPOINTS else np.zeros(3))
        self._keypoint_offsets = torch.as_tensor(np.stack(offsets))
        zero = self.keypoints(np.zeros(16))
        # Robot knuckle row and the palm's centre line, for the wrist keypoint.
        self.palm_centre_line = zero[[5, 9, 13, 17]].mean(axis=0)
        self.wrist_distance = 0.080
        # Half the width of the finger links across the spread direction (base x at q = 0).
        rotations, positions = self.link_poses(self.full_qpos(np.zeros(16)))
        widths = []
        for finger_id in "2345":
            for link_id in "234":
                link = f"Link_{finger_id}{link_id}{self.suffix}"
                index = self._link_index[link]
                vertices = read_binary_stl(self.link_meshes[link]) @ rotations[index].numpy().T
                widths.append(np.ptp(vertices[:, 0]))
        self.finger_radius = 0.5 * float(max(widths))

    # --- joints --------------------------------------------------------------
    def full_qpos(self, q_ref: torch.Tensor | np.ndarray) -> torch.Tensor:
        """(..., 16) commanded angles -> (..., 20) joint angles, passive joints filled in, clamped."""
        q_ref = torch.as_tensor(q_ref, dtype=torch.float64)
        qpos = torch.zeros(q_ref.shape[:-1] + (len(self.joints),), dtype=q_ref.dtype)
        qpos[..., self.command_indices] = q_ref
        for passive, active in self.passive_pairs:
            qpos[..., passive] = PASSIVE_RATIO * q_ref[..., self.command_indices.index(active)]
        return torch.minimum(torch.maximum(qpos, self._lower), self._upper)

    def full_qpos_from_q_ref(self, q_ref: torch.Tensor | np.ndarray) -> torch.Tensor:
        """(16,) commanded angles -> (20,) joint angles in ``joint_names`` order, for the simulation.

        Computed in float32, as the simulation's joint targets always were, so
        recorded physics runs reproduce exactly.
        """
        q_ref = torch.as_tensor(q_ref, dtype=torch.float32)
        if q_ref.shape != (16,):
            raise ValueError(f"Expected q_ref shape (16,), got {tuple(q_ref.shape)}")
        qpos = torch.zeros(len(self.joints), dtype=torch.float32)
        qpos[self.command_indices] = q_ref
        for passive, active in self.passive_pairs:
            qpos[passive] = PASSIVE_RATIO * qpos[active]
        lower = torch.as_tensor(self.lower, dtype=torch.float32)
        upper = torch.as_tensor(self.upper, dtype=torch.float32)
        return torch.clamp(qpos, lower, upper)

    def clamp(self, q_ref: torch.Tensor) -> torch.Tensor:
        return torch.minimum(torch.maximum(q_ref, self._lower[self.command_indices]), self._upper[self.command_indices])

    # --- forward kinematics -------------------------------------------------
    def link_poses(self, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotations (..., 20, 3, 3) and positions (..., 20, 3) of every joint's child link, base frame."""
        batch = qpos.shape[:-1]
        angle = qpos[..., None, None]
        joint_rotation = torch.eye(3, dtype=qpos.dtype) + torch.sin(angle) * self._skew + (1 - torch.cos(angle)) * self._skew_squared
        rotations, positions = [], []
        identity = torch.eye(3, dtype=qpos.dtype).expand(batch + (3, 3))
        origin = torch.zeros(batch + (3,), dtype=qpos.dtype)
        for index, parent in enumerate(self._parent_index):
            parent_rotation = identity if parent < 0 else rotations[parent]
            parent_position = origin if parent < 0 else positions[parent]
            positions.append(parent_position + parent_rotation @ self._origin_translation[index])
            rotations.append(parent_rotation @ self._origin_rotation[index] @ joint_rotation[..., index, :, :])
        return torch.stack(rotations, dim=-3), torch.stack(positions, dim=-2)

    def fingertip_positions(self, q_ref: torch.Tensor | np.ndarray) -> dict[str, torch.Tensor]:
        """Fingertip points in the base frame, by finger (torch)."""
        points = self.keypoints(torch.as_tensor(q_ref, dtype=torch.float64))
        return {finger: points[..., tip, :] for finger, tip in zip(FINGERS, TIP_KEYPOINTS)}

    def self_overlap(self, q_ref: np.ndarray, depth: float = 0.002) -> tuple[np.ndarray, float]:
        """Frames where two fingers' link meshes overlap by more than ``depth`` (MuJoCo, convex hulls).

        ``q_ref`` is (T, 16). Returns a (T,) bool array and the deepest overlap
        in metres (0 if none). Thumb, palm and links of the same finger are not
        compared: only the four fingers can be pushed through each other.
        """
        import mujoco

        if not hasattr(self, "_collision_model"):
            spec = mujoco.MjSpec()
            spec.compiler.degree = False
            for link, path in self.link_meshes.items():
                spec.add_mesh(name=link, file=str(Path(path).resolve().as_posix()))
            bodies = {self.root_link: spec.worldbody.add_body(name=self.root_link)}
            for joint in self.joints:
                quaternion = np.zeros(4)
                mujoco.mju_mat2Quat(quaternion, rpy_matrix(joint.rpy).reshape(9))
                body = bodies[joint.parent].add_body(name=joint.child, pos=list(joint.xyz), quat=list(quaternion))
                body.add_joint(name=joint.name, axis=list(joint.axis))
                if joint.child in self.link_meshes:
                    finger_link = joint.child[5] in "2345"
                    body.add_geom(
                        type=mujoco.mjtGeom.mjGEOM_MESH,
                        meshname=joint.child,
                        contype=1 if finger_link else 0,
                        conaffinity=1 if finger_link else 0,
                    )
                bodies[joint.child] = body
            model = spec.compile()
            self._collision_model = model
            self._collision_qpos = [model.joint(name).qposadr[0] for name in self.joint_names]
            self._collision_finger = [model.body(int(model.geom_bodyid[g])).name[5] for g in range(model.ngeom)]
        model = self._collision_model
        data = mujoco.MjData(model)
        q_ref = np.atleast_2d(np.asarray(q_ref, dtype=np.float64))
        overlapping = np.zeros(len(q_ref), dtype=bool)
        deepest = 0.0
        for frame, qpos in enumerate(self.full_qpos(q_ref).numpy()):
            data.qpos[self._collision_qpos] = qpos
            mujoco.mj_fwdPosition(model, data)
            for contact in data.contact[: data.ncon]:
                if self._collision_finger[contact.geom1] != self._collision_finger[contact.geom2]:
                    deepest = max(deepest, -float(contact.dist))
                    if contact.dist < -depth:
                        overlapping[frame] = True
        return overlapping, deepest

    def keypoints(self, q_ref: torch.Tensor | np.ndarray, wrist_distance: float | None = None):
        """(..., 21, 3) robot keypoints in the base frame; numpy in, numpy out."""
        as_numpy = not isinstance(q_ref, torch.Tensor)
        rotations, positions = self.link_poses(self.full_qpos(q_ref))
        links = torch.as_tensor([max(link, 0) for link in self._keypoint_links])
        points = positions[..., links, :] + (rotations[..., links, :, :] @ self._keypoint_offsets[..., None])[..., 0]
        if hasattr(self, "palm_centre_line"):
            wrist = torch.as_tensor(self.palm_centre_line).clone()
            wrist[1] -= self.wrist_distance if wrist_distance is None else wrist_distance
            points = torch.cat([wrist.expand(points.shape[:-2] + (1, 3)), points[..., 1:, :]], dim=-2)
        return points.detach().numpy() if as_numpy else points


def finger_samples(points: torch.Tensor, per_segment: int = 4) -> torch.Tensor:
    """(..., 4, S, 3) points along the centre lines of the index, middle, ring and little fingers.

    ``points`` are (..., 21, 3) keypoints; each finger's MCP -> PIP -> DIP -> tip
    polyline is sampled ``per_segment`` times per segment, tip included.
    """
    fractions = torch.arange(per_segment, dtype=points.dtype) / per_segment
    samples = []
    for base in (5, 9, 13, 17):
        chain = points[..., base : base + 4, :]
        start, end = chain[..., :-1, None, :], chain[..., 1:, None, :]
        segment = start + fractions[:, None] * (end - start)
        samples.append(torch.cat([segment.flatten(-3, -2), chain[..., -1:, :]], dim=-2))
    return torch.stack(samples, dim=-3)
