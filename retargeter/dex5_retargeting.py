"""MANO -> Unitree Dex5 retargeting.

Pipeline
--------
1. ``extract_human_hand_state_from_mano_vertices`` reads five fingertip points
   and five rigid palm landmarks (thumb base + four knuckles) from the 778 MANO
   vertices. Nothing here depends on where the hand is or how it is rotated.
2. ``Dex5Retargeter`` fits a similarity transform (rotation, translation,
   uniform scale) that maps the human palm landmarks onto the matching Dex5
   joints (thumb base + four finger base joints). This is what removes the
   wrist pose and the hand-size difference. Because the palm is rigid, the fit
   does not depend on how the fingers are bent.
3. The fingertips are mapped through that transform into the Dex5 base frame
   and a bounded optimiser finds the 16 commanded joint angles whose forward
   kinematics reaches them.

Frames
------
Everything on the robot side is expressed in the URDF root link
(``base_link00``): fingers point along +y, the index finger is on the +x side,
and the palm faces +z on the right hand (-z on the left hand).
"""

from __future__ import annotations

import argparse
import math
import re
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
MANO_TIP_VERTEX_IDS = {
    "thumb": 745,
    "index": 317,
    "middle": 445,
    "ring": 556,
    "little": 673,
}
# Vertex groups whose mean tracks the thumb base (CMC) and the four knuckles
# (MCP). They were selected against the MANO model so that they move with the
# palm, not with the fingers: about 1 mm of jitter over random poses and shapes.
MANO_PALM_LANDMARK_VERTEX_IDS = {
    "thumb": (113, 233, 265),
    "index": (150, 259),
    "middle": (270, 288),
    "ring": (76, 160),
    "little": (162, 278),
}
# One vertex on the palm side and one on the back of the hand. Only used to
# tell a left hand from a right hand.
MANO_PALMAR_VERTEX_ID = 159
MANO_DORSAL_VERTEX_ID = 17
# Flat list of every palm landmark vertex (kept for visualisation code).
MANO_PALM_VERTEX_IDS = tuple(
    vertex_id for name in FINGER_NAMES for vertex_id in MANO_PALM_LANDMARK_VERTEX_IDS[name]
)

DEX5_COMMAND_JOINT_IDS = {
    "thumb": ("11", "12", "13", "14"),
    "index": ("21", "22", "23"),
    "middle": ("31", "32", "33"),
    "ring": ("41", "42", "43"),
    "little": ("51", "52", "53"),
}
DEX5_TIP_LINK_IDS = {
    "thumb": "14",
    "index": "24",
    "middle": "34",
    "ring": "44",
    "little": "54",
}
# First link of every finger. Its joint origin is fixed in the base frame and
# is the robot counterpart of MANO_PALM_LANDMARK_VERTEX_IDS.
DEX5_BASE_LINK_IDS = {
    "thumb": "11",
    "index": "21",
    "middle": "31",
    "ring": "41",
    "little": "51",
}
# Passive last finger joint follows the joint before it. 0.83 is the ratio of
# their URDF upper limits (1.396 / 1.684), so both reach their limit together.
DEX5_PASSIVE_DIP_RATIO = 0.83
# Fingertip point in the tip-link frame, used only when the link mesh cannot be
# read. Measured from the Dex5-1P STL files (metres).
DEX5_FALLBACK_TIP_OFFSETS = {
    "thumb": (0.0570, 0.0023, 0.0),
    "index": (0.0271, -0.0071, 0.0),
    "middle": (0.0271, -0.0071, 0.0),
    "ring": (0.0271, -0.0071, 0.0),
    "little": (0.0271, -0.0071, 0.0),
}

# Fingertip errors are optimised in centimetres so that a 1 cm miss costs about
# 1.0 and the joint regulariser (radians^2 * smooth_weight) only breaks ties.
_LOSS_LENGTH_UNIT = 0.01


@dataclass(frozen=True)
class HumanHandState:
    """Human hand landmarks, all expressed in one common (world) frame.

    ``palm_landmarks`` holds the thumb base and the four knuckles keyed by
    finger name. When present, the retargeter derives rotation, translation and
    scale from them and ``palm_pose`` is informational (its translation is the
    landmark centroid).

    When ``palm_landmarks`` is ``None`` the state is taken as already aligned:
    ``palm_pose`` must then be the pose of the Dex5 base frame in the world
    frame, and targets are ``scale * R_palm^T (fingertip - p_palm)``.
    """

    palm_pose: np.ndarray
    fingertips: dict[str, np.ndarray]
    palm_landmarks: dict[str, np.ndarray] | None = None
    side: str | None = None


@dataclass(frozen=True)
class RetargetingResult:
    q_ref: np.ndarray
    full_qpos: np.ndarray
    # Mean squared fingertip error in m^2 (kept for existing callers).
    loss: float
    # Both fingertip dictionaries are in the Dex5 base frame, in metres.
    robot_fingertips: dict[str, np.ndarray]
    target_fingertips: dict[str, np.ndarray]
    # Per-finger distance between robot and target fingertip, in metres.
    tip_errors: dict[str, float] | None = None
    # Human-to-robot size ratio that was applied to the fingertip targets.
    scale: float = 1.0
    # 4x4 matrix M with p_robot_base = M @ [p_human_world, 1]. It includes the
    # scale, so it maps any human point (for example the whole MANO mesh) into
    # the Dex5 base frame for overlay checks.
    human_to_robot: np.ndarray | None = None
    # Residual of the palm landmark fit in metres (nan when no fit was done).
    alignment_rmse: float = float("nan")
    # Rigid 4x4 pose of the Dex5 base link in the human/world frame that puts
    # the robot palm on top of the human palm.
    robot_base_pose: np.ndarray | None = None


@dataclass(frozen=True)
class JointSpec:
    name: str
    parent: str
    child: str
    origin_xyz: tuple[float, float, float]
    origin_rpy: tuple[float, float, float]
    axis: tuple[float, float, float]
    lower: float
    upper: float


def load_mano_obj_vertices(path: str | Path) -> np.ndarray:
    vertices: list[list[float]] = []
    with Path(path).open("r", encoding="utf-8", errors="ignore") as obj_file:
        for line in obj_file:
            if line.startswith("v "):
                parts = line.strip().split()
                if len(parts) >= 4:
                    vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if not vertices:
        raise ValueError(f"No vertices found in MANO OBJ: {path}")
    return np.asarray(vertices, dtype=np.float32)


def detect_mano_side(vertices: np.ndarray) -> str:
    """Return ``"right"`` or ``"left"`` from the chirality of the palm."""
    landmarks = _palm_landmarks_from_vertices(vertices)
    across = landmarks["index"] - landmarks["little"]
    along = landmarks["middle"] - landmarks["thumb"]
    palm_normal = vertices[MANO_PALMAR_VERTEX_ID] - vertices[MANO_DORSAL_VERTEX_ID]
    return "right" if float(np.dot(np.cross(across, along), palm_normal)) > 0.0 else "left"


def _palm_landmarks_from_vertices(vertices: np.ndarray) -> dict[str, np.ndarray]:
    return {
        name: vertices[list(vertex_ids)].mean(axis=0)
        for name, vertex_ids in MANO_PALM_LANDMARK_VERTEX_IDS.items()
    }


def extract_human_hand_state_from_mano_vertices(vertices: np.ndarray) -> HumanHandState:
    vertices = np.asarray(vertices, dtype=np.float32)
    max_vertex_id = max(
        max(MANO_TIP_VERTEX_IDS.values()),
        max(MANO_PALM_VERTEX_IDS),
        MANO_PALMAR_VERTEX_ID,
        MANO_DORSAL_VERTEX_ID,
    )
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) <= max_vertex_id:
        raise ValueError(
            "Expected MANO vertices with shape (N, 3) and enough vertices for the configured landmark indices."
        )
    if not np.all(np.isfinite(vertices)):
        raise ValueError("MANO vertices must be finite")

    palm_landmarks = _palm_landmarks_from_vertices(vertices)
    fingertips = {name: vertices[index].copy() for name, index in MANO_TIP_VERTEX_IDS.items()}
    palm_pose = np.eye(4, dtype=np.float32)
    palm_pose[:3, 3] = np.stack([palm_landmarks[name] for name in FINGER_NAMES]).mean(axis=0)
    return HumanHandState(
        palm_pose=palm_pose,
        fingertips=fingertips,
        palm_landmarks=palm_landmarks,
        side=detect_mano_side(vertices),
    )


def fit_similarity(
    source: np.ndarray,
    target: np.ndarray,
    *,
    scale: float | None = None,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Least-squares ``target ~= scale * rotation @ source + translation``.

    Returns ``(scale, rotation, translation, rmse)``. ``rotation`` is always a
    proper rotation (no mirroring). Pass ``scale`` to keep it fixed.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        raise ValueError(f"Expected matching (N>=3, 3) point sets, got {source.shape} and {target.shape}")
    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    source_centered = source - source_center
    target_centered = target - target_center
    left, singular_values, right_transpose = np.linalg.svd(target_centered.T @ source_centered)
    correction = np.ones(3)
    if np.linalg.det(left @ right_transpose) < 0.0:
        correction[-1] = -1.0
    rotation = left @ np.diag(correction) @ right_transpose
    source_variance = float(np.sum(source_centered**2))
    if source_variance < 1e-12:
        raise ValueError("Cannot align a degenerate landmark set")
    if scale is None:
        scale = float(np.sum(singular_values * correction) / source_variance)
    translation = target_center - scale * rotation @ source_center
    residual = (scale * source @ rotation.T + translation) - target
    rmse = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    return float(scale), rotation, translation, rmse


def _parse_vec(value: str | None, default: Iterable[float]) -> tuple[float, float, float]:
    if not value:
        values = list(default)
    else:
        values = [float(part) for part in value.split()]
    if len(values) != 3:
        raise ValueError(f"Expected 3-vector, got {values}")
    return float(values[0]), float(values[1]), float(values[2])


def _rpy_matrix(rpy: torch.Tensor) -> torch.Tensor:
    roll, pitch, yaw = rpy.unbind()
    zero = torch.zeros((), dtype=rpy.dtype, device=rpy.device)
    one = torch.ones((), dtype=rpy.dtype, device=rpy.device)

    rx = torch.stack(
        (
            torch.stack((one, zero, zero)),
            torch.stack((zero, torch.cos(roll), -torch.sin(roll))),
            torch.stack((zero, torch.sin(roll), torch.cos(roll))),
        )
    )
    ry = torch.stack(
        (
            torch.stack((torch.cos(pitch), zero, torch.sin(pitch))),
            torch.stack((zero, one, zero)),
            torch.stack((-torch.sin(pitch), zero, torch.cos(pitch))),
        )
    )
    rz = torch.stack(
        (
            torch.stack((torch.cos(yaw), -torch.sin(yaw), zero)),
            torch.stack((torch.sin(yaw), torch.cos(yaw), zero)),
            torch.stack((zero, zero, one)),
        )
    )
    return rz @ ry @ rx


def _read_binary_stl_vertices(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"STL file is too short: {path}")
    triangle_count = int(np.frombuffer(raw, dtype="<u4", count=1, offset=80)[0])
    if len(raw) != 84 + 50 * triangle_count or triangle_count == 0:
        raise ValueError(f"Not a binary STL file: {path}")
    record = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    triangles = np.frombuffer(raw, dtype=record, count=triangle_count, offset=84)
    return triangles["vertices"].reshape(-1, 3).astype(np.float64)


def _tip_point_from_mesh(vertices: np.ndarray, band: float = 0.003) -> np.ndarray:
    """Centre of the end cap of a finger link, in the link frame.

    The link origin is the joint, so the direction to the farthest vertex is
    the finger axis; the tip is the centroid of the last ``band`` metres.
    """
    farthest = vertices[np.argmax(np.linalg.norm(vertices, axis=1))]
    direction = farthest / np.linalg.norm(farthest)
    projection = vertices @ direction
    return vertices[projection >= projection.max() - band].mean(axis=0)


class Dex5Kinematics:
    def __init__(self, urdf_path: str | Path):
        self.urdf_path = Path(urdf_path)
        root = ET.parse(self.urdf_path).getroot()
        self.robot_name = root.attrib.get("name", self.urdf_path.stem)
        self.joints = self._parse_joints(root)
        self.joint_names = [joint.name for joint in self.joints]
        self.child_to_joint = {joint.child: joint for joint in self.joints}
        children = {joint.child for joint in self.joints}
        links = [link.attrib["name"] for link in root.findall("link")]
        roots = [link for link in links if link not in children]
        if len(roots) != 1:
            raise ValueError(f"Expected exactly one root link in {self.urdf_path}, got {roots}")
        self.root_link = roots[0]
        self.side = "left" if self.robot_name.endswith("L") or self.root_link.endswith("L") else "right"
        self.suffix = "L" if self.side == "left" else "R"
        self.command_joint_names = self._resolve_command_joint_names()
        self.command_indices = [self.joint_names.index(name) for name in self.command_joint_names]
        self.lower = np.asarray([joint.lower for joint in self.joints], dtype=np.float32)
        self.upper = np.asarray([joint.upper for joint in self.joints], dtype=np.float32)

        # Constants reused by every forward-kinematics call.
        self._joint_index = {name: index for index, name in enumerate(self.joint_names)}
        self._lower_tensor = torch.as_tensor(self.lower)
        self._upper_tensor = torch.as_tensor(self.upper)
        self._command_index_tensor = torch.as_tensor(self.command_indices, dtype=torch.long)
        self._origin_rotation: list[torch.Tensor] = []
        self._origin_translation: list[torch.Tensor] = []
        self._axis_skew: list[torch.Tensor] = []
        self._axis_skew_squared: list[torch.Tensor] = []
        for joint in self.joints:
            self._origin_rotation.append(_rpy_matrix(torch.tensor(joint.origin_rpy, dtype=torch.float64)).float())
            self._origin_translation.append(torch.tensor(joint.origin_xyz, dtype=torch.float32))
            axis = np.asarray(joint.axis, dtype=np.float64)
            axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
            skew = np.array(
                [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]]
            )
            self._axis_skew.append(torch.as_tensor(skew, dtype=torch.float32))
            self._axis_skew_squared.append(torch.as_tensor(skew @ skew, dtype=torch.float32))
        self._chain_cache: dict[str, list[int]] = {}

        # Passive distal joints follow the joint just before them.
        self._passive_pairs: list[tuple[int, int]] = []
        for finger in ("index", "middle", "ring", "little"):
            passive_id = DEX5_TIP_LINK_IDS[finger]
            passive_name = next(name for name in self.joint_names if name.endswith(f"_{passive_id}{self.suffix}"))
            active_name = next(
                name for name in self.joint_names if name.endswith(f"_{int(passive_id) - 1}{self.suffix}")
            )
            self._passive_pairs.append((self._joint_index[passive_name], self._joint_index[active_name]))
        self._passive_index_tensor = torch.as_tensor([pair[0] for pair in self._passive_pairs], dtype=torch.long)
        self._active_index_tensor = torch.as_tensor([pair[1] for pair in self._passive_pairs], dtype=torch.long)

        self.tip_link_names = {
            finger: f"Link_{link_id}{self.suffix}" for finger, link_id in DEX5_TIP_LINK_IDS.items()
        }
        self.tip_offsets = self._resolve_tip_offsets(root)
        self._tip_offset_tensors = {
            finger: torch.as_tensor(offset, dtype=torch.float32) for finger, offset in self.tip_offsets.items()
        }
        # Robot counterpart of the MANO palm landmarks: the fixed origins of the
        # first joint of every finger, in the base frame.
        zero_qpos = torch.zeros(len(self.joints), dtype=torch.float32)
        self.palm_landmarks = {
            finger: self.link_transform(f"Link_{link_id}{self.suffix}", zero_qpos)[:3, 3].numpy().copy()
            for finger, link_id in DEX5_BASE_LINK_IDS.items()
        }

    def _parse_joints(self, root: ET.Element) -> list[JointSpec]:
        joints: list[JointSpec] = []
        for joint in root.findall("joint"):
            if joint.attrib.get("type") == "fixed":
                continue
            parent = joint.find("parent")
            child = joint.find("child")
            if parent is None or child is None:
                continue
            origin = joint.find("origin")
            axis = joint.find("axis")
            limit = joint.find("limit")
            joints.append(
                JointSpec(
                    name=joint.attrib["name"],
                    parent=parent.attrib["link"],
                    child=child.attrib["link"],
                    origin_xyz=_parse_vec(origin.attrib.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0)),
                    origin_rpy=_parse_vec(origin.attrib.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0)),
                    axis=_parse_vec(axis.attrib.get("xyz") if axis is not None else None, (0.0, 0.0, 1.0)),
                    lower=float(limit.attrib.get("lower", "-inf")) if limit is not None else -math.inf,
                    upper=float(limit.attrib.get("upper", "inf")) if limit is not None else math.inf,
                )
            )
        return joints

    def _resolve_command_joint_names(self) -> list[str]:
        names: list[str] = []
        for finger in FINGER_NAMES:
            for joint_id in DEX5_COMMAND_JOINT_IDS[finger]:
                pattern = re.compile(rf"(?:Yaw|Roll|Pitch|Link)_{joint_id}{self.suffix}$")
                matches = [name for name in self.joint_names if pattern.match(name)]
                if len(matches) != 1:
                    raise ValueError(f"Could not resolve one command joint for {finger}:{joint_id} in {self.urdf_path}")
                names.append(matches[0])
        return names

    def _resolve_tip_offsets(self, root: ET.Element) -> dict[str, np.ndarray]:
        """Fingertip point of every tip link, expressed in that link's frame.

        The tip link origin sits on the last joint, so without this offset the
        "fingertip" would be one whole phalanx short.
        """
        offsets: dict[str, np.ndarray] = {}
        for finger, link_name in self.tip_link_names.items():
            fallback = np.asarray(DEX5_FALLBACK_TIP_OFFSETS[finger], dtype=np.float64)
            offset = fallback
            mesh = root.find(f"link[@name='{link_name}']/collision/geometry/mesh")
            if mesh is None:
                mesh = root.find(f"link[@name='{link_name}']/visual/geometry/mesh")
            mesh_origin = root.find(f"link[@name='{link_name}']/collision/origin")
            origin_is_identity = mesh_origin is None or (
                not any(_parse_vec(mesh_origin.attrib.get("xyz"), (0.0, 0.0, 0.0)))
                and not any(_parse_vec(mesh_origin.attrib.get("rpy"), (0.0, 0.0, 0.0)))
            )
            if mesh is not None and mesh.attrib.get("filename") and origin_is_identity:
                mesh_path = self.urdf_path.parent / mesh.attrib["filename"]
                try:
                    offset = _tip_point_from_mesh(_read_binary_stl_vertices(mesh_path))
                except (OSError, ValueError) as exc:
                    warnings.warn(
                        f"Could not read fingertip mesh {mesh_path} ({exc}); "
                        f"using the built-in {finger} tip offset.",
                        stacklevel=2,
                    )
            offsets[finger] = np.asarray(offset, dtype=np.float32)
        return offsets

    def full_qpos_from_q_ref(self, q_ref: np.ndarray | torch.Tensor) -> torch.Tensor:
        q_ref_tensor = torch.as_tensor(q_ref, dtype=torch.float32)
        if q_ref_tensor.shape != (16,):
            raise ValueError(f"Expected q_ref shape (16,), got {tuple(q_ref_tensor.shape)}")

        qpos = torch.zeros(len(self.joints), dtype=q_ref_tensor.dtype, device=q_ref_tensor.device)
        qpos = qpos.index_copy(0, self._command_index_tensor.to(q_ref_tensor.device), q_ref_tensor)
        passive_indices = self._passive_index_tensor.to(qpos.device)
        active_indices = self._active_index_tensor.to(qpos.device)
        qpos = qpos.index_copy(0, passive_indices, DEX5_PASSIVE_DIP_RATIO * qpos[active_indices])

        lower = self._lower_tensor.to(dtype=qpos.dtype, device=qpos.device)
        upper = self._upper_tensor.to(dtype=qpos.dtype, device=qpos.device)
        return torch.clamp(qpos, lower, upper)

    def _chain(self, link_name: str) -> list[int]:
        chain = self._chain_cache.get(link_name)
        if chain is None:
            chain = []
            current = link_name
            while current != self.root_link:
                joint = self.child_to_joint.get(current)
                if joint is None:
                    raise ValueError(f"No chain from {self.root_link} to {link_name}")
                chain.append(self._joint_index[joint.name])
                current = joint.parent
            chain.reverse()
            self._chain_cache[link_name] = chain
        return chain

    def _link_rotation_translation(self, link_name: str, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rotation = torch.eye(3, dtype=qpos.dtype, device=qpos.device)
        translation = torch.zeros(3, dtype=qpos.dtype, device=qpos.device)
        identity = torch.eye(3, dtype=qpos.dtype, device=qpos.device)
        for joint_index in self._chain(link_name):
            angle = qpos[joint_index]
            origin_rotation = self._origin_rotation[joint_index].to(dtype=qpos.dtype, device=qpos.device)
            origin_translation = self._origin_translation[joint_index].to(dtype=qpos.dtype, device=qpos.device)
            skew = self._axis_skew[joint_index].to(dtype=qpos.dtype, device=qpos.device)
            skew_squared = self._axis_skew_squared[joint_index].to(dtype=qpos.dtype, device=qpos.device)
            joint_rotation = identity + torch.sin(angle) * skew + (1.0 - torch.cos(angle)) * skew_squared
            translation = translation + rotation @ origin_translation
            rotation = rotation @ origin_rotation @ joint_rotation
        return rotation, translation

    def link_transform(self, link_name: str, qpos: torch.Tensor) -> torch.Tensor:
        """4x4 pose of ``link_name`` in the base frame for a full joint vector."""
        rotation, translation = self._link_rotation_translation(link_name, qpos)
        top = torch.cat((rotation, translation[:, None]), dim=1)
        bottom = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=qpos.dtype, device=qpos.device)
        return torch.cat((top, bottom), dim=0)

    def fingertip_positions(self, q_ref: np.ndarray | torch.Tensor) -> dict[str, torch.Tensor]:
        """Fingertip points (end of the last phalanx) in the base frame."""
        qpos = self.full_qpos_from_q_ref(q_ref)
        positions: dict[str, torch.Tensor] = {}
        for finger, link_name in self.tip_link_names.items():
            rotation, translation = self._link_rotation_translation(link_name, qpos)
            offset = self._tip_offset_tensors[finger].to(dtype=qpos.dtype, device=qpos.device)
            positions[finger] = translation + rotation @ offset
        return positions


class Dex5Retargeter:
    def __init__(self, urdf_path: str | Path, *, scale: float | None = None):
        """``scale`` overrides the human-to-robot size ratio.

        With ``None`` the ratio comes from the palm landmark fit (or is 1.0 for
        states that carry no palm landmarks).
        """
        if scale is not None and not (math.isfinite(scale) and scale > 0.0):
            raise ValueError(f"scale must be positive and finite, got {scale}")
        self.kinematics = Dex5Kinematics(urdf_path)
        self.scale = scale
        self.command_lower = self.kinematics.lower[self.kinematics.command_indices]
        self.command_upper = self.kinematics.upper[self.kinematics.command_indices]

    def align(self, human_state: HumanHandState) -> tuple[np.ndarray, float, float, np.ndarray]:
        """Return ``(human_to_robot, scale, alignment_rmse, robot_base_pose)``.

        ``human_to_robot`` is a 4x4 similarity matrix (rotation * scale and
        translation) from the frame of ``human_state`` to the Dex5 base frame.
        """
        if human_state.palm_landmarks is None:
            palm_pose = np.asarray(human_state.palm_pose, dtype=np.float64)
            if palm_pose.shape != (4, 4):
                raise ValueError(f"Expected palm_pose shape (4, 4), got {palm_pose.shape}")
            scale = 1.0 if self.scale is None else float(self.scale)
            rotation = palm_pose[:3, :3].T
            translation = -scale * rotation @ palm_pose[:3, 3]
            rmse = float("nan")
            base_pose = palm_pose.copy()
        else:
            if set(human_state.palm_landmarks) != set(FINGER_NAMES):
                raise ValueError(f"Expected palm landmarks {FINGER_NAMES}, got {tuple(human_state.palm_landmarks)}")
            if human_state.side is not None and human_state.side != self.kinematics.side:
                warnings.warn(
                    f"The MANO hand looks like a {human_state.side} hand but {self.kinematics.urdf_path.name} "
                    f"is a {self.kinematics.side} hand. The palm would be fitted back to front; "
                    "use the URDF of the same side or mirror the MANO vertices first.",
                    stacklevel=3,
                )
            human = np.stack([human_state.palm_landmarks[name] for name in FINGER_NAMES]).astype(np.float64)
            robot = np.stack([self.kinematics.palm_landmarks[name] for name in FINGER_NAMES]).astype(np.float64)
            scale, rotation, translation, rmse = fit_similarity(human, robot, scale=self.scale)
            # Rigid placement of the robot base on the human palm (no scale).
            base_pose = np.eye(4)
            base_pose[:3, :3] = rotation.T
            base_pose[:3, 3] = human.mean(axis=0) - rotation.T @ robot.mean(axis=0)

        human_to_robot = np.eye(4)
        human_to_robot[:3, :3] = scale * rotation
        human_to_robot[:3, 3] = translation
        return human_to_robot, float(scale), rmse, base_pose

    def retarget(
        self,
        human_state: HumanHandState,
        *,
        initial_q_ref: np.ndarray | None = None,
        steps: int = 250,
        lr: float = 0.04,
        smooth_weight: float = 1e-3,
    ) -> RetargetingResult:
        """Find the 16 commanded joint angles that reach the human fingertips.

        ``initial_q_ref`` warm-starts the optimiser and is also what the
        ``smooth_weight`` regulariser pulls towards; pass the previous frame's
        result when retargeting a sequence.
        """
        if steps <= 0:
            raise ValueError("steps must be positive")
        if set(human_state.fingertips) != set(FINGER_NAMES):
            raise ValueError(f"Expected fingertips {FINGER_NAMES}, got {tuple(human_state.fingertips)}")

        human_to_robot, scale, alignment_rmse, base_pose = self.align(human_state)
        target_array = np.stack(
            [
                human_to_robot[:3, :3] @ np.asarray(human_state.fingertips[name], dtype=np.float64)
                + human_to_robot[:3, 3]
                for name in FINGER_NAMES
            ]
        )
        if not np.all(np.isfinite(target_array)):
            raise ValueError("Fingertip targets must be finite")
        target = torch.as_tensor(target_array, dtype=torch.float32)

        lower = torch.as_tensor(self.command_lower, dtype=torch.float32)
        upper = torch.as_tensor(self.command_upper, dtype=torch.float32)
        if initial_q_ref is None:
            initial = (lower + upper) * 0.5
        else:
            initial = torch.as_tensor(initial_q_ref, dtype=torch.float32)
            if initial.shape != (16,):
                raise ValueError(f"Expected initial_q_ref shape (16,), got {tuple(initial.shape)}")
            initial = torch.clamp(initial, lower, upper)

        # The joint angles are optimised directly and clamped after every step.
        # A sigmoid reparameterisation would lose its gradient once a joint
        # reaches a limit, which freezes that joint for the rest of a sequence.
        variable = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.Adam([variable], lr=lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.02)

        def tip_matrix(q_ref: torch.Tensor) -> torch.Tensor:
            robot = self.kinematics.fingertip_positions(q_ref)
            return torch.stack([robot[name] for name in FINGER_NAMES])

        def objective(q_ref: torch.Tensor) -> torch.Tensor:
            error = (tip_matrix(q_ref) - target) / _LOSS_LENGTH_UNIT
            return torch.sum(error**2, dim=1).mean() + smooth_weight * torch.mean((q_ref - initial) ** 2)

        # Keep the best iterate: Adam is not monotonic, so the last step is not
        # always the lowest objective.
        best_q_ref = initial.clone()
        best_objective = math.inf
        for step in range(steps + 1):
            optimizer.zero_grad()
            loss = objective(variable)
            loss_value = float(loss.detach())
            if loss_value < best_objective:
                best_objective = loss_value
                best_q_ref = variable.detach().clone()
            if step == steps:
                break
            loss.backward()
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                variable.copy_(torch.clamp(variable, lower, upper))

        with torch.no_grad():
            q_ref = best_q_ref
            qpos = self.kinematics.full_qpos_from_q_ref(q_ref)
            robot_array = tip_matrix(q_ref).numpy().astype(np.float32)
        target_array = target_array.astype(np.float32)
        distances = np.linalg.norm(robot_array - target_array, axis=1)
        return RetargetingResult(
            q_ref=q_ref.numpy().astype(np.float32),
            full_qpos=qpos.numpy().astype(np.float32),
            loss=float(np.mean(distances**2)),
            robot_fingertips={name: robot_array[index] for index, name in enumerate(FINGER_NAMES)},
            target_fingertips={name: target_array[index] for index, name in enumerate(FINGER_NAMES)},
            tip_errors={name: float(distances[index]) for index, name in enumerate(FINGER_NAMES)},
            scale=scale,
            human_to_robot=human_to_robot.astype(np.float32),
            alignment_rmse=alignment_rmse,
            robot_base_pose=base_pose.astype(np.float32),
        )


def retarget_mano_obj_to_dex5_q_ref(
    mano_obj_path: str | Path,
    urdf_path: str | Path,
    *,
    initial_q_ref: np.ndarray | None = None,
) -> RetargetingResult:
    vertices = load_mano_obj_vertices(mano_obj_path)
    human_state = extract_human_hand_state_from_mano_vertices(vertices)
    return Dex5Retargeter(urdf_path).retarget(human_state, initial_q_ref=initial_q_ref)


def _synthetic_human_state(side: str = "right") -> HumanHandState:
    """Reachable half-closed fingertip targets, already in the Dex5 base frame."""
    palm_sign = 1.0 if side == "right" else -1.0
    fingertips = {
        "thumb": (0.0379, 0.0771, 0.0961),
        "index": (0.0101, 0.1060, 0.0707),
        "middle": (-0.0119, 0.1100, 0.0707),
        "ring": (-0.0339, 0.1060, 0.0707),
        "little": (-0.0559, 0.1020, 0.0707),
    }
    return HumanHandState(
        palm_pose=np.eye(4, dtype=np.float32),
        fingertips={
            name: np.asarray([point[0], point[1], palm_sign * point[2]], dtype=np.float32)
            for name, point in fingertips.items()
        },
    )


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Retarget MANO fingertips to a Dex5 q_ref command vector.")
    parser.add_argument(
        "--urdf",
        type=Path,
        default=project_root / "assets" / "robots" / "Dex5-1P" / "R" / "Dex5-URDF-R.urdf",
    )
    parser.add_argument("--mano-obj", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=250)
    args = parser.parse_args()

    retargeter = Dex5Retargeter(args.urdf)
    if args.mano_obj is None:
        human_state = _synthetic_human_state(retargeter.kinematics.side)
    else:
        human_state = extract_human_hand_state_from_mano_vertices(load_mano_obj_vertices(args.mano_obj))

    result = retargeter.retarget(human_state, steps=args.steps)
    print("command_joint_names:", retargeter.kinematics.command_joint_names)
    print("q_ref:", np.array2string(result.q_ref, precision=5, separator=", "))
    print("scale:", f"{result.scale:.4f}")
    print("palm alignment rmse [mm]:", f"{result.alignment_rmse * 1000.0:.2f}")
    print("fingertip error [mm]:", {name: round(error * 1000.0, 2) for name, error in result.tip_errors.items()})
    print("loss:", f"{result.loss:.8f}")


if __name__ == "__main__":
    main()
