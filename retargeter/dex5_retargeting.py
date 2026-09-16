from __future__ import annotations

import argparse
import math
import re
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
MANO_PALM_VERTEX_IDS = (0, 13, 38, 92, 234, 239, 279)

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
DEX5_PASSIVE_DIP_RATIO = 0.85


@dataclass(frozen=True)
class HumanHandState:
    palm_pose: np.ndarray
    fingertips: dict[str, np.ndarray]


@dataclass(frozen=True)
class RetargetingResult:
    q_ref: np.ndarray
    full_qpos: np.ndarray
    loss: float
    robot_fingertips: dict[str, np.ndarray]
    target_fingertips: dict[str, np.ndarray]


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


def extract_human_hand_state_from_mano_vertices(vertices: np.ndarray) -> HumanHandState:
    vertices = np.asarray(vertices, dtype=np.float32)
    max_vertex_id = max(max(MANO_TIP_VERTEX_IDS.values()), max(MANO_PALM_VERTEX_IDS))
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) <= max_vertex_id:
        raise ValueError(
            "Expected MANO vertices with shape (N, 3) and enough vertices for the configured fingertip indices."
        )

    palm_center = vertices[list(MANO_PALM_VERTEX_IDS)].mean(axis=0)
    fingertips = {name: vertices[index].copy() for name, index in MANO_TIP_VERTEX_IDS.items()}
    palm_pose = np.eye(4, dtype=np.float32)
    palm_pose[:3, 3] = palm_center
    return HumanHandState(palm_pose=palm_pose, fingertips=fingertips)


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


def _axis_angle_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    axis = axis / torch.clamp(torch.linalg.norm(axis), min=1e-8)
    x_axis, y_axis, z_axis = axis.unbind()
    zero = torch.zeros((), dtype=axis.dtype, device=axis.device)
    skew = torch.stack(
        (
            torch.stack((zero, -z_axis, y_axis)),
            torch.stack((z_axis, zero, -x_axis)),
            torch.stack((-y_axis, x_axis, zero)),
        )
    )
    identity = torch.eye(3, dtype=axis.dtype, device=axis.device)
    outer = axis[:, None] @ axis[None, :]
    return torch.cos(angle) * identity + (1.0 - torch.cos(angle)) * outer + torch.sin(angle) * skew


def _transform(rotation: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    transform = torch.eye(4, dtype=rotation.dtype, device=rotation.device)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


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

    def full_qpos_from_q_ref(self, q_ref: np.ndarray | torch.Tensor) -> torch.Tensor:
        q_ref_tensor = torch.as_tensor(q_ref, dtype=torch.float32)
        if q_ref_tensor.shape != (16,):
            raise ValueError(f"Expected q_ref shape (16,), got {tuple(q_ref_tensor.shape)}")

        qpos = torch.zeros(len(self.joints), dtype=q_ref_tensor.dtype, device=q_ref_tensor.device)
        for source_index, target_index in enumerate(self.command_indices):
            qpos[target_index] = q_ref_tensor[source_index]

        for finger in ("index", "middle", "ring", "little"):
            passive_id = DEX5_TIP_LINK_IDS[finger]
            passive_name = next(name for name in self.joint_names if name.endswith(f"_{passive_id}{self.suffix}"))
            active_name = next(name for name in self.joint_names if name.endswith(f"_{int(passive_id) - 1}{self.suffix}"))
            qpos[self.joint_names.index(passive_name)] = DEX5_PASSIVE_DIP_RATIO * qpos[self.joint_names.index(active_name)]

        lower = torch.as_tensor(self.lower, dtype=qpos.dtype, device=qpos.device)
        upper = torch.as_tensor(self.upper, dtype=qpos.dtype, device=qpos.device)
        return torch.clamp(qpos, lower, upper)

    def link_transform(self, link_name: str, qpos: torch.Tensor) -> torch.Tensor:
        chain: list[JointSpec] = []
        current = link_name
        while current != self.root_link:
            joint = self.child_to_joint.get(current)
            if joint is None:
                raise ValueError(f"No chain from {self.root_link} to {link_name}")
            chain.append(joint)
            current = joint.parent

        transform = torch.eye(4, dtype=qpos.dtype, device=qpos.device)
        for joint in reversed(chain):
            translation = torch.tensor(joint.origin_xyz, dtype=qpos.dtype, device=qpos.device)
            rpy = torch.tensor(joint.origin_rpy, dtype=qpos.dtype, device=qpos.device)
            axis = torch.tensor(joint.axis, dtype=qpos.dtype, device=qpos.device)
            joint_index = self.joint_names.index(joint.name)
            transform = transform @ _transform(_rpy_matrix(rpy), translation)
            transform = transform @ _transform(_axis_angle_matrix(axis, qpos[joint_index]), torch.zeros(3, dtype=qpos.dtype, device=qpos.device))
        return transform

    def fingertip_positions(self, q_ref: np.ndarray | torch.Tensor) -> dict[str, torch.Tensor]:
        qpos = self.full_qpos_from_q_ref(q_ref)
        positions: dict[str, torch.Tensor] = {}
        for finger, link_id in DEX5_TIP_LINK_IDS.items():
            link_name = f"Link_{link_id}{self.suffix}"
            positions[finger] = self.link_transform(link_name, qpos)[:3, 3]
        return positions


class Dex5Retargeter:
    def __init__(self, urdf_path: str | Path, *, scale: float | None = None):
        self.kinematics = Dex5Kinematics(urdf_path)
        self.scale = scale
        self.command_lower = self.kinematics.lower[self.kinematics.command_indices]
        self.command_upper = self.kinematics.upper[self.kinematics.command_indices]

    def retarget(
        self,
        human_state: HumanHandState,
        *,
        initial_q_ref: np.ndarray | None = None,
        steps: int = 250,
        lr: float = 0.04,
        smooth_weight: float = 1e-3,
    ) -> RetargetingResult:
        target = self._target_fingertips_in_robot_palm(human_state)
        lower = torch.as_tensor(self.command_lower, dtype=torch.float32)
        upper = torch.as_tensor(self.command_upper, dtype=torch.float32)
        if initial_q_ref is None:
            initial = (lower + upper) * 0.5
            initial = torch.clamp(initial, lower, upper)
        else:
            initial = torch.as_tensor(initial_q_ref, dtype=torch.float32)
            if initial.shape != (16,):
                raise ValueError(f"Expected initial_q_ref shape (16,), got {tuple(initial.shape)}")
            initial = torch.clamp(initial, lower, upper)

        span = torch.clamp(upper - lower, min=1e-6)
        variable = torch.nn.Parameter(torch.zeros(16, dtype=torch.float32))
        with torch.no_grad():
            normalized = torch.clamp((initial - lower) / span, 1e-5, 1.0 - 1e-5)
            variable.copy_(torch.logit(normalized))

        optimizer = torch.optim.Adam([variable], lr=lr)
        initial_torch = initial.detach()
        for _ in range(steps):
            q_ref = lower + span * torch.sigmoid(variable)
            robot = self.kinematics.fingertip_positions(q_ref)
            tip_loss = torch.stack([torch.sum((robot[name] - target[name]) ** 2) for name in FINGER_NAMES]).mean()
            smooth_loss = torch.mean((q_ref - initial_torch) ** 2)
            loss = tip_loss + smooth_weight * smooth_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            q_ref = lower + span * torch.sigmoid(variable)
            qpos = self.kinematics.full_qpos_from_q_ref(q_ref)
            robot = self.kinematics.fingertip_positions(q_ref)
            loss_value = torch.stack([torch.sum((robot[name] - target[name]) ** 2) for name in FINGER_NAMES]).mean().item()
        return RetargetingResult(
            q_ref=q_ref.detach().cpu().numpy().astype(np.float32),
            full_qpos=qpos.detach().cpu().numpy().astype(np.float32),
            loss=float(loss_value),
            robot_fingertips={name: value.detach().cpu().numpy().astype(np.float32) for name, value in robot.items()},
            target_fingertips={name: value.detach().cpu().numpy().astype(np.float32) for name, value in target.items()},
        )

    def _target_fingertips_in_robot_palm(self, human_state: HumanHandState) -> dict[str, torch.Tensor]:
        palm_translation = np.asarray(human_state.palm_pose, dtype=np.float32)[:3, 3]
        relative = {name: np.asarray(point, dtype=np.float32) - palm_translation for name, point in human_state.fingertips.items()}
        if set(relative) != set(FINGER_NAMES):
            raise ValueError(f"Expected fingertips {FINGER_NAMES}, got {tuple(relative)}")

        robot_open = self.kinematics.fingertip_positions(np.zeros(16, dtype=np.float32))
        human_span = np.linalg.norm(relative["middle"]) + 1e-6
        robot_span = torch.linalg.norm(robot_open["middle"]).item() + 1e-6
        scale = self.scale if self.scale is not None else robot_span / human_span
        return {name: torch.as_tensor(scale * value, dtype=torch.float32) for name, value in relative.items()}


def retarget_mano_obj_to_dex5_q_ref(
    mano_obj_path: str | Path,
    urdf_path: str | Path,
    *,
    initial_q_ref: np.ndarray | None = None,
) -> RetargetingResult:
    vertices = load_mano_obj_vertices(mano_obj_path)
    human_state = extract_human_hand_state_from_mano_vertices(vertices)
    return Dex5Retargeter(urdf_path).retarget(human_state, initial_q_ref=initial_q_ref)


def _synthetic_human_state() -> HumanHandState:
    palm_pose = np.eye(4, dtype=np.float32)
    fingertips = {
        "thumb": np.asarray([-0.045, 0.020, 0.030], dtype=np.float32),
        "index": np.asarray([-0.025, 0.085, 0.010], dtype=np.float32),
        "middle": np.asarray([0.000, 0.095, 0.010], dtype=np.float32),
        "ring": np.asarray([0.022, 0.087, 0.010], dtype=np.float32),
        "little": np.asarray([0.042, 0.073, 0.010], dtype=np.float32),
    }
    return HumanHandState(palm_pose=palm_pose, fingertips=fingertips)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retarget MANO fingertips to a Dex5 q_ref command vector.")
    parser.add_argument("--urdf", type=Path, default=Path("assets/robots/Dex5-URDF-R.urdf"))
    parser.add_argument("--mano-obj", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=250)
    args = parser.parse_args()

    if args.mano_obj is None:
        human_state = _synthetic_human_state()
    else:
        human_state = extract_human_hand_state_from_mano_vertices(load_mano_obj_vertices(args.mano_obj))

    retargeter = Dex5Retargeter(args.urdf)
    result = retargeter.retarget(human_state, steps=args.steps)
    print("command_joint_names:", retargeter.kinematics.command_joint_names)
    print("q_ref:", np.array2string(result.q_ref, precision=5, separator=", "))
    print("loss:", f"{result.loss:.8f}")


if __name__ == "__main__":
    main()