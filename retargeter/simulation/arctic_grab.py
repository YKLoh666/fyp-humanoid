"""Two Dex5 hands on H2 wrists grab an ARCTIC object in MuJoCo physics.

Objects: ``laptop`` (laptop_grab_01) and ``ketchup`` (ketchup_grab_01), defined
in ``simulation/arctic_laptop.py`` and ``simulation/arctic_ketchup.py``.
Inputs are the retargeted sequences written by ``retargeter.arctic_to_dex5``
(one folder per hand: ``q_ref_sequence.npy``, ``q_wrist_ref_sequence.npy`` and
``robot_base_pose.npy``):

    python -m retargeter.arctic_to_dex5 data/ketchup_grab_01.npz

then

    python -m simulation.arctic_grab --object ketchup --viewer
    python -m simulation.arctic_grab --object laptop --video output/laptop_grab/laptop_grab_01.mp4 --compare

How the robot is driven
-----------------------
Each forearm stub is a mocap body. In every frame it is placed so that, with
the frame's wrist angles, the Dex5 base lands at its retargeted pose
(``robot_base_pose``, where its fingertips meet the person's): ``T_stub = T_hand * hand_transform(q_wrist)^-1``,
interpolated between frames. Below the stub everything is simulated: the
three H2 wrist joints follow ``q_wrist`` with the scene's torque-limited PD
(gravity compensated) and the Dex5 fingers follow ``q_ref`` with the finger PD
of ``Dex5PhysicsScene.apply_pd_control``. The object starts at rest on its
pedestal and is moved only by contact.

Holding the object
------------------
Replayed exactly, the retargeted grasp is 1-2 cm looser than the human one
and the object slips out. Two corrections close it (defaults per object):

* ``--grip`` (rad): while at least two of a hand's human fingertips are within
  2.5 cm of the *simulated* object, that hand's flexion targets (thumb 13/14,
  every finger's MCP and PIP) close by this much more, ramped over 0.15 s. The
  finger PD then presses with up to its torque limit; when the person lets go,
  the fingertips leave the object and the extra flexion ramps out.
* ``--squeeze`` (m) moves both palms that much further towards each other
  (for two-handed grasps such as the laptop's).

Limits: this is an open-loop replay. Once the simulated object comes to rest
somewhere slightly different from the real one, later regrasps can miss;
``--compare`` shows the simulation beside the ARCTIC photos of the sequence.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np

from retargeter.h2_wrist import matrix_to_quat_wxyz, project_to_rotation
from simulation.arctic_object import (
    OBJECT_MODULES,
    ArcticObjectConfig,
    add_object_on_pedestal,
    camera_render,
    object_module,
    object_vertices,
    prepare_texture,
    resting_height,
    set_initial_angle,
)
from simulation.h2_wrist_preview import _load_hand_poses, _load_side_sequences, _wrist_scene


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIDES = ("right", "left")
# The object counts as lifted when its centre of mass is this far above rest
# and it does not touch the pedestal.
LIFT_THRESHOLD = 0.02
# Flexion joints in q_ref order (thumb 13/14, then MCP and PIP of each finger).
FLEXION_COMMAND_INDICES = (2, 3, 5, 6, 8, 9, 11, 12, 14, 15)
FINGERTIP_KEYPOINTS = (4, 8, 12, 16, 20)
# Retargeted recordings loaded in this process (ArcticGrabScene.set_sequence): expanding every frame's
# finger command to all joints is the slow part of loading one, and a demo set switches recordings
# every episode.
SEQUENCE_CACHE_SIZE = 32
_SEQUENCE_CACHE: OrderedDict[tuple, dict[str, object]] = OrderedDict()
# What loading a recording sets (shared through the cache: never changed in place).
SEQUENCE_ATTRIBUTES = (
    "full_targets", "closed_targets", "wrist_targets", "stub_positions", "stub_quaternions",
    "human_tips", "human_keypoints", "q_ref", "hand_poses", "frame_count",
)


@dataclass
class GrabConfig:
    object_config: ArcticObjectConfig
    rest_pose: np.ndarray
    sequence_path: Path
    fps: float = 30.0
    timestep: float = 0.001
    # Finger PD; the bottle experiments use kp 8 and 0.1 N m. Object modules
    # set their own (GRAB_SETTINGS).
    kp: float = 8.0
    kd: float = 0.30
    torque_limit: float = 0.1
    squeeze: float = 0.0
    # Contact-aware grip: while at least grip_min_tips of a hand's human
    # fingertips are within grip_distance of the simulated object, that hand's
    # flexion targets close by up to grip (rad), ramped over grip_ramp_time.
    grip: float = 0.0
    grip_distance: float = 0.025
    grip_min_tips: int = 2
    grip_ramp_time: float = 0.15
    keypoint_array: str = "gt_world"
    start_frame: int = 0
    end_frame: int | None = None
    photos: tuple[str, ...] = field(default_factory=tuple)
    # Hands in the scene; ("right",) leaves the left hand out (faster, e.g. for RL).
    sides: tuple[str, ...] = SIDES
    # A translucent, contact-free copy of the object (a mocap body), e.g. to show
    # the person's recorded object pose next to the simulated one (set_ghost_pose).
    ghost: bool = False


def grab_config(object_name: str, **overrides) -> GrabConfig:
    """GrabConfig for a known object with its rest pose, sequence and grab settings."""
    module = object_module(object_name)
    settings = {
        "object_config": module.config(),
        "rest_pose": module.rest_pose(),
        "sequence_path": module.SEQUENCE_PATH,
        "photos": tuple(getattr(module, "PHOTOS", ())),
        **module.GRAB_SETTINGS,
    }
    settings.update(overrides)
    return GrabConfig(**settings)


@dataclass
class GrabResult:
    times: np.ndarray
    frames: np.ndarray
    object_position: np.ndarray  # (N, 3) centre of mass of the object
    object_quaternion: np.ndarray  # (N, 4) bottom part, wxyz
    hinge_angle: np.ndarray  # (N,)
    contacts: dict[str, np.ndarray]  # side -> (N,) hand-object contact count
    grip_activation: dict[str, np.ndarray]  # side -> (N,)
    pedestal_contact: np.ndarray  # (N,) bool
    summary: dict[str, object]


def _slerp(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second, dot = -second, -dot
    if dot > 0.9995:
        result = first + fraction * (second - first)
        return result / np.linalg.norm(result)
    angle = np.arccos(dot)
    return (np.sin((1 - fraction) * angle) * first + np.sin(fraction * angle) * second) / np.sin(angle)


class ArcticGrabScene:
    """The hands (``config.sides``) on mocap-driven H2 wrists, the object on its pedestal."""

    def __init__(self, retarget_dir: Path, config: GrabConfig) -> None:
        self.config = config
        self.object = config.object_config
        if not config.sides or any(side not in SIDES for side in config.sides):
            raise ValueError(f"sides must be a non-empty subset of {SIDES}, got {config.sides}")
        self.sides = tuple(config.sides)
        self._directory = tempfile.TemporaryDirectory(prefix=f"{self.object.name}_grab_")
        self.scenes = {}
        try:
            self.scenes = {side: _wrist_scene(side) for side in self.sides}
            self._load_sequences(Path(retarget_dir))
            self.model = self._build()
        except Exception:
            self.close()
            raise
        self.data = mujoco.MjData(self.model)
        self._index_model()
        # Which object the scene holds (set_object): None = the configured one; the version counts
        # switches, so that environments sharing the scene can tell theirs is out of date.
        self._configured_object = (config.object_config, np.array(config.rest_pose, dtype=np.float64))
        self.bottle_id: str | None = None
        self.object_version = 0
        # Which recording drives the hands (set_sequence) and which recording's rest pose the object
        # stands at (set_object): None = the configured ones; the version counts switches.
        self.sequence_key: object = None
        self.sequence_version = 0
        self.object_demo: str | None = None

    def set_object(
        self,
        object_config: ArcticObjectConfig | None,
        rest_pose: np.ndarray | None = None,
        *,
        bottle_id: str | None = None,
        demo_id: str | None = None,
    ) -> None:
        """Hold another object (``simulation/bottles.py``), standing at ``rest_pose`` with the block under
        it; None = the configured object again. Rebuilds the model and data (about 0.15 s; the hands'
        trajectories are kept). ``demo_id`` records whose recording's rest pose it is (a demo set,
        ``simulation/demos.py``). Call ``reset`` (or ``set_state``) afterwards."""
        if object_config is None:
            object_config, rest_pose = self._configured_object
            demo_id = None
        if rest_pose is None:
            raise ValueError("set_object needs the object's rest pose")
        self.config = replace(self.config, object_config=object_config, rest_pose=np.array(rest_pose, dtype=np.float64))
        self.object = object_config
        self.model = self._build()
        self.data = mujoco.MjData(self.model)
        self._index_model()
        self.bottle_id = bottle_id
        self.object_demo = demo_id
        self.object_version += 1

    def set_sequence(self, retarget_dir: Path, sequence_path: Path, keypoint_array: str = "gt_world", *, key: object = None) -> None:
        """Drive the hands by another retargeted recording (``simulation/demos.py``): its retargeting
        folder, its export (the person's keypoints, ``<side>_<keypoint_array>``) and a ``key`` naming it.
        The model is kept (put the object at that recording's rest pose with ``set_object``); loaded
        recordings are cached in the process. Call ``reset`` (or ``set_state``) afterwards."""
        self.config = replace(self.config, sequence_path=Path(sequence_path), keypoint_array=str(keypoint_array))
        self._load_sequences(Path(retarget_dir))
        self.sequence_key = key
        self.sequence_version += 1

    # --- trajectories -------------------------------------------------------
    def _load_sequences(self, directory: Path) -> None:
        config = self.config
        key = (
            str(Path(directory).resolve()), str(Path(config.sequence_path).resolve()), config.keypoint_array,
            float(config.grip), float(config.squeeze), self.sides,
        )
        cached = _SEQUENCE_CACHE.get(key)
        if cached is None:
            self._compute_sequences(directory)
            cached = {name: getattr(self, name) for name in SEQUENCE_ATTRIBUTES}
            _SEQUENCE_CACHE[key] = cached
            while len(_SEQUENCE_CACHE) > SEQUENCE_CACHE_SIZE:
                _SEQUENCE_CACHE.popitem(last=False)
        else:
            _SEQUENCE_CACHE.move_to_end(key)
            for name, value in cached.items():
                setattr(self, name, value)

    def _compute_sequences(self, directory: Path) -> None:
        self.full_targets: dict[str, np.ndarray] = {}
        self.closed_targets: dict[str, np.ndarray] = {}
        self.wrist_targets: dict[str, np.ndarray] = {}
        self.stub_positions: dict[str, np.ndarray] = {}
        self.stub_quaternions: dict[str, np.ndarray] = {}
        self.human_tips: dict[str, np.ndarray] = {}
        self.human_keypoints: dict[str, np.ndarray] = {}
        self.q_ref: dict[str, np.ndarray] = {}
        hand_poses = {}
        with np.load(self.config.sequence_path) as archive:
            human = {name: archive[name] for name in archive.files if name.endswith(self.config.keypoint_array)}
        for side in self.sides:
            if not (directory / side / "q_ref_sequence.npy").is_file():
                raise FileNotFoundError(
                    f"{directory / side} has no retargeted sequence; run retargeter.arctic_to_dex5 "
                    "first (see the module docstring)"
                )
            q_ref, q_wrist = _load_side_sequences(directory / side)
            self.q_ref[side] = q_ref.astype(np.float64)
            hand_poses[side] = _load_hand_poses(directory / side, len(q_ref))
            kinematics = self.scenes[side].kinematics
            self.full_targets[side] = np.stack(
                [kinematics.full_qpos_from_q_ref(row.astype(np.float32)).detach().cpu().numpy() for row in q_ref]
            ).astype(np.float64)
            closed = q_ref.astype(np.float32).copy()
            closed[:, FLEXION_COMMAND_INDICES] += self.config.grip
            command_ids = kinematics.command_indices
            closed = np.clip(closed, kinematics.lower[command_ids], kinematics.upper[command_ids]).astype(np.float32)
            self.closed_targets[side] = np.stack(
                [kinematics.full_qpos_from_q_ref(row).detach().cpu().numpy() for row in closed]
            ).astype(np.float64)
            scene = self.scenes[side]
            self.wrist_targets[side] = np.clip(q_wrist.astype(np.float64), scene.wrist_lower, scene.wrist_upper)
            rows_path = directory / side / "source_frames.npy"
            rows = np.load(rows_path) if rows_path.is_file() else np.arange(len(q_ref))
            keypoints = human[f"{side}_{self.config.keypoint_array}"][rows]
            self.human_tips[side] = keypoints[:, FINGERTIP_KEYPOINTS].astype(np.float64)
            self.human_keypoints[side] = keypoints.astype(np.float64)
        self.frame_count = min(len(targets) for targets in self.full_targets.values())
        if self.config.squeeze and len(self.sides) == 2:
            # Move each palm towards the other one along the line between them.
            direction = hand_poses["left"][:, :3, 3] - hand_poses["right"][:, :3, 3]
            direction /= np.linalg.norm(direction, axis=1, keepdims=True)
            hand_poses["right"][:, :3, 3] += 0.5 * self.config.squeeze * direction
            hand_poses["left"][:, :3, 3] -= 0.5 * self.config.squeeze * direction
        self.hand_poses = hand_poses
        for side in self.sides:
            kinematics = self.scenes[side].wrist_kinematics
            positions, quaternions = [], []
            for pose, q_wrist in zip(hand_poses[side][: self.frame_count], self.wrist_targets[side]):
                stub = pose @ np.linalg.inv(kinematics.hand_transform(q_wrist))
                positions.append(stub[:3, 3])
                quaternions.append(matrix_to_quat_wxyz(project_to_rotation(stub[:3, :3])))
            self.stub_positions[side] = np.asarray(positions)
            self.stub_quaternions[side] = np.asarray(quaternions)

    # --- model --------------------------------------------------------------
    def _build(self) -> mujoco.MjModel:
        spec = mujoco.MjSpec()
        spec.compiler.degree = False
        spec.option.timestep = self.config.timestep
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
        spec.option.iterations = 100
        spec.option.gravity = [0.0, 0.0, -9.81]
        spec.visual.global_.offwidth = 1280
        spec.visual.global_.offheight = 720
        spec.worldbody.add_light(pos=[0.0, 0.6, 2.6], dir=[0.0, -0.3, -1.0], diffuse=[0.7, 0.7, 0.7])
        for side in self.sides:
            scene_xml = Path(self.scenes[side]._temporary_directory.name) / "dex5_physics_scene.xml"
            child = mujoco.MjSpec.from_file(str(scene_xml))
            stub = child.body("h2_wrist_forearm_stub")
            stub.mocap = True
            spec.worldbody.add_frame().attach_body(stub, f"{side}_", "")
        texture = prepare_texture(self.object, Path(self._directory.name))
        add_object_on_pedestal(spec, self.config.rest_pose, self.object, texture_path=texture)
        if self.config.ghost:
            self._add_ghost(spec)
        model = spec.compile()
        set_initial_angle(model, self.object)
        # Finger torque limit as configured.
        for actuator_id in range(model.nu):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
            if "_wrist_" not in name:
                model.actuator_ctrlrange[actuator_id] = (-self.config.torque_limit, self.config.torque_limit)
        return model

    def _add_ghost(self, spec: mujoco.MjSpec) -> None:
        from simulation.arctic_object import lid_rotation, matrix_to_quat

        pose = self.config.rest_pose
        ghost = spec.worldbody.add_body(
            name="ghost", mocap=True, pos=list(pose[:3, 3]), quat=list(matrix_to_quat(pose[:3, :3]))
        )
        common = dict(type=mujoco.mjtGeom.mjGEOM_MESH, contype=0, conaffinity=0, group=2, rgba=[0.1, 0.9, 0.3, 0.35])
        ghost.add_geom(name="ghost_base", meshname=f"{self.object.name}_bottom", **common)
        lid = ghost.add_body(name="ghost_lid", quat=list(matrix_to_quat(lid_rotation(self.object.initial_angle))))
        lid.add_geom(name="ghost_lid", meshname=f"{self.object.name}_top", **common)

    def set_ghost_pose(self, pose: np.ndarray) -> None:
        """Place the ghost object (``GrabConfig.ghost``) at ``pose`` (world_from_object, 4x4)."""
        if self.ghost_mocap is None:
            return
        from simulation.arctic_object import matrix_to_quat

        self.data.mocap_pos[self.ghost_mocap] = pose[:3, 3]
        self.data.mocap_quat[self.ghost_mocap] = matrix_to_quat(pose[:3, :3])

    def _index_model(self) -> None:
        model = self.model

        def lookup(kind: mujoco.mjtObj, name: str) -> int:
            index = mujoco.mj_name2id(model, kind, name)
            if index < 0:
                raise ValueError(f"Grab model has no {kind.name.removeprefix('mjOBJ_').lower()} {name}")
            return index

        def joint(name: str) -> int:
            return lookup(mujoco.mjtObj.mjOBJ_JOINT, name)

        def actuator(name: str) -> int:
            return lookup(mujoco.mjtObj.mjOBJ_ACTUATOR, name)

        self.finger_qpos, self.finger_dof, self.finger_actuators = {}, {}, {}
        self.wrist_qpos, self.wrist_dof, self.wrist_actuators, self.mocap_id = {}, {}, {}, {}
        for side, scene in self.scenes.items():
            finger_joints = [joint(f"{side}_{name}") for name in scene.kinematics.joint_names]
            wrist_joints = [joint(f"{side}_{name}") for name in scene.wrist_joint_names]
            self.finger_qpos[side] = model.jnt_qposadr[finger_joints]
            self.finger_dof[side] = model.jnt_dofadr[finger_joints]
            self.finger_actuators[side] = np.asarray(
                [actuator(f"{side}_motor_{name}") for name in scene.kinematics.joint_names]
            )
            self.wrist_qpos[side] = model.jnt_qposadr[wrist_joints]
            self.wrist_dof[side] = model.jnt_dofadr[wrist_joints]
            self.wrist_actuators[side] = np.asarray([actuator(f"{side}_motor_{name}") for name in scene.wrist_joint_names])
            stub = lookup(mujoco.mjtObj.mjOBJ_BODY, f"{side}_h2_wrist_forearm_stub")
            self.mocap_id[side] = int(model.body_mocapid[stub])
        self.wrist_kp = {side: scene.wrist_kp for side, scene in self.scenes.items()}
        self.wrist_kd = {side: scene.wrist_kd for side, scene in self.scenes.items()}

        self.object_body = lookup(mujoco.mjtObj.mjOBJ_BODY, self.object.name)
        self.object_bodies = {self.object_body, lookup(mujoco.mjtObj.mjOBJ_BODY, self.object.lid_body)}
        self.object_qpos = int(model.jnt_qposadr[joint(self.object.free_joint)])
        self.hinge_qpos = int(model.jnt_qposadr[joint(self.object.hinge_joint)])
        self.pedestal_geom = lookup(mujoco.mjtObj.mjOBJ_GEOM, "pedestal")
        ghost = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ghost")
        self.ghost_mocap = int(model.body_mocapid[ghost]) if ghost >= 0 else None
        self.pedestal_top = resting_height(self.config.rest_pose, self.object)
        # Surface points for "is the person touching the object" (object frame).
        from scipy.spatial import cKDTree

        vertices = object_vertices(self.object)
        self._surface = cKDTree(vertices[:: max(1, len(vertices) // 8000)])
        self.grip_activation = {side: 0.0 for side in self.sides}
        # Residual on the finger commands, expanded to all joints (see set_command_offset),
        # and a translation of the hand in its own frame (see set_hand_offset).
        self.command_offset = {side: np.zeros(len(self.finger_qpos[side])) for side in self.sides}
        self.hand_offset = {side: np.zeros(3) for side in self.sides}
        self.hand_anchor = {side: np.zeros(3) for side in self.sides}  # see set_hand_anchor
        # Playback: recorded frames per frame of simulated time (1 = real time, see step).
        self.rate = 1.0
        self.clock_offset = 0.0
        # Which hand a geom belongs to (by the attach prefix of its body), and which
        # finger: 0 thumb ... 4 little (Link_<finger><link>), 5 palm and wrist.
        self.geom_side: dict[int, str] = {}
        self.geom_finger: dict[int, int] = {}
        for geom_id in range(model.ngeom):
            body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])) or ""
            for side in self.sides:
                if body_name.startswith(f"{side}_") and model.geom_contype[geom_id] != 0:
                    self.geom_side[geom_id] = side
                    link = body_name.removeprefix(f"{side}_")
                    self.geom_finger[geom_id] = int(link[5]) - 1 if link.startswith("Link_") else 5
        self.object_geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in self.object_bodies]
        self.nominal_object_mass = {body: float(model.body_mass[body]) for body in self.object_bodies}
        self.nominal_object_inertia = {body: model.body_inertia[body].copy() for body in self.object_bodies}
        self.nominal_object_friction = model.geom_friction[self.object_geoms].copy()

    # --- simulation ---------------------------------------------------------
    def _targets(self, side: str, frame_float: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        last = self.frame_count - 1
        frame_float = float(np.clip(frame_float, 0.0, last))
        first = int(np.floor(frame_float))
        second = min(first + 1, last)
        fraction = frame_float - first
        open_target = (1 - fraction) * self.full_targets[side][first] + fraction * self.full_targets[side][second]
        closed = (1 - fraction) * self.closed_targets[side][first] + fraction * self.closed_targets[side][second]
        activation = self.grip_activation.get(side, 0.0)
        full = (1 - activation) * open_target + activation * closed
        if np.any(self.command_offset[side]):
            kinematics = self.scenes[side].kinematics
            full = np.clip(full + self.command_offset[side], kinematics.lower, kinematics.upper)
        wrist = (1 - fraction) * self.wrist_targets[side][first] + fraction * self.wrist_targets[side][second]
        position = (1 - fraction) * self.stub_positions[side][first] + fraction * self.stub_positions[side][second]
        quaternion = _slerp(self.stub_quaternions[side][first], self.stub_quaternions[side][second], fraction)
        if np.any(self.hand_offset[side]):
            # Move the whole arm so the hand shifts by hand_offset in its retargeted frame.
            position = position + self.hand_poses[side][first, :3, :3] @ self.hand_offset[side]
        if np.any(self.hand_anchor[side]):
            position = position + self.hand_anchor[side]
        return full, wrist, position, quaternion

    def reset(
        self,
        object_offset: tuple[float, float, float] | None = None,
        *,
        start_frame: int | None = None,
        object_pose: np.ndarray | None = None,
    ) -> None:
        """Back to ``start_frame`` (default ``config.start_frame``). ``object_pose``
        (world_from_object, 4x4) places the object there instead of at its rest
        pose; ``object_offset`` = (dx, dy, dyaw) then moves it (metres, radians
        about the vertical through its centre)."""
        mujoco.mj_resetData(self.model, self.data)
        self.grip_activation = {side: 0.0 for side in self.sides}
        self.command_offset = {side: np.zeros_like(offset) for side, offset in self.command_offset.items()}
        self.hand_offset = {side: np.zeros(3) for side in self.sides}
        self.hand_anchor = {side: np.zeros(3) for side in self.sides}
        if object_pose is not None:
            from simulation.arctic_object import matrix_to_quat

            address = self.object_qpos
            self.data.qpos[address : address + 3] = object_pose[:3, 3]
            self.data.qpos[address + 3 : address + 7] = matrix_to_quat(object_pose[:3, :3])
        if object_offset is not None:
            dx, dy, yaw = (float(value) for value in object_offset)
            address = self.object_qpos
            mujoco.mj_kinematics(self.model, self.data)
            centre = self.data.xipos[self.object_body].copy()
            c, s = np.cos(yaw), np.sin(yaw)
            turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
            position = self.data.qpos[address : address + 3].copy()
            self.data.qpos[address : address + 3] = centre + turn @ (position - centre) + np.array([dx, dy, 0.0])
            rotation = np.zeros(9)
            mujoco.mju_quat2Mat(rotation, self.data.qpos[address + 3 : address + 7])
            quaternion = np.zeros(4)
            mujoco.mju_mat2Quat(quaternion, (turn @ rotation.reshape(3, 3)).reshape(9))
            self.data.qpos[address + 3 : address + 7] = quaternion
        start = self.config.start_frame if start_frame is None else int(start_frame)
        for side in self.sides:
            full, wrist, position, quaternion = self._targets(side, start)
            self.data.qpos[self.finger_qpos[side]] = full
            self.data.qpos[self.wrist_qpos[side]] = wrist
            self.data.mocap_pos[self.mocap_id[side]] = position
            self.data.mocap_quat[self.mocap_id[side]] = quaternion
        mujoco.mj_forward(self.model, self.data)
        self.time = start / self.config.fps
        self.rate = 1.0
        self.clock_offset = 0.0

    @property
    def clock(self) -> float:
        """The recorded frame (fractional) the hands are at."""
        return self.time * self.config.fps + self.clock_offset

    def refresh(self) -> None:
        """Recompute positions, contacts and forces for the current state (they otherwise lag
        one substep behind it, as mj_step leaves them). Does not change the state."""
        mujoco.mj_forward(self.model, self.data)

    def get_state(self) -> dict[str, object]:
        """Everything needed to continue the simulation exactly from here (see set_state)."""
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, state, spec)
        return {
            "mujoco": state,
            "time": self.time,
            "rate": self.rate,
            "clock_offset": self.clock_offset,
            "grip_activation": dict(self.grip_activation),
            "command_offset": {side: value.copy() for side, value in self.command_offset.items()},
            "hand_offset": {side: value.copy() for side, value in self.hand_offset.items()},
            "hand_anchor": {side: value.copy() for side, value in self.hand_anchor.items()},
        }

    def set_state(self, snapshot: dict[str, object]) -> None:
        """Return to a ``get_state`` snapshot (same model; the object's mass and friction are not part of it).

        Exact when the snapshot was taken right after ``refresh()``: positions,
        contacts and forces, which the hands' controllers read, are recomputed
        here as they were then.
        """
        mujoco.mj_setState(self.model, self.data, snapshot["mujoco"], mujoco.mjtState.mjSTATE_INTEGRATION)
        self.refresh()
        self.time = float(snapshot["time"])
        self.rate = float(snapshot["rate"])
        self.clock_offset = float(snapshot["clock_offset"])
        self.grip_activation = dict(snapshot["grip_activation"])
        self.command_offset = {side: np.array(value) for side, value in snapshot["command_offset"].items()}
        self.hand_offset = {side: np.array(value) for side, value in snapshot["hand_offset"].items()}
        self.hand_anchor = {side: np.array(value) for side, value in snapshot["hand_anchor"].items()}

    def human_holds(self, side: str, frame: int) -> bool:
        """Whether the person's fingertips touch the simulated object in this frame."""
        frame = int(np.clip(frame, 0, len(self.human_tips[side]) - 1))
        rotation = self.data.xmat[self.object_body].reshape(3, 3)
        local = (self.human_tips[side][frame] - self.data.xpos[self.object_body]) @ rotation
        distances, _ = self._surface.query(local)
        return int(np.count_nonzero(distances < self.config.grip_distance)) >= self.config.grip_min_tips

    def _update_grip(self, frame_float: float) -> None:
        if self.config.grip == 0.0:
            return
        rate = self.config.timestep / max(self.config.grip_ramp_time, self.config.timestep)
        frame = int(round(frame_float))
        for side in self.sides:
            target = 1.0 if self.human_holds(side, frame) else 0.0
            current = self.grip_activation[side]
            self.grip_activation[side] = current + float(np.clip(target - current, -rate, rate))

    def step(self) -> None:
        data = self.data
        frame_float = self.clock
        self._update_grip(frame_float)
        for side in self.sides:
            full, wrist, position, quaternion = self._targets(side, frame_float)
            data.mocap_pos[self.mocap_id[side]] = position
            data.mocap_quat[self.mocap_id[side]] = quaternion
            finger_error = full - data.qpos[self.finger_qpos[side]]
            finger_torque = self.config.kp * finger_error - self.config.kd * data.qvel[self.finger_dof[side]]
            ranges = self.model.actuator_ctrlrange[self.finger_actuators[side]]
            data.ctrl[self.finger_actuators[side]] = np.clip(finger_torque, ranges[:, 0], ranges[:, 1])
            wrist_torque = (
                self.wrist_kp[side] * (wrist - data.qpos[self.wrist_qpos[side]])
                - self.wrist_kd[side] * data.qvel[self.wrist_dof[side]]
                + data.qfrc_bias[self.wrist_dof[side]]
            )
            ranges = self.model.actuator_ctrlrange[self.wrist_actuators[side]]
            data.ctrl[self.wrist_actuators[side]] = np.clip(wrist_torque, ranges[:, 0], ranges[:, 1])
        mujoco.mj_step(self.model, data)
        self.time += self.config.timestep
        if self.rate != 1.0:
            # The hands follow the recording at ``rate`` times real speed (offset exactly 0 at rate 1).
            self.clock_offset += (self.rate - 1.0) * self.config.timestep * self.config.fps

    def object_state(self) -> tuple[np.ndarray, np.ndarray, float]:
        com = self.data.subtree_com[self.object_body].copy()
        quaternion = self.data.qpos[self.object_qpos + 3 : self.object_qpos + 7].copy()
        return com, quaternion, float(self.data.qpos[self.hinge_qpos])

    def set_command_offset(self, side: str, offset: np.ndarray) -> None:
        """Add ``offset`` (16, radians, q_ref order) to the hand's finger commands until changed.

        The passive distal joints get PASSIVE_RATIO of their PIP offset, as the
        retargeter's commands do; the sum is clipped to the joint limits.
        """
        from retargeter.dex5_hand import PASSIVE_RATIO

        kinematics = self.scenes[side].kinematics
        offset = np.asarray(offset, dtype=np.float64).reshape(16)
        full = np.zeros(len(kinematics.joint_names))
        full[kinematics.command_indices] = offset
        for passive, active in kinematics.passive_pairs:
            full[passive] = PASSIVE_RATIO * full[active]
        self.command_offset[side] = full

    def set_hand_offset(self, side: str, offset: np.ndarray) -> None:
        """Shift the hand by ``offset`` (3, metres) in its retargeted base frame until changed."""
        self.hand_offset[side] = np.asarray(offset, dtype=np.float64).reshape(3)

    def set_hand_anchor(self, side: str, offset: np.ndarray) -> None:
        """Move the hand's whole retargeted trajectory by ``offset`` (3, metres, world frame) until changed:
        re-anchor it to where the object really is, not where the person's was."""
        self.hand_anchor[side] = np.asarray(offset, dtype=np.float64).reshape(3)

    def command_positions(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """(16,) positions and velocities of the hand's commanded finger joints."""
        indices = self.scenes[side].kinematics.command_indices
        return self.data.qpos[self.finger_qpos[side][indices]].copy(), self.data.qvel[self.finger_dof[side][indices]].copy()

    def hand_pose(self, side: str) -> np.ndarray:
        """4x4 world pose of the simulated Dex5 base."""
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_dex5_base")
        pose = np.eye(4)
        pose[:3, :3] = self.data.xmat[body].reshape(3, 3)
        pose[:3, 3] = self.data.xpos[body]
        return pose

    def object_pose(self) -> np.ndarray:
        """4x4 world pose of the object's bottom part, at its centre of mass."""
        pose = np.eye(4)
        pose[:3, :3] = self.data.xmat[self.object_body].reshape(3, 3)
        pose[:3, 3] = self.data.xipos[self.object_body]
        return pose

    def object_velocity(self) -> np.ndarray:
        """(6,) angular then linear velocity of the object's bottom part, world frame."""
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.object_body, velocity, 0
        )
        return velocity

    def finger_forces(self, side: str) -> np.ndarray:
        """(6,) normal force (N) the hand presses on the object: thumb ... little, palm."""
        forces = np.zeros(6)
        wrench = np.zeros(6)
        model = self.model
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geoms = (int(contact.geom1), int(contact.geom2))
            touches_object = [int(model.geom_bodyid[geom]) in self.object_bodies for geom in geoms]
            if not any(touches_object):
                continue
            other = geoms[1] if touches_object[0] else geoms[0]
            if self.geom_side.get(other) != side:
                continue
            mujoco.mj_contactForce(model, self.data, index, wrench)
            forces[self.geom_finger[other]] += abs(wrench[0])
        return forces

    def set_object_physics(self, *, mass: float | None = None, friction: float | None = None) -> None:
        """Total object mass (kg, split like the nominal) and sliding friction of its geoms."""
        model = self.model
        nominal_total = sum(self.nominal_object_mass.values())
        for body in self.object_bodies:
            scale = 1.0 if mass is None else float(mass) / nominal_total
            model.body_mass[body] = self.nominal_object_mass[body] * scale
            model.body_inertia[body] = self.nominal_object_inertia[body] * scale
        model.geom_friction[self.object_geoms] = self.nominal_object_friction
        if friction is not None:
            model.geom_friction[self.object_geoms, 0] = float(friction)

    def contact_counts(self) -> tuple[dict[str, int], bool]:
        counts = {side: 0 for side in self.sides}
        pedestal = False
        model = self.model
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            geoms = (int(contact.geom1), int(contact.geom2))
            touches_object = [int(model.geom_bodyid[geom]) in self.object_bodies for geom in geoms]
            if not any(touches_object):
                continue
            other = geoms[1] if touches_object[0] else geoms[0]
            if other == self.pedestal_geom:
                pedestal = True
            elif other in self.geom_side:
                counts[self.geom_side[other]] += 1
        return counts, pedestal

    def robot_keypoints(self, side: str) -> np.ndarray:
        """(21, 3) world positions of the simulated Dex5's keypoints (``retargeter/dex5_hand.py``)."""
        from retargeter.dex5_hand import FINGERS, KEYPOINT_LINK_IDS, TIP_KEYPOINTS, Dex5Hand

        if not hasattr(self, "_overlay_hands"):
            self._overlay_hands = {}
            for name in self.sides:
                hand = Dex5Hand(name)
                human = self.human_keypoints[name]
                knuckles = human[:, [5, 9, 13, 17]].mean(axis=1)
                hand.wrist_distance = float(np.median(np.linalg.norm(human[:, 0] - knuckles, axis=1)))
                self._overlay_hands[name] = hand
        hand = self._overlay_hands[side]
        model, data = self.model, self.data
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_dex5_base")
        wrist = hand.palm_centre_line - np.array([0.0, hand.wrist_distance, 0.0])
        points = [data.xpos[base] + data.xmat[base].reshape(3, 3) @ wrist]
        for keypoint, link_id in enumerate(KEYPOINT_LINK_IDS[1:], start=1):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_Link_{link_id}{hand.suffix}")
            offset = hand.tip_offsets[FINGERS[(keypoint - 1) // 4]] if keypoint in TIP_KEYPOINTS else np.zeros(3)
            points.append(data.xpos[body] + data.xmat[body].reshape(3, 3) @ offset)
        return np.asarray(points)

    def draw_keypoints(self, user_scene, frame: int) -> None:
        """The person's keypoints of ``frame`` and the simulated Dex5's, into a MuJoCo scene."""
        from retargeter.arctic_to_dex5 import draw_keypoints

        for side in self.sides:
            human = self.human_keypoints[side][int(np.clip(frame, 0, len(self.human_keypoints[side]) - 1))]
            draw_keypoints(user_scene, human, self.robot_keypoints(side))

    def close(self) -> None:
        for scene in self.scenes.values():
            scene.close()
        self._directory.cleanup()


def _camera(scene: ArcticGrabScene) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    vertices = object_vertices(scene.object) @ scene.config.rest_pose[:3, :3].T + scene.config.rest_pose[:3, 3]
    camera.lookat[:] = vertices.mean(axis=0) + np.array([0.0, 0.06, 0.12])
    camera.distance = 1.15
    camera.azimuth = -90.0  # from the person's side (+y), looking along -y like the ARCTIC head camera
    camera.elevation = -30.0
    return camera


def run(
    retarget_dir: Path,
    config: GrabConfig,
    *,
    viewer: bool = False,
    video: Path | None = None,
    snapshots: Path | None = None,
    snapshot_frames: tuple[int, ...] = (30, 46, 64, 150, 300, 450),
    compare_dir: Path | None = None,
    image_dir: Path = PROJECT_ROOT / "data",
    progress: bool = True,
    keypoints: bool = False,
) -> GrabResult:
    """Simulate the grab. ``compare_dir`` gets, for each of the object's ARCTIC
    photos in ``image_dir`` (``config.photos``; ``00069.jpg`` = frame 68), the
    photo beside the simulation rendered from that frame's head camera.
    ``keypoints`` draws the person's keypoints and the Dex5's in the viewer
    and the video (``retargeter.arctic_to_dex5.draw_keypoints``)."""
    name = config.object_config.name
    compare_photos: dict[int, Path] = {}
    if compare_dir is not None:
        for photo_name in config.photos:
            photo = Path(image_dir) / photo_name
            if photo.is_file():
                compare_photos[int(photo.stem) - 1] = photo
        if not compare_photos:
            print(f"--compare: no ARCTIC photos of this {name} sequence in {image_dir}")
        with np.load(config.sequence_path) as archive:
            cameras = (archive["cam_R"], archive["cam_T"], archive["K"])
    scene = ArcticGrabScene(retarget_dir, config)
    try:
        scene.reset()
        end = scene.frame_count - 1 if config.end_frame is None else min(config.end_frame, scene.frame_count - 1)
        steps_per_frame = int(round(1.0 / (config.fps * config.timestep)))
        rest_com, _, _ = scene.object_state()
        keys = ("t", "frame", "pos", "quat", "hinge", "right", "left", "pedestal", "grip_right", "grip_left")
        records: dict[str, list] = {key: [] for key in keys}
        writer = renderer = handle = None
        camera = _camera(scene)
        if video is not None or snapshots is not None:
            renderer = mujoco.Renderer(scene.model, height=720, width=1280)
        if video is not None:
            import cv2

            video.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), config.fps, (1280, 720))
        if viewer:
            from mujoco import viewer as mujoco_viewer

            handle = mujoco_viewer.launch_passive(scene.model, scene.data)
            handle.cam.lookat[:] = camera.lookat
            handle.cam.distance = camera.distance
            handle.cam.azimuth = camera.azimuth
            handle.cam.elevation = camera.elevation
        wall_start = time.perf_counter()
        for frame in range(config.start_frame, end + 1):
            for _ in range(steps_per_frame):
                scene.step()
            com, quaternion, hinge = scene.object_state()
            counts, pedestal = scene.contact_counts()
            counts = {side: counts.get(side, 0) for side in SIDES}
            for key, value in zip(
                keys,
                (
                    scene.time,
                    frame,
                    com,
                    quaternion,
                    hinge,
                    counts["right"],
                    counts["left"],
                    pedestal,
                    scene.grip_activation.get("right", 0.0),
                    scene.grip_activation.get("left", 0.0),
                ),
            ):
                records[key].append(value)
            if renderer is not None and (writer is not None or frame in snapshot_frames):
                renderer.update_scene(scene.data, camera)
                if keypoints:
                    scene.draw_keypoints(renderer.scene, frame)
                image = renderer.render()
                if writer is not None:
                    import cv2

                    writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                if snapshots is not None and frame in snapshot_frames:
                    from simulation.arctic_object import write_png

                    write_png(snapshots / f"frame_{frame:04d}.png", image)
            if frame in compare_photos:
                _save_comparison(scene, compare_photos[frame], cameras, frame, compare_dir)
            if handle is not None:
                if not handle.is_running():
                    break
                if keypoints:
                    with handle.lock():
                        handle.user_scn.ngeom = 0
                        scene.draw_keypoints(handle.user_scn, frame)
                handle.sync()
                # Play no faster than real time.
                lag = (frame - config.start_frame + 1) / config.fps - (time.perf_counter() - wall_start)
                if lag > 0:
                    time.sleep(lag)
            if progress and frame % 50 == 0:
                print(
                    f"frame {frame:4d}: {name} lift {(com[2] - rest_com[2]) * 100:6.1f} cm, "
                    f"hinge {np.degrees(hinge):5.1f} deg, contacts right {counts['right']:2d} left {counts['left']:2d}, "
                    f"grip {scene.grip_activation.get('right', 0.0):.1f}/{scene.grip_activation.get('left', 0.0):.1f}"
                    f"{', on pedestal' if pedestal else ''}",
                    flush=True,
                )
        if writer is not None:
            writer.release()
        if renderer is not None:
            renderer.close()
        if handle is not None:
            if handle.is_running():
                print("finished: the viewer stays open on the last frame until you close it", flush=True)
            while handle.is_running():
                handle.sync()
                time.sleep(1.0 / 30.0)
            handle.close()
        pedestal_top = scene.pedestal_top
    finally:
        scene.close()

    positions = np.asarray(records["pos"])
    lift = positions[:, 2] - rest_com[2]
    pedestal = np.asarray(records["pedestal"], dtype=bool)
    contacts = {side: np.asarray(records[side]) for side in SIDES}
    lifted = (lift > LIFT_THRESHOLD) & ~pedestal
    both_hands = (contacts["right"] > 0) & (contacts["left"] > 0)
    any_hand = (contacts["right"] > 0) | (contacts["left"] > 0)
    frames = np.asarray(records["frame"])
    fell = positions[:, 2] < pedestal_top - 0.05
    summary = {
        "object": name,
        "frames": int(len(frames)),
        "max_lift_cm": float(lift.max() * 100),
        "lifted_frames": int(lifted.sum()),
        "lifted_frame_range": [int(frames[lifted].min()), int(frames[lifted].max())] if lifted.any() else None,
        "lifted_by_hand_frames": {
            side: int((lifted & (contacts[side] > 0) & (contacts[other] == 0)).sum())
            for side, other in (("right", "left"), ("left", "right"))
        },
        "first_contact_frame": int(frames[any_hand][0]) if any_hand.any() else None,
        "both_hands_contact_frames": int(both_hands.sum()),
        "first_both_hands_contact_frame": int(frames[both_hands][0]) if both_hands.any() else None,
        "max_hinge_deg": float(np.degrees(np.max(records["hinge"]))),
        "dropped_below_pedestal": bool(fell.any()),
        "first_drop_frame": int(frames[fell][0]) if fell.any() else None,
        "final_com": positions[-1].tolist(),
        "rest_com": rest_com.tolist(),
        "squeeze_m": config.squeeze,
        "grip_rad": config.grip,
        "finger_kp": config.kp,
        "finger_torque_limit_nm": config.torque_limit,
        "mass_kg": config.object_config.base_mass + config.object_config.lid_mass,
    }
    return GrabResult(
        times=np.asarray(records["t"]),
        frames=frames,
        object_position=positions,
        object_quaternion=np.asarray(records["quat"]),
        hinge_angle=np.asarray(records["hinge"]),
        contacts=contacts,
        grip_activation={side: np.asarray(records[f"grip_{side}"]) for side in SIDES},
        pedestal_contact=pedestal,
        summary=summary,
    )


def _save_comparison(scene: ArcticGrabScene, photo_path: Path, cameras, frame: int, directory: Path) -> None:
    from PIL import Image

    from simulation.arctic_object import write_png

    cam_r, cam_t, intrinsics = cameras
    photo = np.asarray(Image.open(photo_path).convert("RGB"))
    height, width = photo.shape[:2]
    render = camera_render(scene.model, scene.data, cam_r[frame], cam_t[frame], intrinsics, width, height)
    write_png(directory / f"compare_{frame:04d}.png", np.concatenate([photo, render], axis=1))


def save_result(result: GrabResult, directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / "object_trajectory.npz",
        times=result.times,
        frames=result.frames,
        com=result.object_position,
        quat_wxyz=result.object_quaternion,
        hinge_angle=result.hinge_angle,
        right_contacts=result.contacts["right"],
        left_contacts=result.contacts["left"],
        right_grip=result.grip_activation["right"],
        left_grip=result.grip_activation["left"],
        pedestal_contact=result.pedestal_contact,
    )
    path = directory / "grab_summary.json"
    path.write_text(json.dumps(result.summary, indent=2), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Dex5 hands on H2 wrists grab an ARCTIC object in MuJoCo.")
    parser.add_argument("--object", choices=sorted(OBJECT_MODULES), default="laptop")
    parser.add_argument("--retarget-dir", type=Path, default=None, help="Folder with right/ and left/ (default: the object's).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Default: output/<object>_grab.")
    parser.add_argument("--viewer", action="store_true", help="Watch the simulation (real time at most).")
    parser.add_argument(
        "--keypoints",
        action="store_true",
        help="Draw the person's keypoints (red tips, blue joints) and the Dex5's (green tips, yellow joints).",
    )
    parser.add_argument("--video", type=Path, default=None, help="Write an MP4 of the run.")
    parser.add_argument("--snapshots", action="store_true", help="Write PNGs of a few key frames to --output-dir.")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="For each ARCTIC photo of the sequence in data/ (00069.jpg = frame 68): photo | simulation, head camera.",
    )
    parser.add_argument("--squeeze", type=float, default=None, help="Extra palm-to-palm closing in metres.")
    parser.add_argument(
        "--grip", type=float, default=None, help="Extra finger flexion (rad) while the person touches the object; 0 = off."
    )
    parser.add_argument("--kp", type=float, default=None, help="Finger PD stiffness (bottle experiments: 8).")
    parser.add_argument("--kd", type=float, default=None)
    parser.add_argument("--torque-limit", type=float, default=None, help="Finger motor limit, N m (bottle experiments: 0.1).")
    parser.add_argument("--mass", type=float, default=None, help="Total object mass in kg (split as in the object's config).")
    parser.add_argument("--friction", type=float, default=None, help="Sliding friction of the object.")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()
    module = object_module(args.object)
    overrides = {
        key: value
        for key, value in (
            ("squeeze", args.squeeze),
            ("grip", args.grip),
            ("kp", args.kp),
            ("kd", args.kd),
            ("torque_limit", args.torque_limit),
        )
        if value is not None
    }
    object_config = module.config()
    if args.mass is not None:
        if args.mass <= 0:
            parser.error("--mass must be positive")
        share = object_config.base_mass / (object_config.base_mass + object_config.lid_mass)
        object_config = replace(object_config, base_mass=share * args.mass, lid_mass=(1 - share) * args.mass)
    if args.friction is not None:
        if args.friction <= 0:
            parser.error("--friction must be positive")
        object_config = replace(object_config, friction=(args.friction, 0.02, 0.001))
    config = grab_config(
        args.object,
        object_config=object_config,
        fps=args.fps,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        **overrides,
    )
    output_dir = args.output_dir or PROJECT_ROOT / "output" / f"{args.object}_grab"
    result = run(
        args.retarget_dir or module.RETARGET_DIR,
        config,
        viewer=args.viewer,
        keypoints=args.keypoints,
        video=args.video,
        snapshots=output_dir / "snapshots" if args.snapshots else None,
        compare_dir=output_dir / "compare" if args.compare else None,
    )
    summary_path = save_result(result, output_dir)
    print(json.dumps(result.summary, indent=2))
    print(f"summary: {summary_path}")
    if args.video is not None:
        print(f"video: {args.video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
