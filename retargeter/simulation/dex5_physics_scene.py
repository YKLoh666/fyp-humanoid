from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from retargeter.dex5_hand import FINGERS as FINGER_NAMES, Dex5Hand, read_binary_stl
from retargeter.h2_wrist import H2_RIGHT_WRIST, H2WristKinematics, H2WristModel, h2_wrist_model
from simulation.mujoco_dex5_qref_test import load_dex5_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEX5_URDF = PROJECT_ROOT / "assets" / "robots" / "Dex5-1P" / "R" / "Dex5-URDF-R.urdf"
DEFAULT_LEFT_URDF = PROJECT_ROOT / "assets" / "robots" / "Dex5-1P" / "L" / "Dex5-URDF-L.urdf"
DEFAULT_HAND_POSITION = (-0.080, 0.005, 0.018)
DEFAULT_HAND_QUATERNION = (0.5, -0.5, -0.5, -0.5)
DEFAULT_BASE_LIFT_HEIGHT = 0.12
DEFAULT_BASE_LIFT_SPEED = 0.02
DEFAULT_BASE_LIFT_KP = 400.0
DEFAULT_BASE_LIFT_KD = 30.0
DEFAULT_BASE_LIFT_FORCE_LIMIT = 20.0
DEFAULT_BASE_LIFT_COMPLETION_TOLERANCE = 0.005
# The H2 wrist (1.59 kg) plus the compiled hand (about 1.45 kg with full meshes,
# whose palm mass comes from the mesh volume) weigh about 3 kg (30 N): the 20 N
# lift motor cannot carry them, so wrist scenes need this limit.
DEFAULT_WRIST_BASE_LIFT_FORCE_LIMIT = 60.0
DEFAULT_WRIST_KP = (60.0, 60.0, 60.0)
DEFAULT_WRIST_KD = (3.0, 3.0, 3.0)
# Wrist geoms collide with the bottle only (bottle contype 2): not with the
# hand (contype 1 / conaffinity 2), the floor or support (4 / 2), or each other.
WRIST_COLLISION_CONTYPE = 8
WRIST_COLLISION_CONAFFINITY = 2
WRIST_COLLISION_PREFIX = "h2_wrist_collision_"


@dataclass(frozen=True)
class SceneConfig:
    urdf_path: Path = DEFAULT_DEX5_URDF
    simplified: bool = False
    # Root +X is the installed right-URDF thumb direction. This WXYZ rotation
    # maps it to world +Z while keeping root +Z, the palm normal, facing +Y.
    # The translated base keeps the bottle's original hand-frame grasp offset.
    hand_position: tuple[float, float, float] = DEFAULT_HAND_POSITION
    hand_quaternion: tuple[float, float, float, float] = DEFAULT_HAND_QUATERNION
    movable_base: bool = False
    base_lift_height: float = DEFAULT_BASE_LIFT_HEIGHT
    base_lift_speed: float = DEFAULT_BASE_LIFT_SPEED
    base_lift_kp: float = DEFAULT_BASE_LIFT_KP
    base_lift_kd: float = DEFAULT_BASE_LIFT_KD
    base_lift_force_limit: float = DEFAULT_BASE_LIFT_FORCE_LIMIT
    base_lift_completion_tolerance: float = DEFAULT_BASE_LIFT_COMPLETION_TOLERANCE
    bottle_position: tuple[float, float, float] = (0.01, 0.035, 0.01)
    bottle_quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    bottle_radius: float = 0.024
    bottle_height: float = 0.120
    bottle_mass: float = 0.060
    bottle_support: bool = True
    support_radius: float = 0.120
    support_half_height: float = 0.005
    friction: tuple[float, float, float] = (1.2, 0.02, 0.001)
    sliding_friction: float | None = None
    floor_z: float = -0.080
    gravity: float = -9.81
    timestep: float = 0.001
    torque_limit: float = 0.1
    joint_damping: float = 0.05
    joint_armature: float = 0.001
    solver_iterations: int = 100
    # Unitree H2 3-DOF wrist (right or left, matching the hand) between a forearm stub and the Dex5 base
    # (retargeter/h2_wrist.py). The stub is placed so that at wrist angles of
    # zero the Dex5 base lands exactly at hand_position / hand_quaternion.
    wrist: bool = False
    wrist_kp: tuple[float, float, float] = DEFAULT_WRIST_KP
    wrist_kd: tuple[float, float, float] = DEFAULT_WRIST_KD
    # None uses the H2 URDF efforts (60, 10, 10 N m).
    wrist_torque_limit: tuple[float, float, float] | None = None
    # Adds MuJoCo's bias force (gravity and Coriolis) to the wrist PD torque.
    wrist_gravity_compensation: bool = True
    wrist_joint_damping: float = 0.1
    wrist_joint_armature: float = 0.01
    wrist_collision: bool = True


@dataclass(frozen=True)
class WristTelemetry:
    target: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    torque: np.ndarray
    bias_compensation: np.ndarray
    error: np.ndarray
    saturated_count: int
    limit_hit_count: int


@dataclass(frozen=True)
class ControllerTelemetry:
    target: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    torque: np.ndarray
    error: np.ndarray
    saturated_count: int
    limit_hit_count: int


@dataclass(frozen=True)
class BaseLiftTelemetry:
    target_position: float
    target_velocity: float
    position: float
    velocity: float
    force: float
    gravity_compensation: float
    saturated: bool


@dataclass(frozen=True)
class ContactMetrics:
    contact_count: int
    finger_contacts: dict[str, int]
    palm_contacts: int
    thumb_contact: bool
    total_normal_force: float
    total_tangential_force: float
    maximum_penetration: float
    floor_contact: bool
    support_contact: bool
    locations: tuple[tuple[float, float, float], ...]
    # Wrist-to-bottle contacts. They are not part of contact_count or the
    # forces above, so grasp predicates only see the hand.
    wrist_contacts: int = 0


@dataclass(frozen=True)
class BottleState:
    position: np.ndarray
    quaternion: np.ndarray
    linear_velocity: np.ndarray
    angular_velocity: np.ndarray
    distance_to_hand: float


def _format_vector(values: tuple[float, ...]) -> str:
    return " ".join(f"{value:.9g}" for value in values)


def _validate_config(config: SceneConfig) -> None:
    if not Path(config.urdf_path).is_file():
        raise FileNotFoundError(f"Dex5 URDF does not exist: {config.urdf_path}")
    for name in (
        "bottle_radius",
        "bottle_height",
        "bottle_mass",
        "support_radius",
        "support_half_height",
        "timestep",
        "torque_limit",
        "base_lift_height",
        "base_lift_speed",
        "base_lift_kp",
        "base_lift_force_limit",
        "base_lift_completion_tolerance",
    ):
        if getattr(config, name) <= 0:
            raise ValueError(f"{name} must be positive")
    for name in ("joint_damping", "joint_armature", "base_lift_kd"):
        if getattr(config, name) < 0:
            raise ValueError(f"{name} must be nonnegative")
    if config.gravity >= 0:
        raise ValueError("gravity must be negative")
    if config.solver_iterations <= 0:
        raise ValueError("solver_iterations must be positive")
    if len(config.friction) != 3 or any(value <= 0 for value in config.friction):
        raise ValueError("friction must contain three positive values")
    if config.sliding_friction is not None and config.sliding_friction <= 0:
        raise ValueError("sliding_friction must be positive when configured")
    for name in ("hand_quaternion", "bottle_quaternion"):
        quaternion = np.asarray(getattr(config, name), dtype=np.float64)
        if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
            raise ValueError(f"{name} must contain four finite WXYZ values")
        if np.linalg.norm(quaternion) < 1e-8:
            raise ValueError(f"{name} must have nonzero length")
    if config.wrist:
        for name in ("wrist_kp", "wrist_kd"):
            values = np.asarray(getattr(config, name), dtype=np.float64)
            if values.shape != (3,) or not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must contain three finite values")
        if np.any(np.asarray(config.wrist_kp) <= 0) or np.any(np.asarray(config.wrist_kd) < 0):
            raise ValueError("wrist_kp must be positive and wrist_kd nonnegative")
        if config.wrist_torque_limit is not None:
            limits = np.asarray(config.wrist_torque_limit, dtype=np.float64)
            if limits.shape != (3,) or np.any(~np.isfinite(limits)) or np.any(limits <= 0):
                raise ValueError("wrist_torque_limit must contain three positive values")
        if config.wrist_joint_damping < 0 or config.wrist_joint_armature < 0:
            raise ValueError("wrist_joint_damping and wrist_joint_armature must be nonnegative")


def _format_precise(values: tuple[float, ...] | np.ndarray) -> str:
    """Full double precision, for poses that tests compare to 1e-9."""
    return " ".join(f"{float(value):.17g}" for value in values)


def wrist_torque_limits(config: SceneConfig, model: H2WristModel = H2_RIGHT_WRIST) -> np.ndarray:
    if config.wrist_torque_limit is None:
        return model.effort.copy()
    return np.asarray(config.wrist_torque_limit, dtype=np.float64)


def _wrist_mesh_name(link_name: str) -> str:
    return f"h2_{link_name}"


def _add_wrist_assets(root: ET.Element, config: SceneConfig, model: H2WristModel) -> None:
    if config.simplified:
        return
    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(1, asset)
    for link in model.links:
        mesh_path = model.mesh_dir / link.mesh_file
        if not mesh_path.is_file():
            raise FileNotFoundError(f"H2 wrist mesh does not exist: {mesh_path}")
        ET.SubElement(asset, "mesh", {"name": _wrist_mesh_name(link.name), "file": mesh_path.as_posix()})


def _wrist_link_box(model: H2WristModel, link_name: str) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half sizes of a link mesh's bounding box (simplified scenes)."""
    link = next(item for item in model.links if item.name == link_name)
    vertices = np.asarray(read_binary_stl(model.mesh_dir / link.mesh_file), dtype=np.float64)
    lower = vertices.min(axis=0)
    upper = vertices.max(axis=0)
    return (lower + upper) * 0.5, (upper - lower) * 0.5


def _build_wrist_chain(
    config: SceneConfig,
    hand_base: ET.Element,
    *,
    stub_position: np.ndarray,
    stub_quaternion: np.ndarray,
    model: H2WristModel = H2_RIGHT_WRIST,
) -> ET.Element:
    """Forearm stub -> roll -> pitch -> yaw -> Dex5 base; returns the stub body."""
    hand_base.set("pos", _format_precise(model.mount_xyz))
    hand_base.set("quat", _format_precise(_normalize_quaternion(model.mount_quat_wxyz)))

    stub = ET.Element(
        "body",
        {
            "name": "h2_wrist_forearm_stub",
            "pos": _format_precise(stub_position),
            "quat": _format_precise(stub_quaternion),
        },
    )
    ET.SubElement(stub, "inertial", {"pos": "0 0 0", "mass": "0.001", "diaginertia": "1e-6 1e-6 1e-6"})
    parent = stub
    for joint, link in zip(model.joints, model.links):
        body = ET.SubElement(parent, "body", {"name": link.name, "pos": _format_precise(joint.origin_xyz)})
        ET.SubElement(
            body,
            "inertial",
            {
                "pos": _format_precise(link.com),
                "mass": f"{link.mass:.17g}",
                "fullinertia": _format_precise(link.fullinertia),
            },
        )
        ET.SubElement(
            body,
            "joint",
            {
                "name": joint.name,
                "type": "hinge",
                "axis": _format_precise(joint.axis),
                "limited": "true",
                "range": _format_precise((joint.lower, joint.upper)),
                "damping": str(config.wrist_joint_damping),
                "armature": str(config.wrist_joint_armature),
            },
        )
        short_name = link.name.removeprefix(f"{model.side}_wrist_").removesuffix("_link")
        if config.simplified:
            centre, half_size = _wrist_link_box(model, link.name)
            shape = {"type": "box", "pos": _format_precise(centre), "size": _format_precise(half_size)}
        else:
            shape = {"type": "mesh", "mesh": _wrist_mesh_name(link.name)}
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"h2_wrist_visual_{short_name}",
                **shape,
                "contype": "0",
                "conaffinity": "0",
                "group": "1",
                "density": "0",
                "rgba": "0.18 0.19 0.21 1",
            },
        )
        if config.wrist_collision and link.collision:
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"{WRIST_COLLISION_PREFIX}{short_name}",
                    **shape,
                    "contype": str(WRIST_COLLISION_CONTYPE),
                    "conaffinity": str(WRIST_COLLISION_CONAFFINITY),
                    "condim": "4",
                    "friction": _format_vector(config.friction),
                    "group": "3",
                    "density": "0",
                    "rgba": "0.18 0.19 0.21 0.3",
                },
            )
        parent = body
    parent.append(hand_base)
    return stub


def _normalize_quaternion(values: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    quaternion = np.asarray(values, dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    return tuple(float(value) for value in quaternion)


def _prepare_hand(
    root: ET.Element,
    config: SceneConfig,
    wrist_model: H2WristModel = H2_RIGHT_WRIST,
) -> None:
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("fusestatic", "false")

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("gravity", f"0 0 {config.gravity}")
    option.set("timestep", str(config.timestep))
    option.set("integrator", "implicitfast")
    option.set("solver", "Newton")
    option.set("iterations", str(config.solver_iterations))
    option.set("cone", "elliptic")

    for joint in root.findall(".//joint"):
        joint.set("damping", str(config.joint_damping))
        joint.set("armature", str(config.joint_armature))

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Converted Dex5 XML does not contain a worldbody")

    collision_index = 0
    for geom in worldbody.findall(".//geom"):
        if int(geom.get("contype", "1")) == 0:
            continue
        geom.set("name", f"dex5_collision_{collision_index}")
        geom.set("contype", "1")
        geom.set("conaffinity", "2")
        geom.set("condim", "4")
        geom.set("friction", _format_vector(config.friction))
        collision_index += 1

    hand_elements = [element for element in list(worldbody) if element.tag in {"body", "geom"}]
    if not hand_elements:
        raise ValueError("Converted Dex5 XML does not contain hand bodies or geoms")
    hand_base_attributes = {
        "name": "dex5_base",
        "quat": _format_vector(_normalize_quaternion(config.hand_quaternion)),
    }
    if not config.movable_base:
        hand_base_attributes["pos"] = _format_vector(config.hand_position)
    hand_base = ET.Element("body", hand_base_attributes)
    for element in hand_elements:
        worldbody.remove(element)
        hand_base.append(element)
    # The body that the lift carriage (or the world) carries.
    mounted_body = hand_base
    if config.wrist:
        _add_wrist_assets(root, config, wrist_model)
        stub_position, stub_quaternion = H2WristKinematics(wrist_model).forearm_pose_for_hand(
            config.hand_position,
            _normalize_quaternion(config.hand_quaternion),
        )
        if config.movable_base:
            # The carriage sits at hand_position, so the stub is placed relative to it.
            stub_position = stub_position - np.asarray(config.hand_position, dtype=np.float64)
        mounted_body = _build_wrist_chain(
            config,
            hand_base,
            stub_position=stub_position,
            stub_quaternion=stub_quaternion,
            model=wrist_model,
        )
    if config.movable_base:
        lift_carriage = ET.Element(
            "body",
            {
                "name": "dex5_lift_carriage",
                "pos": _format_vector(config.hand_position),
            },
        )
        ET.SubElement(
            lift_carriage,
            "inertial",
            {
                "pos": "0 0 0",
                "mass": "0.001",
                "diaginertia": "1e-6 1e-6 1e-6",
            },
        )
        ET.SubElement(
            lift_carriage,
            "joint",
            {
                "name": "dex5_base_lift_joint",
                "type": "slide",
                "axis": "0 0 1",
                "limited": "true",
                "range": f"0 {config.base_lift_height}",
                "damping": str(config.base_lift_kd),
            },
        )
        lift_carriage.append(mounted_body)
        worldbody.insert(0, lift_carriage)
    else:
        worldbody.insert(0, mounted_body)

    for finger in FINGER_NAMES:
        ET.SubElement(
            worldbody,
            "site",
            {
                "name": f"target_{finger}",
                "type": "sphere",
                "pos": "0 0 0",
                "size": "0.003",
                "rgba": "0.95 0.15 0.10 0.8",
                "group": "3",
            },
        )


def _add_floor_and_bottle(root: ET.Element, config: SceneConfig) -> None:
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("MuJoCo XML does not contain a worldbody")
    friction = _format_vector(config.friction)
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "pos": f"0 0 {config.floor_z}",
            "size": "0.4 0.4 0.02",
            "rgba": "0.20 0.22 0.25 1",
            "friction": friction,
            "contype": "4",
            "conaffinity": "2",
            "condim": "4",
        },
    )
    if config.bottle_support:
        bottle_bottom = config.bottle_position[2] - config.bottle_height * 0.5
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": "bottle_support",
                "type": "cylinder",
                "pos": _format_vector(
                    (
                        config.bottle_position[0],
                        config.bottle_position[1],
                        bottle_bottom - config.support_half_height,
                    )
                ),
                "size": _format_vector((config.support_radius, config.support_half_height)),
                "rgba": "0.30 0.34 0.38 1",
                "friction": friction,
                "contype": "4",
                "conaffinity": "2",
                "condim": "4",
            },
        )

    bottle = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "grasp_object",
            "pos": _format_vector(config.bottle_position),
            "quat": _format_vector(_normalize_quaternion(config.bottle_quaternion)),
        },
    )
    ET.SubElement(bottle, "freejoint", {"name": "object_freejoint"})

    radius = config.bottle_radius
    half_height = config.bottle_height * 0.5
    neck_radius = radius * 0.45
    neck_half_height = config.bottle_height * 0.125
    bottle_geometries = (
        ("bottle_body", "cylinder", (radius, half_height), (0.0, 0.0, 0.0), 0.74, "0.55 0.82 0.95 0.72"),
        ("bottle_shoulder", "sphere", (radius,), (0.0, 0.0, half_height), 0.10, "0.55 0.82 0.95 0.65"),
        (
            "bottle_neck",
            "cylinder",
            (neck_radius, neck_half_height),
            (0.0, 0.0, half_height + neck_half_height),
            0.11,
            "0.55 0.82 0.95 0.82",
        ),
        (
            "bottle_cap",
            "cylinder",
            (neck_radius * 1.15, config.bottle_height * 0.04),
            (0.0, 0.0, half_height + 2.1 * neck_half_height),
            0.05,
            "0.08 0.20 0.85 1",
        ),
    )
    for name, geom_type, size, position, mass_ratio, rgba in bottle_geometries:
        ET.SubElement(
            bottle,
            "geom",
            {
                "name": name,
                "type": geom_type,
                "size": _format_vector(size),
                "pos": _format_vector(position),
                "mass": str(config.bottle_mass * mass_ratio),
                "rgba": rgba,
                "friction": friction,
                "contype": "2",
                "conaffinity": "5",
                "condim": "4",
                "solref": "0.004 1",
                "solimp": "0.95 0.99 0.001",
            },
        )


# MuJoCo defaults for geoms that do not set these attributes.
_DEFAULT_SOLREF = (0.02, 1.0)
_DEFAULT_SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)


def _geom_vector(geom: ET.Element, name: str, default: tuple[float, ...]) -> tuple[float, ...]:
    """Read a geom attribute, filling missing trailing values from the default."""
    values = [float(part) for part in geom.attrib.get(name, "").split()]
    return tuple(values) + tuple(default[len(values):])


def _mixed_pair_attributes(
    hand_geom: ET.Element,
    bottle_geom: ET.Element,
    sliding_friction: float,
) -> dict[str, str]:
    """Contact parameters MuJoCo would compute for this geom pair, with new sliding friction.

    An explicit ``<pair>`` replaces every automatically mixed contact parameter,
    not only friction. To change the sliding friction alone, the other values
    are reproduced here with MuJoCo's own mixing rules for two geoms of equal
    priority and equal solmix: the larger condim, margin and gap, the larger
    torsional and rolling friction, and the average solref and solimp.

    A pair lists five friction values (two sliding, torsional, two rolling); a
    geom lists three (sliding, torsional, rolling).
    """
    hand_friction = _geom_vector(hand_geom, "friction", (1.0, 0.005, 0.0001))
    bottle_friction = _geom_vector(bottle_geom, "friction", (1.0, 0.005, 0.0001))
    torsional = max(hand_friction[1], bottle_friction[1])
    rolling = max(hand_friction[2], bottle_friction[2])
    hand_solref = _geom_vector(hand_geom, "solref", _DEFAULT_SOLREF)
    bottle_solref = _geom_vector(bottle_geom, "solref", _DEFAULT_SOLREF)
    if hand_solref[0] > 0 and bottle_solref[0] > 0:
        solref = tuple(0.5 * (first + second) for first, second in zip(hand_solref, bottle_solref))
    else:
        solref = tuple(min(first, second) for first, second in zip(hand_solref, bottle_solref))
    solimp = tuple(
        0.5 * (first + second)
        for first, second in zip(
            _geom_vector(hand_geom, "solimp", _DEFAULT_SOLIMP),
            _geom_vector(bottle_geom, "solimp", _DEFAULT_SOLIMP),
        )
    )
    return {
        "condim": str(max(int(hand_geom.attrib.get("condim", "3")), int(bottle_geom.attrib.get("condim", "3")))),
        "friction": _format_vector((sliding_friction, sliding_friction, torsional, rolling, rolling)),
        "solref": _format_vector(solref),
        "solimp": _format_vector(solimp),
        "margin": str(max(float(hand_geom.attrib.get("margin", "0")), float(bottle_geom.attrib.get("margin", "0")))),
        "gap": str(max(float(hand_geom.attrib.get("gap", "0")), float(bottle_geom.attrib.get("gap", "0")))),
    }


def _add_hand_bottle_contact_pairs(root: ET.Element, config: SceneConfig) -> None:
    """Override only the hand-to-bottle sliding friction when requested.

    The default scene friction still applies to the floor, initialization
    support, and all other contact classes. Explicit contact pairs let a trial
    vary the physical grasp interface without changing those environment terms.
    Every Dex5 collision geom is covered, fingers and palm alike, and all other
    contact parameters match the automatic ones (see ``_mixed_pair_attributes``),
    so an override equal to the scene friction reproduces the fixed scene.
    """

    if config.sliding_friction is None:
        return
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    geoms_by_name = {geom.attrib["name"]: geom for geom in root.iter("geom") if "name" in geom.attrib}
    hand_geoms = [geom for name, geom in geoms_by_name.items() if name.startswith("dex5_collision_")]
    bottle_names = ("bottle_body", "bottle_shoulder", "bottle_neck", "bottle_cap")
    if not hand_geoms:
        raise ValueError("No named Dex5 collision geoms found for friction override")
    for hand_geom in hand_geoms:
        for bottle_name in bottle_names:
            attributes = _mixed_pair_attributes(hand_geom, geoms_by_name[bottle_name], config.sliding_friction)
            ET.SubElement(
                contact,
                "pair",
                {
                    "name": f"friction_{hand_geom.attrib['name']}_{bottle_name}",
                    "geom1": hand_geom.attrib["name"],
                    "geom2": bottle_name,
                    **attributes,
                },
            )


def _add_actuators(root: ET.Element, kinematics: Dex5Hand, config: SceneConfig) -> None:
    actuator = root.find("actuator")
    if actuator is None:
        actuator = ET.SubElement(root, "actuator")
    for joint_name in kinematics.joint_names:
        ET.SubElement(
            actuator,
            "motor",
            {
                "name": f"motor_{joint_name}",
                "joint": joint_name,
                "gear": "1",
                "ctrllimited": "true",
                "ctrlrange": f"{-config.torque_limit} {config.torque_limit}",
            },
        )
    if config.movable_base:
        ET.SubElement(
            actuator,
            "motor",
            {
                "name": "motor_dex5_base_lift_joint",
                "joint": "dex5_base_lift_joint",
                "gear": "1",
                "ctrllimited": "true",
                "ctrlrange": (
                    f"{-config.base_lift_force_limit} "
                    f"{config.base_lift_force_limit}"
                ),
            },
        )
    if config.wrist:
        wrist_model = h2_wrist_model(kinematics.side)
        for joint, limit in zip(wrist_model.joints, wrist_torque_limits(config, wrist_model)):
            ET.SubElement(
                actuator,
                "motor",
                {
                    "name": f"motor_{joint.name}",
                    "joint": joint.name,
                    "gear": "1",
                    "ctrllimited": "true",
                    "ctrlrange": f"{-limit:.17g} {limit:.17g}",
                },
            )


def _body_finger(body_name: str | None) -> str | None:
    if not body_name or not body_name.startswith("Link_") or len(body_name) < 6:
        return None
    return {
        "1": "thumb",
        "2": "index",
        "3": "middle",
        "4": "ring",
        "5": "little",
    }.get(body_name[5])


class Dex5PhysicsScene:
    def __init__(
        self,
        *,
        config: SceneConfig,
        kinematics: Dex5Hand,
        model: mujoco.MjModel,
        temporary_directory: tempfile.TemporaryDirectory[str],
    ) -> None:
        self.config = config
        self.kinematics = kinematics
        self.model = model
        self.data = mujoco.MjData(model)
        self._temporary_directory = temporary_directory

        self.joint_ids = np.asarray(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in kinematics.joint_names],
            dtype=np.int32,
        )
        self.qpos_addresses = model.jnt_qposadr[self.joint_ids].copy()
        self.dof_addresses = model.jnt_dofadr[self.joint_ids].copy()
        self.actuator_ids = np.asarray(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor_{name}") for name in kinematics.joint_names],
            dtype=np.int32,
        )
        if np.any(self.joint_ids < 0) or np.any(self.actuator_ids < 0):
            raise ValueError("Compiled MuJoCo model is missing a Dex5 joint or actuator")

        self.base_lift_joint_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            "dex5_base_lift_joint",
        )
        self.base_lift_actuator_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_ACTUATOR,
            "motor_dex5_base_lift_joint",
        )
        self.base_lift_carriage_body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            "dex5_lift_carriage",
        )
        if config.movable_base:
            if (
                self.base_lift_joint_id < 0
                or self.base_lift_actuator_id < 0
                or self.base_lift_carriage_body_id < 0
            ):
                raise ValueError("Compiled MuJoCo model is missing the configured Dex5 base lift DOF")
            self.base_lift_qpos_address = int(model.jnt_qposadr[self.base_lift_joint_id])
            self.base_lift_dof_address = int(model.jnt_dofadr[self.base_lift_joint_id])
        else:
            self.base_lift_qpos_address = None
            self.base_lift_dof_address = None
        self._base_lift_target = 0.0
        self._last_base_lift_telemetry: BaseLiftTelemetry | None = None

        self.wrist_model: H2WristModel | None = h2_wrist_model(kinematics.side) if config.wrist else None
        self.wrist_kinematics = H2WristKinematics(self.wrist_model) if self.wrist_model is not None else None
        wrist_joint_names = self.wrist_model.joint_names if self.wrist_model is not None else ()
        self.wrist_joint_names = tuple(wrist_joint_names)
        self.wrist_joint_ids = np.asarray(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in wrist_joint_names],
            dtype=np.int32,
        )
        self.wrist_actuator_ids = np.asarray(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor_{name}") for name in wrist_joint_names],
            dtype=np.int32,
        )
        if np.any(self.wrist_joint_ids < 0) or np.any(self.wrist_actuator_ids < 0):
            raise ValueError("Compiled MuJoCo model is missing an H2 wrist joint or actuator")
        self.wrist_qpos_addresses = model.jnt_qposadr[self.wrist_joint_ids].copy()
        self.wrist_dof_addresses = model.jnt_dofadr[self.wrist_joint_ids].copy()
        self.wrist_lower = model.jnt_range[self.wrist_joint_ids, 0].copy()
        self.wrist_upper = model.jnt_range[self.wrist_joint_ids, 1].copy()
        self.wrist_kp = np.asarray(config.wrist_kp, dtype=np.float64)
        self.wrist_kd = np.asarray(config.wrist_kd, dtype=np.float64)
        self._wrist_target = np.zeros(len(wrist_joint_names), dtype=np.float64)
        self._last_wrist_telemetry: WristTelemetry | None = None
        self.wrist_geom_ids = {
            geom_id
            for geom_id in range(model.ngeom)
            if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or "").startswith(WRIST_COLLISION_PREFIX)
        }
        if config.wrist and config.movable_base:
            carried_weight = float(model.body_subtreemass[self.base_lift_carriage_body_id]) * abs(config.gravity)
            if carried_weight > 0.8 * config.base_lift_force_limit:
                raise ValueError(
                    f"The lift carries {carried_weight:.1f} N with the H2 wrist, more than 80% of "
                    f"base_lift_force_limit={config.base_lift_force_limit:g} N; use "
                    f"base_lift_force_limit={DEFAULT_WRIST_BASE_LIFT_FORCE_LIMIT:g} or more"
                )

        self.object_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")
        self.object_qpos_address = int(model.jnt_qposadr[self.object_joint_id])
        self.object_dof_address = int(model.jnt_dofadr[self.object_joint_id])
        self.object_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "grasp_object")
        self.hand_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "dex5_base")
        self.floor_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.support_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "bottle_support")
        self.object_geom_ids = {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("bottle_body", "bottle_shoulder", "bottle_neck", "bottle_cap")
        }
        self.hand_geom_ids = {
            geom_id for geom_id in range(model.ngeom) if int(model.geom_contype[geom_id]) == 1
        }
        self.hand_geom_fingers: dict[int, str | None] = {}
        for geom_id in self.hand_geom_ids:
            body_id = int(model.geom_bodyid[geom_id])
            body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            self.hand_geom_fingers[geom_id] = _body_finger(body_name)
        self.target_site_ids = {
            finger: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"target_{finger}")
            for finger in FINGER_NAMES
        }

    @classmethod
    def create(cls, config: SceneConfig) -> Dex5PhysicsScene:
        _validate_config(config)
        temporary_directory = tempfile.TemporaryDirectory(prefix="dex5_physics_scene_")
        scene_path = Path(temporary_directory.name) / "dex5_physics_scene.xml"
        kinematics, robot_model, loaded_urdf = load_dex5_model(
            Path(config.urdf_path),
            simplify_geometry=config.simplified,
        )
        try:
            robot_xml_path = Path(temporary_directory.name) / "dex5_robot.xml"
            mujoco.mj_saveLastXML(str(robot_xml_path), robot_model)
            root = ET.parse(robot_xml_path).getroot()
            _prepare_hand(root, config, h2_wrist_model(kinematics.side))
            _add_floor_and_bottle(root, config)
            _add_hand_bottle_contact_pairs(root, config)
            _add_actuators(root, kinematics, config)
            ET.ElementTree(root).write(scene_path, encoding="utf-8", xml_declaration=True)
            model = mujoco.MjModel.from_xml_path(str(scene_path))
        except Exception:
            temporary_directory.cleanup()
            raise
        finally:
            if hasattr(loaded_urdf, "cleanup"):
                loaded_urdf.cleanup()
            else:
                loaded_urdf.unlink(missing_ok=True)
        try:
            return cls(
                config=config,
                kinematics=kinematics,
                model=model,
                temporary_directory=temporary_directory,
            )
        except Exception:
            temporary_directory.cleanup()
            raise

    def close(self) -> None:
        self._temporary_directory.cleanup()

    def __enter__(self) -> Dex5PhysicsScene:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def reset(
        self,
        initial_q_ref: np.ndarray | None = None,
        *,
        initial_q_wrist: np.ndarray | None = None,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self._base_lift_target = 0.0
        self._last_base_lift_telemetry = None
        self._last_wrist_telemetry = None
        if self.support_geom_id >= 0:
            self.model.geom_contype[self.support_geom_id] = 4
            self.model.geom_conaffinity[self.support_geom_id] = 2
        q_ref = np.zeros(16, dtype=np.float32) if initial_q_ref is None else np.asarray(initial_q_ref, dtype=np.float32)
        full_target = self.kinematics.full_qpos_from_q_ref(q_ref).detach().cpu().numpy()
        self.data.qpos[self.qpos_addresses] = full_target
        if self.has_wrist:
            q_wrist = self._clip_wrist(np.zeros(3) if initial_q_wrist is None else initial_q_wrist)
            self.data.qpos[self.wrist_qpos_addresses] = q_wrist
            self._wrist_target = q_wrist.copy()
        elif initial_q_wrist is not None and np.any(np.asarray(initial_q_wrist) != 0.0):
            raise ValueError("initial_q_wrist was given but the scene has no wrist (SceneConfig.wrist=False)")
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    @property
    def has_movable_base(self) -> bool:
        return self.base_lift_joint_id >= 0

    def base_lift_position(self) -> float:
        if not self.has_movable_base or self.base_lift_qpos_address is None:
            return 0.0
        return float(self.data.qpos[self.base_lift_qpos_address])

    @property
    def last_base_lift_telemetry(self) -> BaseLiftTelemetry | None:
        return self._last_base_lift_telemetry

    def apply_base_lift_control(
        self,
        target_position: float,
        *,
        target_velocity: float = 0.0,
    ) -> BaseLiftTelemetry | None:
        """Apply a force-limited PD command to the world-Z Dex5 lift joint.

        The carriage is a slide joint on an unrotated parent body, so its axis
        remains world +Z despite the Dex5 hand's palm orientation. The force
        includes gravity compensation for the moving hand subtree; contact
        forces can still oppose the lift and the bottle remains unconstrained.
        """

        if not self.has_movable_base:
            return None
        assert self.base_lift_qpos_address is not None
        assert self.base_lift_dof_address is not None
        target = float(np.clip(target_position, 0.0, self.config.base_lift_height))
        target_velocity = float(target_velocity)
        position = float(self.data.qpos[self.base_lift_qpos_address])
        velocity = float(self.data.qvel[self.base_lift_dof_address])
        moving_mass = float(self.model.body_subtreemass[self.base_lift_carriage_body_id])
        gravity_compensation = -moving_mass * float(self.model.opt.gravity[2])
        unclipped_force = (
            self.config.base_lift_kp * (target - position)
            + self.config.base_lift_kd * (target_velocity - velocity)
            + gravity_compensation
        )
        control_range = self.model.actuator_ctrlrange[self.base_lift_actuator_id]
        force = float(np.clip(unclipped_force, control_range[0], control_range[1]))
        self.data.ctrl[self.base_lift_actuator_id] = force
        self._base_lift_target = target
        return BaseLiftTelemetry(
            target_position=target,
            target_velocity=target_velocity,
            position=position,
            velocity=velocity,
            force=force,
            gravity_compensation=gravity_compensation,
            saturated=bool(abs(unclipped_force - force) > 1e-9),
        )

    @property
    def has_wrist(self) -> bool:
        return len(self.wrist_joint_ids) > 0

    @property
    def last_wrist_telemetry(self) -> WristTelemetry | None:
        return self._last_wrist_telemetry

    @property
    def wrist_target(self) -> np.ndarray:
        return self._wrist_target.copy()

    def wrist_position(self) -> np.ndarray:
        return self.data.qpos[self.wrist_qpos_addresses].copy()

    def wrist_velocity(self) -> np.ndarray:
        return self.data.qvel[self.wrist_dof_addresses].copy()

    def _clip_wrist(self, values: np.ndarray) -> np.ndarray:
        q_wrist = np.asarray(values, dtype=np.float64).reshape(-1)
        if q_wrist.shape != (3,) or not np.all(np.isfinite(q_wrist)):
            raise ValueError(f"Wrist angles must be three finite values, got {np.asarray(values).shape}")
        return np.clip(q_wrist, self.wrist_lower, self.wrist_upper)

    def apply_wrist_control(
        self,
        target: np.ndarray | None = None,
        *,
        target_velocity: np.ndarray | None = None,
    ) -> WristTelemetry | None:
        """Torque-limited PD on the three H2 wrist joints.

        ``target=None`` holds the last target (zero after reset). With
        ``wrist_gravity_compensation`` the torque includes MuJoCo's bias force
        (gravity and Coriolis) for the wrist dofs, so the 10 N m pitch motor is
        not spent holding the hand up.
        """

        if not self.has_wrist:
            return None
        if target is not None:
            self._wrist_target = self._clip_wrist(target)
        velocity_target = (
            np.zeros(3, dtype=np.float64)
            if target_velocity is None
            else np.asarray(target_velocity, dtype=np.float64).reshape(3)
        )
        position = self.wrist_position()
        velocity = self.wrist_velocity()
        bias = (
            self.data.qfrc_bias[self.wrist_dof_addresses].copy()
            if self.config.wrist_gravity_compensation
            else np.zeros(3, dtype=np.float64)
        )
        error = self._wrist_target - position
        unclipped = self.wrist_kp * error + self.wrist_kd * (velocity_target - velocity) + bias
        control_ranges = self.model.actuator_ctrlrange[self.wrist_actuator_ids]
        torque = np.clip(unclipped, control_ranges[:, 0], control_ranges[:, 1])
        self.data.ctrl[self.wrist_actuator_ids] = torque
        limit_hits = np.logical_or(position <= self.wrist_lower + 1e-4, position >= self.wrist_upper - 1e-4)
        return WristTelemetry(
            target=self._wrist_target.copy(),
            position=position,
            velocity=velocity,
            torque=torque,
            bias_compensation=bias,
            error=error,
            saturated_count=int(np.count_nonzero(np.abs(unclipped - torque) > 1e-9)),
            limit_hit_count=int(np.count_nonzero(limit_hits)),
        )

    def release_support(self) -> None:
        if self.support_geom_id < 0:
            return
        self.model.geom_contype[self.support_geom_id] = 0
        self.model.geom_conaffinity[self.support_geom_id] = 0
        mujoco.mj_forward(self.model, self.data)

    def apply_pd_control(
        self,
        q_ref: np.ndarray,
        *,
        kp: float,
        kd: float,
        base_lift_target: float | None = None,
        base_lift_velocity: float = 0.0,
        wrist_target: np.ndarray | None = None,
        wrist_target_velocity: np.ndarray | None = None,
    ) -> ControllerTelemetry:
        """Finger PD, plus the lift and wrist controllers when the scene has them.

        ``base_lift_target`` / ``wrist_target`` of None hold the last target, so
        callers that know nothing about the wrist keep it at its reset angles.
        """
        if kp <= 0 or kd < 0:
            raise ValueError("kp must be positive and kd must be nonnegative")
        full_target = (
            self.kinematics.full_qpos_from_q_ref(np.asarray(q_ref, dtype=np.float32))
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        position = self.data.qpos[self.qpos_addresses].copy()
        velocity = self.data.qvel[self.dof_addresses].copy()
        error = full_target - position
        unclipped_torque = kp * error - kd * velocity
        control_ranges = self.model.actuator_ctrlrange[self.actuator_ids]
        torque = np.clip(unclipped_torque, control_ranges[:, 0], control_ranges[:, 1])
        self.data.ctrl[self.actuator_ids] = torque
        if self.has_movable_base:
            target = self._base_lift_target if base_lift_target is None else base_lift_target
            self._last_base_lift_telemetry = self.apply_base_lift_control(
                target,
                target_velocity=base_lift_velocity,
            )
        if self.has_wrist:
            self._last_wrist_telemetry = self.apply_wrist_control(
                wrist_target,
                target_velocity=wrist_target_velocity,
            )
        elif wrist_target is not None and np.any(np.asarray(wrist_target) != 0.0):
            raise ValueError("wrist_target was given but the scene has no wrist (SceneConfig.wrist=False)")
        lower = self.kinematics.lower.astype(np.float64)
        upper = self.kinematics.upper.astype(np.float64)
        limit_tolerance = 1e-4
        limit_hits = np.logical_or(position <= lower + limit_tolerance, position >= upper - limit_tolerance)
        return ControllerTelemetry(
            target=full_target,
            position=position,
            velocity=velocity,
            torque=torque,
            error=error,
            saturated_count=int(np.count_nonzero(np.abs(unclipped_torque - torque) > 1e-9)),
            limit_hit_count=int(np.count_nonzero(limit_hits)),
        )

    def step(self) -> None:
        mujoco.mj_step(self.model, self.data)

    def update_target_sites(self, target_fingertips: dict[str, np.ndarray]) -> None:
        if set(target_fingertips) != set(FINGER_NAMES):
            raise ValueError(f"Expected target fingertips {FINGER_NAMES}, got {tuple(target_fingertips)}")
        rotation = self.data.xmat[self.hand_body_id].reshape(3, 3)
        translation = self.data.xpos[self.hand_body_id]
        for finger, position in target_fingertips.items():
            local_position = np.asarray(position, dtype=np.float64)
            if local_position.shape != (3,):
                raise ValueError(f"Target fingertip {finger} must have shape (3,), got {local_position.shape}")
            self.model.site_pos[self.target_site_ids[finger]] = translation + rotation @ local_position

    def contact_metrics(self) -> ContactMetrics:
        finger_contacts = {finger: 0 for finger in FINGER_NAMES}
        palm_contacts = 0
        total_normal_force = 0.0
        total_tangential_force = 0.0
        maximum_penetration = 0.0
        floor_contact = False
        support_contact = False
        locations: list[tuple[float, float, float]] = []
        contact_count = 0
        wrist_contacts = 0
        force = np.zeros(6, dtype=np.float64)

        for contact_index in range(self.data.ncon):
            contact = self.data.contact[contact_index]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)
            object_and_floor = (
                geom1 in self.object_geom_ids and geom2 == self.floor_geom_id
            ) or (
                geom2 in self.object_geom_ids and geom1 == self.floor_geom_id
            )
            floor_contact = floor_contact or object_and_floor
            object_and_support = self.support_geom_id >= 0 and (
                (geom1 in self.object_geom_ids and geom2 == self.support_geom_id)
                or (geom2 in self.object_geom_ids and geom1 == self.support_geom_id)
            )
            support_contact = support_contact or object_and_support

            if (geom1 in self.wrist_geom_ids and geom2 in self.object_geom_ids) or (
                geom2 in self.wrist_geom_ids and geom1 in self.object_geom_ids
            ):
                wrist_contacts += 1
                continue

            if geom1 in self.hand_geom_ids and geom2 in self.object_geom_ids:
                hand_geom = geom1
            elif geom2 in self.hand_geom_ids and geom1 in self.object_geom_ids:
                hand_geom = geom2
            else:
                continue

            contact_count += 1
            finger = self.hand_geom_fingers.get(hand_geom)
            if finger is None:
                palm_contacts += 1
            else:
                finger_contacts[finger] += 1
            mujoco.mj_contactForce(self.model, self.data, contact_index, force)
            total_normal_force += max(float(force[0]), 0.0)
            total_tangential_force += float(np.linalg.norm(force[1:3]))
            maximum_penetration = max(maximum_penetration, max(0.0, -float(contact.dist)))
            locations.append(tuple(float(value) for value in contact.pos))

        return ContactMetrics(
            contact_count=contact_count,
            finger_contacts=finger_contacts,
            palm_contacts=palm_contacts,
            thumb_contact=finger_contacts["thumb"] > 0,
            total_normal_force=total_normal_force,
            total_tangential_force=total_tangential_force,
            maximum_penetration=maximum_penetration,
            floor_contact=floor_contact,
            support_contact=support_contact,
            locations=tuple(locations),
            wrist_contacts=wrist_contacts,
        )

    def bottle_state(self) -> BottleState:
        position = self.data.qpos[self.object_qpos_address : self.object_qpos_address + 3].copy()
        quaternion = self.data.qpos[self.object_qpos_address + 3 : self.object_qpos_address + 7].copy()
        linear_velocity = self.data.qvel[self.object_dof_address : self.object_dof_address + 3].copy()
        angular_velocity = self.data.qvel[self.object_dof_address + 3 : self.object_dof_address + 6].copy()
        hand_position = self.data.xpos[self.hand_body_id]
        return BottleState(
            position=position,
            quaternion=quaternion,
            linear_velocity=linear_velocity,
            angular_velocity=angular_velocity,
            distance_to_hand=float(np.linalg.norm(position - hand_position)),
        )