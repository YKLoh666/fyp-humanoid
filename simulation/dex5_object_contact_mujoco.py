from __future__ import annotations

import argparse
import importlib
import json
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from retargeter.dex5_retargeting import Dex5Kinematics
from simulation.mujoco_dex5_qref_test import DEX5_RIGHT_URDF, apply_q_ref, load_dex5_model, parse_q_ref


def _geom_name(model: mujoco.MjModel, geom_id: int) -> str:
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
    return name or f"geom_{geom_id}"


def _body_name(model: mujoco.MjModel, body_id: int) -> str:
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    return name or f"body_{body_id}"


def _set_robot_geom_physics(root: ET.Element, friction: str, rgba: str) -> None:
    for geom in root.findall(".//geom"):
        geom.set("contype", "1")
        geom.set("conaffinity", "1")
        geom.set("condim", "4")
        geom.set("friction", friction)
        geom.set("rgba", rgba)


def _add_movable_hand_base(root: ET.Element) -> None:
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Converted Dex5 XML does not contain a worldbody")

    movable_elements = [child for child in list(worldbody) if child.tag in {"body", "geom"}]
    root_bodies = [child for child in movable_elements if child.tag == "body"]
    if not root_bodies:
        raise ValueError("Converted Dex5 XML does not contain root hand bodies")
    if len(root_bodies) == 1 and root_bodies[0].get("name") == "dex5_base":
        return

    base_body = ET.Element("body", {"name": "dex5_base", "pos": "0 0 0"})
    base_body.append(ET.Element("freejoint", {"name": "dex5_base_freejoint"}))
    base_body.append(ET.Element("inertial", {"pos": "0 0 0", "mass": "0.001", "diaginertia": "1e-6 1e-6 1e-6"}))
    for element in movable_elements:
        worldbody.remove(element)
        base_body.append(element)
    worldbody.insert(0, base_body)


def _add_floor_and_object(root: ET.Element, args: argparse.Namespace) -> None:
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("gravity", f"0 0 {args.gravity}")
    option.set("timestep", str(args.timestep))

    default = root.find("default")
    if default is None:
        default = ET.SubElement(root, "default")
    geom_default = default.find("geom")
    if geom_default is None:
        geom_default = ET.SubElement(default, "geom")
    geom_default.set("contype", "1")
    geom_default.set("conaffinity", "1")
    geom_default.set("condim", "4")
    geom_default.set("friction", args.friction)

    worldbody = root.find("worldbody")
    if worldbody is None:
        worldbody = ET.SubElement(root, "worldbody")

    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "pos": "0 0 -0.08",
            "size": "0.35 0.35 0.02",
            "rgba": "0.25 0.25 0.25 1",
            "friction": args.friction,
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
        },
    )

    object_body = ET.SubElement(
        worldbody,
        "body",
        {
            "name": "grasp_object",
            "pos": f"{args.object_pos[0]} {args.object_pos[1]} {args.object_pos[2]}",
        },
    )
    ET.SubElement(object_body, "freejoint", {"name": "object_freejoint"})

    if args.object == "bottle":
        bottle_geoms = (
            ("bottle_body", "cylinder", "0.024 0.060", "0 0 0", "0.70 0.90 1.00 0.65", 0.70),
            ("bottle_shoulder", "sphere", "0.024", "0 0 0.060", "0.70 0.90 1.00 0.55", 0.08),
            ("bottle_neck", "cylinder", "0.010 0.030", "0 0 0.088", "0.70 0.90 1.00 0.80", 0.14),
            ("bottle_cap", "cylinder", "0.012 0.010", "0 0 0.128", "0.05 0.15 0.95 1", 0.08),
        )
        for name, geom_type, size, pos, rgba, mass_ratio in bottle_geoms:
            ET.SubElement(
                object_body,
                "geom",
                {
                    "name": name,
                    "type": geom_type,
                    "size": size,
                    "pos": pos,
                    "mass": str(args.object_mass * mass_ratio),
                    "rgba": rgba,
                    "friction": args.friction,
                    "contype": "1",
                    "conaffinity": "1",
                    "condim": "4",
                },
            )
    else:
        ET.SubElement(
            object_body,
            "geom",
            {
                "name": "object_geom",
                "type": args.object_type,
                "size": " ".join(str(value) for value in args.object_size),
                "mass": str(args.object_mass),
                "rgba": "0.95 0.45 0.10 1",
                "friction": args.friction,
                "contype": "1",
                "conaffinity": "1",
                "condim": "4",
            },
        )


def build_scene(args: argparse.Namespace) -> tuple[Dex5Kinematics, mujoco.MjModel, tempfile.TemporaryDirectory[str]]:
    temp_dir = tempfile.TemporaryDirectory(prefix="dex5_object_scene_")
    scene_path = Path(temp_dir.name) / "dex5_object_scene.xml"

    kinematics, robot_model, loaded_urdf = load_dex5_model(args.urdf, simplify_geometry=args.simplified)
    try:
        robot_xml_path = Path(temp_dir.name) / "dex5_robot.xml"
        mujoco.mj_saveLastXML(str(robot_xml_path), robot_model)
        root = ET.parse(robot_xml_path).getroot()
        _add_movable_hand_base(root)
        _set_robot_geom_physics(root, args.friction, "0.70 0.75 0.85 1")
        _add_floor_and_object(root, args)
        ET.ElementTree(root).write(scene_path, encoding="utf-8", xml_declaration=True)
        model = mujoco.MjModel.from_xml_path(str(scene_path))
    finally:
        if hasattr(loaded_urdf, "cleanup"):
            loaded_urdf.cleanup()
        else:
            loaded_urdf.unlink(missing_ok=True)

    return kinematics, model, temp_dir


def set_base_pose(model: mujoco.MjModel, data: mujoco.MjData, position: np.ndarray, quat: np.ndarray | None = None) -> None:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "dex5_base_freejoint")
    qpos_address = model.jnt_qposadr[joint_id]
    data.qpos[qpos_address : qpos_address + 3] = position
    data.qpos[qpos_address + 3 : qpos_address + 7] = np.asarray([1.0, 0.0, 0.0, 0.0] if quat is None else quat)


def zero_base_velocity(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "dex5_base_freejoint")
    dof_address = model.jnt_dofadr[joint_id]
    data.qvel[dof_address : dof_address + 6] = 0.0


def set_object_pose(model: mujoco.MjModel, data: mujoco.MjData, position: np.ndarray) -> None:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")
    qpos_address = model.jnt_qposadr[joint_id]
    data.qpos[qpos_address : qpos_address + 3] = position
    data.qpos[qpos_address + 3 : qpos_address + 7] = np.asarray([1.0, 0.0, 0.0, 0.0])


def get_object_position(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")
    qpos_address = model.jnt_qposadr[joint_id]
    return data.qpos[qpos_address : qpos_address + 3].copy()


def reset_scene(model: mujoco.MjModel, data: mujoco.MjData, kinematics: Dex5Kinematics, object_pos: np.ndarray) -> None:
    _, base_pos, _ = trajectory_state(0, object_pos)
    set_object_pose(model, data, object_pos)
    set_base_pose(model, data, base_pos, _base_orientation_quat())
    apply_q_ref(model, data, kinematics, np.zeros(16, dtype=np.float32), reset_qpos=False)
    set_robot_collision(model, False)
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def object_is_lost(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_pos: np.ndarray,
    finger_alpha: float,
) -> bool:
    """Detect a failed grasp and let the caller reset the episode."""
    object_position = get_object_position(model, data)

    # Bottle has fallen below the floor.
    if object_position[2] < -0.06:
        return True

    # Before the fingers close, the bottle is allowed to be away from the hand.
    # After closing, it must stay reasonably close to the hand; otherwise the
    # hand failed to grasp it and the episode should restart.
    if finger_alpha >= 0.99:
        distance_to_hand = np.linalg.norm(object_position - base_pos)
        if distance_to_hand > 0.18:
            return True

    return False


def zero_robot_velocity(model: mujoco.MjModel, data: mujoco.MjData, kinematics: Dex5Kinematics) -> None:
    for joint_name in kinematics.joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        dof_address = model.jnt_dofadr[joint_id]
        data.qvel[dof_address] = 0.0
    zero_base_velocity(model, data)


def contact_report(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[int, bool]:
    dex5_bottle_contacts = 0
    for index in range(data.ncon):
        contact = data.contact[index]
        body1 = _body_name(model, model.geom_bodyid[contact.geom1])
        body2 = _body_name(model, model.geom_bodyid[contact.geom2])
        geom1 = _geom_name(model, contact.geom1)
        geom2 = _geom_name(model, contact.geom2)
        first_is_hand = body1.startswith("Link_") or body1 == "dex5_base"
        second_is_hand = body2.startswith("Link_") or body2 == "dex5_base"
        first_is_bottle = geom1.startswith("bottle_") or geom1 == "object_geom"
        second_is_bottle = geom2.startswith("bottle_") or geom2 == "object_geom"
        if (first_is_hand and second_is_bottle) or (second_is_hand and first_is_bottle):
            dex5_bottle_contacts += 1
    return dex5_bottle_contacts, dex5_bottle_contacts > 0


def set_robot_collision(model: mujoco.MjModel, enabled: bool) -> None:
    collision_value = 1 if enabled else 0
    for geom_id in range(model.ngeom):
        body_name = _body_name(model, model.geom_bodyid[geom_id])
        if body_name.startswith("Link_") or body_name == "dex5_base":
            model.geom_contype[geom_id] = collision_value
            model.geom_conaffinity[geom_id] = collision_value


def print_contact_report(model: mujoco.MjModel, data: mujoco.MjData, max_contacts: int = 8) -> None:
    dex5_bottle_contacts, touching_bottle = contact_report(model, data)
    print(f"contacts: {data.ncon} | dex5-bottle: {dex5_bottle_contacts} | touching_bottle={touching_bottle}")
    for index in range(min(data.ncon, max_contacts)):
        contact = data.contact[index]
        geom1 = _geom_name(model, contact.geom1)
        geom2 = _geom_name(model, contact.geom2)
        body1 = _body_name(model, model.geom_bodyid[contact.geom1])
        body2 = _body_name(model, model.geom_bodyid[contact.geom2])
        print(f"  {index:02d}: {geom1}({body1}) <-> {geom2}({body2}), dist={contact.dist:.6f}")


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for MuJoCo quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.asarray(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _axis_angle_quat(axis: tuple[float, float, float], degrees: float) -> np.ndarray:
    """Create a MuJoCo quaternion [w, x, y, z] from an axis-angle rotation."""
    axis_np = np.asarray(axis, dtype=np.float64)
    axis_np /= np.linalg.norm(axis_np)
    half = np.deg2rad(degrees) * 0.5
    return np.asarray(
        [np.cos(half), *(np.sin(half) * axis_np)],
        dtype=np.float64,
    )


def _base_orientation_quat() -> np.ndarray:
    """Orient Dex5 for a human-like side grasp with the thumb on top.

    The hand is placed on the upright bottle's +X side and the palm faces -X.
    First rotate about Y so the palm is vertical and the fingers wrap around
    the bottle. Then roll the hand about its approach/palm-normal axis so the
    thumb moves from the side to the top.

    If the installed Dex5 URDF uses the opposite thumb convention, change
    THUMB_ROLL_DEG from +90 to -90.

    MuJoCo quaternions use [w, x, y, z].
    """
    palm_facing = _axis_angle_quat((0.0, 1.0, 0.0), 90.0)
    THUMB_ROLL_DEG = -90.0
    thumb_on_top = _axis_angle_quat((1.0, 0.0, 0.0), THUMB_ROLL_DEG)

    # Apply the palm orientation first, then roll around the hand's
    # approach/palm-normal axis.
    quat = _quat_multiply(palm_facing, thumb_on_top)
    return quat / np.linalg.norm(quat)


def _trajectory_waypoints(object_pos: np.ndarray) -> list[dict[str, np.ndarray | float | str]]:
    """Start beside the bottle, close around it, then lift it.

    The bottle is NEVER repositioned by this trajectory.  After contact,
    its motion is determined by MuJoCo dynamics, gravity, contact and
    friction.
    """
    return [
        {"phase": "t0 right side of bottle", "duration": 1.0,
         "pos": object_pos + np.asarray([0.100, 0.000, 0.038]), "finger": 0.0},
        {"phase": "t1 palm facing bottle", "duration": 1.0,
         "pos": object_pos + np.asarray([0.100, 0.000, 0.038]), "finger": 0.0},
        {"phase": "t2 ready to grasp", "duration": 1.0,
         "pos": object_pos + np.asarray([0.100, 0.000, 0.038]), "finger": 0.0},
        {"phase": "t3 side contact bottle", "duration": 80.0,
         "pos": object_pos + np.asarray([0.100, 0.000, 0.038]), "finger": 0.0},
        {"phase": "t4 fingers close around bottle", "duration": 180.0,
         "pos": object_pos + np.asarray([0.100, 0.000, 0.038]), "finger": 1.0},
        {"phase": "t5 lift using physical grasp", "duration": 220.0,
         "pos": object_pos + np.asarray([0.100, 0.000, 0.095]), "finger": 1.0},
    ]


def _smoothstep(alpha: float) -> float:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return alpha * alpha * (3.0 - 2.0 * alpha)




def trajectory_state(step: int, object_pos: np.ndarray) -> tuple[str, np.ndarray, float]:
    waypoints = _trajectory_waypoints(object_pos)
    remaining = float(step)
    for start, end in zip(waypoints, waypoints[1:]):
        duration = float(end["duration"])
        if remaining <= duration:
            alpha = _smoothstep(remaining / max(duration, 1.0))
            start_pos = np.asarray(start["pos"], dtype=np.float64)
            end_pos = np.asarray(end["pos"], dtype=np.float64)
            position = (1.0 - alpha) * start_pos + alpha * end_pos
            finger = (1.0 - alpha) * float(start["finger"]) + alpha * float(end["finger"])
            return str(end["phase"]), position, finger
        remaining -= duration

    final = waypoints[-1]
    return str(final["phase"]), np.asarray(final["pos"], dtype=np.float64), float(final["finger"])


def run_headless(model: mujoco.MjModel, data: mujoco.MjData, kinematics: Dex5Kinematics, q_ref: np.ndarray, args: argparse.Namespace) -> None:
    object_pos = np.asarray(args.object_pos, dtype=np.float64)
    step = 0
    last_phase = ""
    completed_steps = 0
    while completed_steps < args.steps:
        phase, base_pos, finger_alpha = trajectory_state(step, object_pos)
        if phase != last_phase:
            print(f"phase: {phase}")
            last_phase = phase
        set_base_pose(model, data, base_pos, _base_orientation_quat())
        apply_q_ref(model, data, kinematics, finger_alpha * q_ref, reset_qpos=False)
        set_robot_collision(model, finger_alpha >= 0.99)
        zero_robot_velocity(model, data, kinematics)
        mujoco.mj_step(model, data)
        if object_is_lost(model, data, base_pos, finger_alpha):
            print("reset: bottle fell or grasp failed; returning hand and bottle to t0")
            reset_scene(model, data, kinematics, object_pos)
            step = 0
            last_phase = ""
            completed_steps += 1
            continue
        step += 1
        completed_steps += 1
    print_contact_report(model, data)


def run_viewer(model: mujoco.MjModel, data: mujoco.MjData, kinematics: Dex5Kinematics, q_ref: np.ndarray, args: argparse.Namespace) -> None:
    mujoco_viewer = importlib.import_module("mujoco.viewer")
    frame_delay = 1.0 / max(args.fps, 1e-6)
    object_pos = np.asarray(args.object_pos, dtype=np.float64)
    with mujoco_viewer.launch_passive(model, data) as viewer:
        step = 0
        last_phase = ""
        last_report = time.time()
        while viewer.is_running():
            phase, base_pos, finger_alpha = trajectory_state(step, object_pos)
            if phase != last_phase:
                print(f"phase: {phase}")
                last_phase = phase
            set_base_pose(model, data, base_pos, _base_orientation_quat())
            apply_q_ref(model, data, kinematics, finger_alpha * q_ref, reset_qpos=False)
            set_robot_collision(model, finger_alpha >= 0.99)
            zero_robot_velocity(model, data, kinematics)
            mujoco.mj_step(model, data)
            if object_is_lost(model, data, base_pos, finger_alpha):
                print("reset: bottle fell or grasp failed; returning hand and bottle to t0")
                reset_scene(model, data, kinematics, object_pos)
                last_phase = ""
                step = 0
                viewer.sync()
                continue
            viewer.sync()
            now = time.time()
            if now - last_report >= 1.0:
                print_contact_report(model, data, max_contacts=4)
                last_report = now
            step += 1
            time.sleep(frame_delay)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dex5 with a physics-driven grasp, gravity, friction, and contacts in MuJoCo.")
    parser.add_argument("--urdf", type=Path, default=DEX5_RIGHT_URDF)
    parser.add_argument("--q-ref", default=None, help="JSON list or file containing a 16-element q_ref. Defaults to a closing grasp.")
    parser.add_argument("--object", choices=("bottle", "primitive"), default="bottle", help="Object preset to grasp.")
    parser.add_argument("--object-type", choices=("sphere", "box", "capsule", "cylinder"), default="sphere", help="Primitive type when --object primitive is used.")
    parser.add_argument("--object-size", type=float, nargs="+", default=[0.025], help="Primitive MuJoCo geom size. Sphere uses one value; box uses three half-sizes.")
    parser.add_argument("--object-pos", type=float, nargs=3, default=[0.0, 0.055, -0.005])
    parser.add_argument("--object-mass", type=float, default=0.06)
    parser.add_argument("--friction", default="1.2 0.02 0.001", help="MuJoCo sliding/torsional/rolling friction triple.")
    parser.add_argument("--gravity", type=float, default=-9.81)
    parser.add_argument("--timestep", type=float, default=0.001)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--close-steps", type=int, default=200)
    parser.add_argument("--cycle-steps", type=int, default=240)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--simplified", action="store_true", help="Use simple sphere geoms for the Dex5 links.")
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()

    if args.object == "primitive":
        if args.object_type == "box" and len(args.object_size) != 3:
            raise ValueError("--object-type box requires three --object-size values")
        if args.object_type != "box" and len(args.object_size) not in (1, 2):
            raise ValueError(f"--object-type {args.object_type} requires one or two --object-size values")

    explicit_q_ref = parse_q_ref(args.q_ref)
    if explicit_q_ref is None:
        explicit_q_ref = np.asarray([0.0, 0.0, 0.95, 0.85, 0.0, 1.05, 0.95, 0.0, 1.05, 0.95, 0.0, 1.05, 0.95, 0.0, 1.0, 0.9], dtype=np.float32)

    kinematics, model, temp_dir = build_scene(args)
    try:
        data = mujoco.MjData(model)
        reset_scene(model, data, kinematics, np.asarray(args.object_pos, dtype=np.float64))
        print("Dex5 + object MuJoCo scene loaded")
        print(f"gravity: {model.opt.gravity}")
        print(f"ngeom: {model.ngeom}, nbody: {model.nbody}, friction: {args.friction}")
        print_contact_report(model, data)
        if args.viewer:
            run_viewer(model, data, kinematics, explicit_q_ref, args)
        else:
            run_headless(model, data, kinematics, explicit_q_ref, args)
    finally:
        temp_dir.cleanup()


if __name__ == "__main__":
    main()