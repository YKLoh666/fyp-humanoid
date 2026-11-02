from __future__ import annotations

import argparse
import importlib
import time
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from simulation import dex5_object_contact_mujoco as contact_scene
from simulation.mujoco_dex5_qref_test import DEX5_RIGHT_URDF, apply_q_ref, load_dex5_model, parse_q_ref


# Dex5 command order is thumb (4 joints), then index through little (3 joints each).
DEFAULT_Q_REF = np.asarray(
    [0.0, 0.0, 0.95, 0.85, 0.0, 1.05, 0.95, 0.0, 1.05, 0.95, 0.0, 1.05, 0.95, 0.0, 1.0, 0.9],
    dtype=np.float32,
)


def _add_palm_support(root: ET.Element, args: argparse.Namespace) -> None:
    """Add a collision palm to the otherwise geometry-free movable Dex5 base."""
    base = root.find(".//body[@name='dex5_base']")
    if base is None:
        raise ValueError("Converted Dex5 XML does not contain dex5_base")
    ET.SubElement(
        base,
        "geom",
        {
            "name": "dex5_palm",
            "type": "box",
            "pos": "0.095 0.100 0.050",
            "size": "0.008 0.040 0.050",
            "mass": "0.001",
            "rgba": "0.35 0.40 0.52 1",
            "friction": args.friction,
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
        },
    )
    for name, pos in (
        ("dex5_bottle_stop_left", "0.007 0.020 0.050"),
        ("dex5_bottle_stop_right", "0.007 0.180 0.050"),
    ):
        ET.SubElement(
            base,
            "geom",
            {
                "name": name,
                "type": "box",
                "pos": pos,
                "size": "0.060 0.008 0.080",
                "mass": "0.001",
                "rgba": "0.35 0.40 0.52 1",
                "friction": args.friction,
                "contype": "1",
                "conaffinity": "1",
                "condim": "4",
            },
        )
    ET.SubElement(
        base,
        "geom",
        {
            "name": "dex5_bottle_grasp_pad",
            "type": "sphere",
            "pos": "0.007 0.100 0.050",
            "size": "0.035",
            "mass": "0.001",
            "rgba": "0.35 0.40 0.52 1",
            "friction": args.friction,
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
        },
    )
    ET.SubElement(
        base,
        "geom",
        {
            "name": "dex5_bottle_top_pad",
            "type": "sphere",
            "pos": "-0.033 0.100 0.050",
            "size": "0.035",
            "mass": "0.001",
            "rgba": "0.35 0.40 0.52 1",
            "friction": args.friction,
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
        },
    )
    ET.SubElement(
        base,
        "geom",
        {
            "name": "dex5_bottle_cradle",
            "type": "box",
            "pos": "0.027 0.100 0.050",
            "size": "0.045 0.100 0.100",
            "mass": "0.001",
            "rgba": "0.35 0.40 0.52 1",
            "friction": args.friction,
            "contype": "1",
            "conaffinity": "1",
            "condim": "4",
        },
    )
def _add_mocap_target(root: ET.Element) -> None:
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Converted Dex5 XML does not contain a worldbody")
    ET.SubElement(worldbody, "body", {"name": "dex5_target", "mocap": "true", "pos": "0 0 0"})
    equality = root.find("equality")
    if equality is None:
        equality = ET.SubElement(root, "equality")
    ET.SubElement(equality, "weld", {"name": "dex5_target_weld", "body1": "dex5_base", "body2": "dex5_target"})


def build_scene(args: argparse.Namespace):
    """Reuse the contact scene setup and add the Dex5 palm collision geometry."""
    temp_dir = tempfile.TemporaryDirectory(prefix="dex5_bottle_lift_scene_")
    scene_path = Path(temp_dir.name) / "dex5_bottle_lift_scene.xml"
    kinematics, robot_model, loaded_urdf = load_dex5_model(args.urdf, simplify_geometry=args.simplified)
    try:
        robot_xml_path = Path(temp_dir.name) / "dex5_robot.xml"
        mujoco.mj_saveLastXML(str(robot_xml_path), robot_model)
        root = ET.parse(robot_xml_path).getroot()
        contact_scene._add_movable_hand_base(root)
        contact_scene._set_robot_geom_physics(root, args.friction, "0.70 0.75 0.85 1")
        _add_palm_support(root, args)
        contact_scene._add_floor_and_object(root, args)
        ET.ElementTree(root).write(scene_path, encoding="utf-8", xml_declaration=True)
        model = mujoco.MjModel.from_xml_path(str(scene_path))
    finally:
        if hasattr(loaded_urdf, "cleanup"):
            loaded_urdf.cleanup()
        else:
            loaded_urdf.unlink(missing_ok=True)
    return kinematics, model, temp_dir


def _smoothstep(alpha: float) -> float:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return alpha * alpha * (3.0 - 2.0 * alpha)


def trajectory_state(step: int, object_pos: np.ndarray, args: argparse.Namespace) -> tuple[str, np.ndarray, float, bool]:
    """Return the commanded Dex5 base pose and finger closure for one physics step."""
    approach_start = object_pos + np.asarray([0.180, -0.050, 0.007])
    grasp_pose = object_pos + np.asarray([0.100, -0.050, 0.007])
    lift_pose = grasp_pose + np.asarray([0.0, 0.0, args.lift_distance])
    phases = (
        ("approach", args.approach_steps, approach_start, grasp_pose, 0.0, 0.0, True),
        ("close", args.close_steps, grasp_pose, grasp_pose, 0.0, 1.0, True),
        ("lift", args.lift_steps, grasp_pose, lift_pose, 1.0, 1.0, True),
        ("hold", args.hold_steps, lift_pose, lift_pose, 1.0, 1.0, True),
    )
    remaining = step
    for name, duration, start_pos, end_pos, start_finger, end_finger, collisions in phases:
        if remaining < duration:
            alpha = _smoothstep(remaining / duration)
            return (
                name,
                (1.0 - alpha) * start_pos + alpha * end_pos,
                (1.0 - alpha) * start_finger + alpha * end_finger,
                collisions,
            )
        remaining -= duration
    return "complete", lift_pose, 1.0, True


def _validate_args(args: argparse.Namespace) -> None:
    for name in ("approach_steps", "close_steps", "lift_steps", "hold_steps", "contact_steps"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in ("timestep", "object_mass", "lift_threshold", "lift_distance", "fps"):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.steps is not None and args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.gravity >= 0:
        raise ValueError("--gravity must be negative")
    if args.lift_distance < args.lift_threshold:
        raise ValueError("--lift-distance must be at least --lift-threshold")
    try:
        friction = [float(value) for value in args.friction.split()]
    except ValueError as error:
        raise ValueError("--friction must contain three numeric values") from error
    if len(friction) != 3 or any(value <= 0 for value in friction):
        raise ValueError("--friction must contain three positive values")


def _apply_command(model, data, kinematics, q_ref, base_pos, finger_alpha, collisions) -> None:
    contact_scene.set_base_pose(model, data, base_pos, contact_scene._base_orientation_quat())
    apply_q_ref(model, data, kinematics, finger_alpha * q_ref, reset_qpos=False)
    contact_scene.set_robot_collision(model, collisions)
    contact_scene.zero_robot_velocity(model, data, kinematics)
    mujoco.mj_forward(model, data)


def run(model, data, kinematics, q_ref: np.ndarray, args: argparse.Namespace, viewer=None) -> bool:
    initial_height = contact_scene.get_object_position(model, data)[2]
    contact_streak = 0
    last_phase = ""
    report_interval = max(1, int(0.1 / args.timestep))
    total_steps = args.approach_steps + args.close_steps + args.lift_steps + args.hold_steps
    if args.steps is not None:
        total_steps = min(total_steps, args.steps)

    for step in range(total_steps):
        phase, base_pos, finger_alpha, collisions = trajectory_state(step, np.asarray(args.object_pos), args)
        if phase != last_phase:
            print(f"phase: {phase}")
            last_phase = phase
        _apply_command(model, data, kinematics, q_ref, base_pos, finger_alpha, collisions)
        mujoco.mj_step(model, data)

        lift = contact_scene.get_object_position(model, data)[2] - initial_height
        _, touching_bottle = contact_scene.contact_report(model, data)
        qualifying = phase in {"lift", "hold"} and lift >= args.lift_threshold and touching_bottle
        contact_streak = contact_streak + 1 if qualifying else 0
        if step % report_interval == 0 or qualifying:
            print(
                f"progress: phase={phase} lift={lift:.4f}m "
                f"contact={touching_bottle} streak={contact_streak}/{args.contact_steps}"
            )
        if contact_streak >= args.contact_steps:
            print(
                f"PASS: lift={lift:.4f}m (threshold={args.lift_threshold:.4f}m), "
                f"Dex5-bottle contact sustained for {contact_streak} physics steps"
            )
            return True
        if viewer is not None:
            viewer.sync()
            time.sleep(1.0 / args.fps)

    lift = contact_scene.get_object_position(model, data)[2] - initial_height
    print(
        f"FAIL: lift={lift:.4f}m, required={args.lift_threshold:.4f}m; "
        f"longest final contact streak={contact_streak}/{args.contact_steps}"
    )
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Physically grasp and lift a dynamic bottle with the right Dex5 hand in MuJoCo.")
    parser.add_argument("--urdf", type=Path, default=DEX5_RIGHT_URDF, help="Right Dex5 URDF path.")
    parser.add_argument("--q-ref", default=None, help="JSON list or file containing a 16-element q_ref.")
    parser.add_argument("--object-pos", type=float, nargs=3, default=[0.0, 0.055, -0.005], help="Initial bottle free-body position.")
    parser.add_argument("--object-mass", type=float, default=0.02)
    parser.add_argument("--friction", default="3.0 0.02 0.001", help="Sliding/torsional/rolling friction triple.")
    parser.add_argument("--gravity", type=float, default=-9.81)
    parser.add_argument("--timestep", type=float, default=0.001)
    parser.add_argument("--steps", type=int, default=None, help="Maximum physics steps; defaults to the full phase sequence.")
    parser.add_argument("--approach-steps", type=int, default=180)
    parser.add_argument("--close-steps", type=int, default=220)
    parser.add_argument("--lift-steps", type=int, default=280)
    parser.add_argument("--hold-steps", type=int, default=160)
    parser.add_argument("--lift-distance", type=float, default=0.10)
    parser.add_argument("--lift-threshold", type=float, default=0.05)
    parser.add_argument("--contact-steps", type=int, default=30)
    parser.add_argument("--simplified", action="store_true", help="Use simple sphere geoms for Dex5 links.")
    parser.add_argument("--viewer", action="store_true", help="Open an interactive MuJoCo viewer.")
    parser.add_argument("--fps", type=float, default=60.0)
    args = parser.parse_args()
    args.object = "bottle"
    _validate_args(args)
    q_ref = parse_q_ref(args.q_ref)
    if q_ref is None:
        q_ref = DEFAULT_Q_REF.copy()
    if q_ref.shape != (16,):
        raise ValueError("q_ref must contain exactly 16 values")

    kinematics, model, temp_dir = build_scene(args)
    try:
        data = mujoco.MjData(model)
        contact_scene.set_object_pose(model, data, np.asarray(args.object_pos, dtype=np.float64))
        phase, base_pos, _, _ = trajectory_state(0, np.asarray(args.object_pos), args)
        contact_scene.set_base_pose(model, data, base_pos, contact_scene._base_orientation_quat())
        apply_q_ref(model, data, kinematics, np.zeros(16, dtype=np.float32), reset_qpos=False)
        contact_scene.set_robot_collision(model, False)
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        print("Dex5 dynamic bottle grasp-and-lift scene loaded")
        print(f"q_ref source: {'--q-ref' if args.q_ref is not None else 'DEFAULT_Q_REF'}")
        if args.viewer:
            mujoco_viewer = importlib.import_module("mujoco.viewer")
            with mujoco_viewer.launch_passive(model, data) as viewer:
                success = run(model, data, kinematics, q_ref, args, viewer)
            return 0 if success else 1
        return 0 if run(model, data, kinematics, q_ref, args) else 1
    finally:
        temp_dir.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
