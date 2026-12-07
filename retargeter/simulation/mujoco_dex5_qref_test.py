"""Load the Dex5 URDF in MuJoCo and pose it with a 16-element q_ref.

    python -m simulation.mujoco_dex5_qref_test --q-ref output/keypoints/ketchup_grab_01/right/q_ref_sequence.npy --viewer
    python -m simulation.mujoco_dex5_qref_test --both --viewer

A q_ref sequence file (T, 16) uses its first row; without --q-ref the hand is open (all zeros).
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from retargeter.dex5_hand import Dex5Hand


DEX5_RIGHT_URDF = Path("assets/robots/Dex5-1P/R/Dex5-URDF-R.urdf")
DEX5_LEFT_URDF = Path("assets/robots/Dex5-1P/L/Dex5-URDF-L.urdf")


def parse_q_ref(value: str | None) -> np.ndarray | None:
    if value is None:
        return None
    path = Path(value)
    if path.is_file():
        if path.suffix == ".npy":
            q_ref = np.load(path)
        else:
            text = path.read_text(encoding="utf-8").strip()
            q_ref = np.asarray(json.loads(text), dtype=np.float32)
    else:
        q_ref = np.asarray(json.loads(value), dtype=np.float32)
    q_ref = np.atleast_2d(q_ref)[0].astype(np.float32)
    if q_ref.shape != (16,):
        raise ValueError(f"Expected q_ref shape (16,), got {q_ref.shape}")
    return q_ref


def _mujoco_ready_urdf_root(urdf_path: Path, simplify_geometry: bool) -> ET.Element:
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    compiler = root.find("mujoco/compiler")
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)

    if simplify_geometry:
        for geometry in root.findall(".//geometry"):
            for child in list(geometry):
                geometry.remove(child)
            sphere = ET.SubElement(geometry, "sphere")
            sphere.set("radius", "0.006")
    else:
        for mesh in root.findall(".//mesh"):
            filename = mesh.attrib.get("filename")
            if filename:
                mesh.set("filename", (urdf_path.parent / filename).resolve().as_posix())

    return root


def write_mujoco_urdf(urdf_path: Path, output_path: Path, simplify_geometry: bool) -> None:
    root = _mujoco_ready_urdf_root(urdf_path, simplify_geometry)
    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)


def write_bimanual_dex5_urdf(right_urdf: Path, left_urdf: Path, output_path: Path, simplify_geometry: bool) -> tuple[Dex5Hand, Dex5Hand]:
    right_kinematics = Dex5Hand(urdf_path=right_urdf)
    left_kinematics = Dex5Hand(urdf_path=left_urdf)
    root = ET.Element("robot", {"name": "Dex5-Bimanual"})
    mujoco_element = ET.SubElement(root, "mujoco")
    ET.SubElement(mujoco_element, "compiler", {"discardvisual": "false"})
    ET.SubElement(root, "link", {"name": "world"})

    for label, urdf_path, kinematics, x_offset in (
        ("right", right_urdf, right_kinematics, -0.08),
        ("left", left_urdf, left_kinematics, 0.08),
    ):
        hand_root = _mujoco_ready_urdf_root(urdf_path, simplify_geometry)
        for child in list(hand_root):
            if child.tag != "mujoco":
                root.append(child)

        fixed_joint = ET.SubElement(root, "joint", {"name": f"world_to_dex5_{label}", "type": "fixed"})
        ET.SubElement(fixed_joint, "origin", {"xyz": f"{x_offset} 0 0", "rpy": "0 0 0"})
        ET.SubElement(fixed_joint, "parent", {"link": "world"})
        ET.SubElement(fixed_joint, "child", {"link": kinematics.root_link})

    ET.ElementTree(root).write(output_path, encoding="utf-8", xml_declaration=True)
    return right_kinematics, left_kinematics


def load_dex5_model(urdf_path: Path, simplify_geometry: bool = False) -> tuple[Dex5Hand, mujoco.MjModel, Path | tempfile.TemporaryDirectory[str]]:
    kinematics = Dex5Hand(urdf_path=urdf_path)
    if simplify_geometry:
        temp_dir = tempfile.TemporaryDirectory(prefix="dex5_mujoco_")
        safe_urdf_path = Path(temp_dir.name) / urdf_path.name
        write_mujoco_urdf(urdf_path, safe_urdf_path, simplify_geometry=True)
        model = mujoco.MjModel.from_xml_path(str(safe_urdf_path))
        return kinematics, model, temp_dir

    file_descriptor, normalized_urdf = tempfile.mkstemp(prefix=f".{urdf_path.stem}_", suffix=".urdf", dir=urdf_path.parent)
    os.close(file_descriptor)
    normalized_urdf_path = Path(normalized_urdf)
    write_mujoco_urdf(urdf_path, normalized_urdf_path, simplify_geometry=False)
    try:
        model = mujoco.MjModel.from_xml_path(str(normalized_urdf_path))
    except Exception:
        normalized_urdf_path.unlink(missing_ok=True)
        raise
    return kinematics, model, normalized_urdf_path


def load_bimanual_dex5_model(
    right_urdf: Path,
    left_urdf: Path,
    simplify_geometry: bool = False,
) -> tuple[tuple[Dex5Hand, Dex5Hand], mujoco.MjModel, tempfile.TemporaryDirectory[str]]:
    temp_dir = tempfile.TemporaryDirectory(prefix="dex5_bimanual_mujoco_")
    combined_urdf_path = Path(temp_dir.name) / "dex5_bimanual.urdf"
    kinematics = write_bimanual_dex5_urdf(right_urdf, left_urdf, combined_urdf_path, simplify_geometry=simplify_geometry)
    try:
        model = mujoco.MjModel.from_xml_path(str(combined_urdf_path))
    except Exception:
        temp_dir.cleanup()
        raise
    return kinematics, model, temp_dir


def apply_q_ref(model: mujoco.MjModel, data: mujoco.MjData, kinematics: Dex5Hand, q_ref: np.ndarray, *, reset_qpos: bool = True) -> np.ndarray:
    full_qpos = kinematics.full_qpos_from_q_ref(q_ref).detach().cpu().numpy()
    if reset_qpos:
        data.qpos[:] = 0.0
    for joint_name, joint_value in zip(kinematics.joint_names, full_qpos):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Joint {joint_name!r} from URDF parser is missing in MuJoCo model")
        qpos_address = model.jnt_qposadr[joint_id]
        data.qpos[qpos_address] = float(joint_value)
    mujoco.mj_forward(model, data)
    return full_qpos


def make_q_ref(q_ref_value: str | None) -> np.ndarray:
    explicit = parse_q_ref(q_ref_value)
    return np.zeros(16, dtype=np.float32) if explicit is None else explicit


def print_report(model: mujoco.MjModel, data: mujoco.MjData, kinematics: Dex5Hand, q_ref: np.ndarray, full_qpos: np.ndarray) -> None:
    print("robot:", kinematics.robot_name)
    print("urdf_side:", kinematics.side)
    print("command_joint_names:", kinematics.command_joint_names)
    print("q_ref:", np.array2string(q_ref, precision=5, separator=", "))
    print("full_qpos:", np.array2string(full_qpos, precision=5, separator=", "))
    print("\nMuJoCo joint qpos:")
    for joint_name in kinematics.joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        qpos_address = model.jnt_qposadr[joint_id]
        print(f"  {joint_name:12s} {data.qpos[qpos_address]: .6f}")

    print("\nDex5 fingertip body positions:")
    for link_name in (f"Link_14{kinematics.suffix}", f"Link_24{kinematics.suffix}", f"Link_34{kinematics.suffix}", f"Link_44{kinematics.suffix}", f"Link_54{kinematics.suffix}"):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link_name)
        if body_id < 0:
            print(f"  {link_name:12s} missing")
            continue
        print(f"  {link_name:12s} {np.array2string(data.xpos[body_id], precision=5, separator=', ')}")


def launch_viewer(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    import mujoco.viewer

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Dex5 in MuJoCo and test a 16-element q_ref.")
    parser.add_argument("--urdf", type=Path, default=DEX5_RIGHT_URDF)
    parser.add_argument("--both", action="store_true", help="Load both Dex5 hands into one MuJoCo scene.")
    parser.add_argument("--right-urdf", type=Path, default=DEX5_RIGHT_URDF)
    parser.add_argument("--left-urdf", type=Path, default=DEX5_LEFT_URDF)
    parser.add_argument(
        "--q-ref", default=None, help="JSON list, .json/.txt file, or .npy file (16 joints, or (T, 16): first row)."
    )
    parser.add_argument("--right-q-ref", default=None, help="q_ref for the right hand with --both (default: --q-ref).")
    parser.add_argument("--left-q-ref", default=None, help="q_ref for the left hand with --both (default: --q-ref).")
    parser.add_argument("--simplified", action="store_true", help="Replace meshes with simple spheres for debugging model load issues.")
    parser.add_argument("--viewer", action="store_true", help="Open the MuJoCo interactive viewer after applying q_ref.")
    args = parser.parse_args()

    if args.both:
        (right_kinematics, left_kinematics), model, temp_dir = load_bimanual_dex5_model(args.right_urdf, args.left_urdf, simplify_geometry=args.simplified)
        try:
            data = mujoco.MjData(model)
            right_q_ref = make_q_ref(args.right_q_ref or args.q_ref)
            left_q_ref = make_q_ref(args.left_q_ref or args.q_ref)
            data.qpos[:] = 0.0
            right_full_qpos = apply_q_ref(model, data, right_kinematics, right_q_ref, reset_qpos=False)
            left_full_qpos = apply_q_ref(model, data, left_kinematics, left_q_ref, reset_qpos=False)
            print_report(model, data, right_kinematics, right_q_ref, right_full_qpos)
            print()
            print_report(model, data, left_kinematics, left_q_ref, left_full_qpos)
            if args.viewer:
                launch_viewer(model, data)
        finally:
            temp_dir.cleanup()
        return

    q_ref = make_q_ref(args.q_ref)
    kinematics, model, loaded_urdf = load_dex5_model(args.urdf, simplify_geometry=args.simplified)
    try:
        data = mujoco.MjData(model)
        full_qpos = apply_q_ref(model, data, kinematics, q_ref)
        print_report(model, data, kinematics, q_ref, full_qpos)
        if args.viewer:
            launch_viewer(model, data)
    finally:
        if isinstance(loaded_urdf, tempfile.TemporaryDirectory):
            loaded_urdf.cleanup()
        else:
            loaded_urdf.unlink(missing_ok=True)


if __name__ == "__main__":
    main()