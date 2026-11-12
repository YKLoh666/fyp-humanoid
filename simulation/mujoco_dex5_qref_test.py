from __future__ import annotations

import argparse
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from retargeter.dex5_retargeting import Dex5Kinematics, Dex5Retargeter, extract_human_hand_state_from_mano_vertices, load_mano_obj_vertices, _synthetic_human_state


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
    q_ref = q_ref.reshape(-1).astype(np.float32)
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


def write_bimanual_dex5_urdf(right_urdf: Path, left_urdf: Path, output_path: Path, simplify_geometry: bool) -> tuple[Dex5Kinematics, Dex5Kinematics]:
    right_kinematics = Dex5Kinematics(right_urdf)
    left_kinematics = Dex5Kinematics(left_urdf)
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


def load_dex5_model(urdf_path: Path, simplify_geometry: bool = False) -> tuple[Dex5Kinematics, mujoco.MjModel, Path | tempfile.TemporaryDirectory[str]]:
    kinematics = Dex5Kinematics(urdf_path)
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
) -> tuple[tuple[Dex5Kinematics, Dex5Kinematics], mujoco.MjModel, tempfile.TemporaryDirectory[str]]:
    temp_dir = tempfile.TemporaryDirectory(prefix="dex5_bimanual_mujoco_")
    combined_urdf_path = Path(temp_dir.name) / "dex5_bimanual.urdf"
    kinematics = write_bimanual_dex5_urdf(right_urdf, left_urdf, combined_urdf_path, simplify_geometry=simplify_geometry)
    try:
        model = mujoco.MjModel.from_xml_path(str(combined_urdf_path))
    except Exception:
        temp_dir.cleanup()
        raise
    return kinematics, model, temp_dir


def apply_q_ref(model: mujoco.MjModel, data: mujoco.MjData, kinematics: Dex5Kinematics, q_ref: np.ndarray, *, reset_qpos: bool = True) -> np.ndarray:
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


def make_q_ref(args: argparse.Namespace, urdf_path: Path, q_ref_value: str | None) -> np.ndarray:
    explicit = parse_q_ref(q_ref_value)
    if explicit is not None:
        return explicit

    retargeter = Dex5Retargeter(urdf_path)
    if args.mano_obj is None:
        human_state = _synthetic_human_state(retargeter.kinematics.side)
    else:
        human_state = extract_human_hand_state_from_mano_vertices(load_mano_obj_vertices(args.mano_obj))
    return retargeter.retarget(human_state, steps=args.steps).q_ref


def print_report(model: mujoco.MjModel, data: mujoco.MjData, kinematics: Dex5Kinematics, q_ref: np.ndarray, full_qpos: np.ndarray) -> None:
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
    parser.add_argument("--q-ref", default=None, help="JSON list, .json/.txt file, or .npy file containing 16 commanded joints.")
    parser.add_argument("--right-q-ref", default=None, help="Optional q_ref for the right hand when using --both. Defaults to --q-ref or generated q_ref.")
    parser.add_argument("--left-q-ref", default=None, help="Optional q_ref for the left hand when using --both. Defaults to --q-ref or generated q_ref.")
    parser.add_argument("--mano-obj", type=Path, default=None, help="Optional MANO OBJ frame. If omitted and --q-ref is omitted, uses synthetic hand state.")
    parser.add_argument("--steps", type=int, default=250, help="Retargeting optimizer steps when q_ref is generated from MANO/synthetic input.")
    parser.add_argument("--simplified", action="store_true", help="Replace meshes with simple spheres for debugging model load issues.")
    parser.add_argument("--viewer", action="store_true", help="Open the MuJoCo interactive viewer after applying q_ref.")
    args = parser.parse_args()

    if args.both:
        (right_kinematics, left_kinematics), model, temp_dir = load_bimanual_dex5_model(args.right_urdf, args.left_urdf, simplify_geometry=args.simplified)
        try:
            data = mujoco.MjData(model)
            right_q_ref = make_q_ref(args, args.right_urdf, args.right_q_ref or args.q_ref)
            left_q_ref = make_q_ref(args, args.left_urdf, args.left_q_ref or args.q_ref)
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

    q_ref = make_q_ref(args, args.urdf, args.q_ref)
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