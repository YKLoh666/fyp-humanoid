from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path
from typing import Iterable

import mujoco
import numpy as np

from retargeter.dex5_retargeting import Dex5Retargeter, extract_human_hand_state_from_mano_vertices, load_mano_obj_vertices
from simulation.mujoco_dex5_qref_test import (
    DEX5_LEFT_URDF,
    DEX5_RIGHT_URDF,
    apply_q_ref,
    launch_viewer,
    load_bimanual_dex5_model,
    load_dex5_model,
)


FRAME_SUFFIXES = {".obj", ".npy", ".npz", ".json"}


def _iter_frame_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"MANO sequence path does not exist: {path}")
    frames = [frame for frame in path.rglob("*") if frame.is_file() and frame.suffix.lower() in FRAME_SUFFIXES]
    if not frames:
        raise ValueError(f"No MANO frame files found under {path}. Expected .obj, .npy, .npz, or .json frames.")
    return sorted(frames, key=lambda frame: frame.as_posix())


def _load_json_vertices(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        for key in ("vertices", "verts", "mano_vertices", "hand_vertices"):
            if key in payload:
                payload = payload[key]
                break
    return np.asarray(payload, dtype=np.float32)


def _load_npz_vertices(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        for key in ("vertices", "verts", "mano_vertices", "hand_vertices"):
            if key in archive:
                return np.asarray(archive[key], dtype=np.float32)
        if len(archive.files) == 1:
            return np.asarray(archive[archive.files[0]], dtype=np.float32)
    raise ValueError(f"Could not find MANO vertices in {path}. Expected one of: vertices, verts, mano_vertices, hand_vertices.")


def load_mano_vertices_file(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".obj":
        return load_mano_obj_vertices(path)
    if suffix == ".npy":
        return np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if suffix == ".npz":
        return _load_npz_vertices(path)
    if suffix == ".json":
        return _load_json_vertices(path)
    raise ValueError(f"Unsupported MANO frame format: {path}")


def iter_mano_vertex_frames(path: Path, max_frames: int | None = None) -> Iterable[tuple[Path, np.ndarray]]:
    for index, frame_path in enumerate(_iter_frame_files(path)):
        if max_frames is not None and index >= max_frames:
            break
        vertices = load_mano_vertices_file(frame_path)
        vertices = np.asarray(vertices, dtype=np.float32)
        if vertices.ndim == 3:
            for sequence_index, frame_vertices in enumerate(vertices):
                yield Path(f"{frame_path}#{sequence_index}"), np.asarray(frame_vertices, dtype=np.float32)
        else:
            yield frame_path, vertices


def retarget_mano_sequence(sequence_path: Path, urdf_path: Path, steps: int, max_frames: int | None) -> list[np.ndarray]:
    retargeter = Dex5Retargeter(urdf_path)
    q_refs: list[np.ndarray] = []
    previous_q_ref: np.ndarray | None = None
    for frame_path, vertices in iter_mano_vertex_frames(sequence_path, max_frames=max_frames):
        human_state = extract_human_hand_state_from_mano_vertices(vertices)
        result = retargeter.retarget(human_state, initial_q_ref=previous_q_ref, steps=steps)
        q_refs.append(result.q_ref)
        previous_q_ref = result.q_ref
        print(f"retargeted frame {len(q_refs):04d}: {frame_path} loss={result.loss:.8f}")
    if not q_refs:
        raise ValueError(f"No MANO frames were loaded from {sequence_path}")
    return q_refs


def play_single_hand(q_refs: list[np.ndarray], urdf_path: Path, fps: float, viewer: bool, simplify_geometry: bool) -> None:
    kinematics, model, loaded_urdf = load_dex5_model(urdf_path, simplify_geometry=simplify_geometry)
    try:
        data = mujoco.MjData(model)
        if viewer:
            mujoco_viewer = importlib.import_module("mujoco.viewer")

            frame_delay = 1.0 / fps
            with mujoco_viewer.launch_passive(model, data) as scene_viewer:
                frame_index = 0
                while scene_viewer.is_running():
                    apply_q_ref(model, data, kinematics, q_refs[frame_index], reset_qpos=True)
                    scene_viewer.sync()
                    frame_index = (frame_index + 1) % len(q_refs)
                    time.sleep(frame_delay)
        else:
            apply_q_ref(model, data, kinematics, q_refs[-1], reset_qpos=True)
            print(f"loaded {len(q_refs)} retargeted frames into one Dex5 MuJoCo model")
    finally:
        if hasattr(loaded_urdf, "cleanup"):
            loaded_urdf.cleanup()
        else:
            loaded_urdf.unlink(missing_ok=True)


def play_bimanual(
    right_q_refs: list[np.ndarray],
    left_q_refs: list[np.ndarray],
    right_urdf: Path,
    left_urdf: Path,
    fps: float,
    viewer: bool,
    simplify_geometry: bool,
) -> None:
    (right_kinematics, left_kinematics), model, temp_dir = load_bimanual_dex5_model(right_urdf, left_urdf, simplify_geometry=simplify_geometry)
    try:
        data = mujoco.MjData(model)
        frame_count = min(len(right_q_refs), len(left_q_refs))
        if viewer:
            mujoco_viewer = importlib.import_module("mujoco.viewer")

            frame_delay = 1.0 / fps
            with mujoco_viewer.launch_passive(model, data) as scene_viewer:
                frame_index = 0
                while scene_viewer.is_running():
                    data.qpos[:] = 0.0
                    apply_q_ref(model, data, right_kinematics, right_q_refs[frame_index], reset_qpos=False)
                    apply_q_ref(model, data, left_kinematics, left_q_refs[frame_index], reset_qpos=False)
                    scene_viewer.sync()
                    frame_index = (frame_index + 1) % frame_count
                    time.sleep(frame_delay)
        else:
            data.qpos[:] = 0.0
            apply_q_ref(model, data, right_kinematics, right_q_refs[-1], reset_qpos=False)
            apply_q_ref(model, data, left_kinematics, left_q_refs[-1], reset_qpos=False)
            print(f"loaded {frame_count} paired retargeted frames into one bimanual Dex5 MuJoCo model")
    finally:
        temp_dir.cleanup()


def save_q_refs(path: Path, q_refs: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.stack(q_refs).astype(np.float32))
    print(f"saved q_ref sequence: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retarget extracted HRDexDB MANO grasping sequences to Dex5 and show them in MuJoCo.")
    parser.add_argument("--mano-sequence", type=Path, required=True, help="Folder or file containing extracted MANO vertices/OBJ frames.")
    parser.add_argument("--left-mano-sequence", type=Path, default=None, help="Optional left-hand sequence for bimanual playback.")
    parser.add_argument("--urdf", type=Path, default=DEX5_RIGHT_URDF)
    parser.add_argument("--right-urdf", type=Path, default=DEX5_RIGHT_URDF)
    parser.add_argument("--left-urdf", type=Path, default=DEX5_LEFT_URDF)
    parser.add_argument("--both", action="store_true", help="Retarget and play both hands in one MuJoCo scene.")
    parser.add_argument("--steps", type=int, default=80, help="Optimization steps per MANO frame.")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit frames for quick checks.")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--save-q-ref", type=Path, default=None, help="Optional .npy output path for the right/single-hand q_ref sequence.")
    parser.add_argument("--save-left-q-ref", type=Path, default=None, help="Optional .npy output path for the left-hand q_ref sequence.")
    parser.add_argument("--simplified", action="store_true", help="Replace meshes with simple spheres for debugging model load issues.")
    parser.add_argument("--viewer", action="store_true", help="Animate the retargeted sequence in MuJoCo viewer.")
    args = parser.parse_args()

    if args.fps <= 0:
        raise ValueError("--fps must be greater than zero")

    if args.both:
        left_sequence = args.left_mano_sequence or args.mano_sequence
        right_q_refs = retarget_mano_sequence(args.mano_sequence, args.right_urdf, args.steps, args.max_frames)
        left_q_refs = retarget_mano_sequence(left_sequence, args.left_urdf, args.steps, args.max_frames)
        if args.save_q_ref is not None:
            save_q_refs(args.save_q_ref, right_q_refs)
        if args.save_left_q_ref is not None:
            save_q_refs(args.save_left_q_ref, left_q_refs)
        play_bimanual(right_q_refs, left_q_refs, args.right_urdf, args.left_urdf, args.fps, args.viewer, args.simplified)
        return

    q_refs = retarget_mano_sequence(args.mano_sequence, args.urdf, args.steps, args.max_frames)
    if args.save_q_ref is not None:
        save_q_refs(args.save_q_ref, q_refs)
    play_single_hand(q_refs, args.urdf, args.fps, args.viewer, args.simplified)


if __name__ == "__main__":
    main()
