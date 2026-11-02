from __future__ import annotations

import argparse
import importlib
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from retargeter.dex5_retargeting import MANO_PALM_VERTEX_IDS, MANO_TIP_VERTEX_IDS
from simulation.hrdexdb_mano_retarget_mujoco import iter_mano_vertex_frames


TIP_VERTEX_IDS = set(MANO_TIP_VERTEX_IDS.values())
PALM_VERTEX_IDS = set(MANO_PALM_VERTEX_IDS)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _load_frames(path: Path, max_frames: int | None) -> list[np.ndarray]:
    frames = [vertices for _, vertices in iter_mano_vertex_frames(path, max_frames=max_frames)]
    if not frames:
        raise ValueError(f"No MANO frames found in {path}")
    normalized: list[np.ndarray] = []
    for frame in frames:
        vertices = np.asarray(frame, dtype=np.float32)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError(f"Expected MANO vertices with shape (N, 3), got {vertices.shape}")
        if len(vertices) <= max(TIP_VERTEX_IDS | PALM_VERTEX_IDS):
            raise ValueError(f"Expected at least 746 MANO vertices, got {len(vertices)}")
        normalized.append(vertices)
    return normalized


def _display_vertices(vertices: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    display = vertices.astype(np.float64) * args.scale
    if args.center:
        display -= display[list(PALM_VERTEX_IDS)].mean(axis=0)
    return display + np.asarray(args.offset, dtype=np.float64)


def _site_rgba(vertex_id: int) -> str:
    if vertex_id in TIP_VERTEX_IDS:
        return "0.95 0.20 0.10 1"
    if vertex_id in PALM_VERTEX_IDS:
        return "0.10 0.75 0.95 1"
    return "0.82 0.88 0.95 1"


def _build_model(vertex_count: int, site_size: float) -> mujoco.MjModel:
    root = ET.Element("mujoco", {"model": "mano_raw_visualization"})
    ET.SubElement(root, "option", {"gravity": "0 0 0"})
    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "light", {"pos": "0.3 -0.4 0.8", "dir": "-0.2 0.3 -0.8", "diffuse": "1 1 1"})
    ET.SubElement(worldbody, "camera", {"name": "mano_camera", "pos": "0.0 -0.55 0.12", "xyaxes": "1 0 0 0 0 1"})
    hand = ET.SubElement(worldbody, "body", {"name": "mano_raw_vertices"})
    for vertex_id in range(vertex_count):
        ET.SubElement(
            hand,
            "site",
            {
                "name": f"mano_vertex_{vertex_id}",
                "type": "sphere",
                "pos": "0 0 0",
                "size": str(site_size * (1.6 if vertex_id in TIP_VERTEX_IDS else 1.0)),
                "rgba": _site_rgba(vertex_id),
            },
        )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def _set_frame(model: mujoco.MjModel, data: mujoco.MjData, vertices: np.ndarray, args: argparse.Namespace) -> None:
    display = _display_vertices(vertices, args)
    model.site_pos[: len(display)] = display
    mujoco.mj_forward(model, data)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize raw MANO vertices in MuJoCo before Dex5 retargeting.")
    parser.add_argument("--mano-sequence", type=Path, required=True, help="MANO .obj, .npy, .npz, .json file or sequence folder.")
    parser.add_argument("--max-frames", type=_positive_int, default=None, help="Limit the number of loaded frames.")
    parser.add_argument("--frame", type=int, default=None, help="Show one zero-based frame instead of animating.")
    parser.add_argument("--fps", type=_positive_float, default=20.0)
    parser.add_argument("--scale", type=_positive_float, default=1.0, help="Scale MANO coordinates for display.")
    parser.add_argument("--offset", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="World offset x y z.")
    parser.add_argument("--site-size", type=_positive_float, default=0.0025, help="MANO vertex sphere radius in meters.")
    parser.add_argument("--no-center", dest="center", action="store_false", help="Do not center frames at the MANO palm landmarks.")
    parser.set_defaults(center=True)
    parser.add_argument("--viewer", action="store_true", help="Open the interactive MuJoCo viewer.")
    args = parser.parse_args()
    if args.frame is not None and args.frame < 0:
        parser.error("--frame must be nonnegative")
    return args


def main() -> int:
    args = _parse_args()
    frames = _load_frames(args.mano_sequence, args.max_frames)
    if args.frame is not None and args.frame >= len(frames):
        raise ValueError(f"--frame {args.frame} is outside the loaded frame range 0..{len(frames) - 1}")

    model = _build_model(len(frames[0]), args.site_size)
    data = mujoco.MjData(model)
    print(f"loaded {len(frames)} raw MANO frame(s), {len(frames[0])} vertices; no Dex5 retargeting applied")

    if not args.viewer:
        _set_frame(model, data, frames[args.frame or 0], args)
        print("Use --viewer to open the MuJoCo visualization.")
        return 0

    mujoco_viewer = importlib.import_module("mujoco.viewer")
    with mujoco_viewer.launch_passive(model, data) as viewer:
        frame_ids = [args.frame] if args.frame is not None else list(range(len(frames)))
        frame_index = 0
        while viewer.is_running():
            _set_frame(model, data, frames[frame_ids[frame_index]], args)
            viewer.sync()
            if args.frame is None:
                frame_index = (frame_index + 1) % len(frame_ids)
            time.sleep(1.0 / args.fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())