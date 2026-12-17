"""Trajectory archive export for refined hand-motion sequences."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hand_motion._core.constants import SIDES
from hand_motion._core.refinement.motion import METHOD_ALIASES, refine
from hand_motion._core.utils import atomic_savez


def export(recording, config, destination, method="structured_init", checkpoint=None):
    method = METHOD_ALIASES.get(method, method)
    outputs = [refine(recording, s, config, method, checkpoint) for s in range(2)]
    joints = np.stack([o["joints"] for o in outputs], 1)
    valid = np.stack([o["valid"] for o in outputs], 1)
    available = np.stack([o["available"] for o in outputs], 1)
    arrays = {
        "joints_camera": joints,
        "joints_relative": joints - joints[:, :, :1],
        "wrist_camera": joints[:, :, 0],
        "joints_raw_camera": recording.raw,
        "confidence": recording.confidence,
        "available": available,
        "valid": valid,
        "reconstructed": valid & ~available,
        "frame_indices": recording.frame_indices,
        "timestamps": recording.timestamps,
    }
    root_rotation = np.full((len(recording.raw), 2, 3, 3), np.nan)
    for side, output in enumerate(outputs):
        if output["rotations"] is not None:
            root_rotation[:, side] = output["rotations"][:, 0]
        elif method == "raw" and recording.pose is not None and recording.crop_rotations is not None:
            mirror = np.diag([-1., 1., 1.]) if side == 0 else np.eye(3)
            local = Rotation.from_rotvec(recording.pose[:, side, 0]).as_matrix()
            crop = recording.crop_rotations[:, side]
            root_rotation[:, side] = mirror @ (crop @ mirror @ local @ mirror) @ mirror
    root_rotation[~valid] = np.nan
    arrays["root_rotation_camera_canonical"] = root_rotation
    if method in (
        "shape",
        "articulation",
        "structured_init",
        "const_rot_control",
        "orientation_refined",
        "wrist_refined",
        "refined",
    ):
        n = len(recording.raw)
        arrays["mano_rotations"] = np.full((n, 2, 16, 3, 3), np.nan)
        arrays["wrist_rotation_camera"] = np.full((n, 2, 3, 3), np.nan)
        arrays["betas"] = np.full((n, 2, 10), np.nan)
        for side, output in enumerate(outputs):
            if output["rotations"] is not None:
                arrays["mano_rotations"][:, side] = output["rotations"]
                arrays["wrist_rotation_camera"][:, side] = output["wrist_rotation"]
                arrays["betas"][:, side] = output["betas"]
        for key in ("mano_rotations", "wrist_rotation_camera", "betas"):
            arrays[key][~valid] = np.nan
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / (recording.key.replace("/", "_") + ".npz")
    metadata = {
        "schema_version": 1,
        "source": recording.key,
        "method": method,
        "unit": "metre",
        "fps": config.fps,
        "hand_order": list(SIDES),
        "joint_order": "openpose21",
        "coordinates": "camera",
        "camera_axes": {"x": "right", "y": "down", "z": "forward"},
        "config": asdict(config),
        "rotation_convention": (
            "MANO rotations canonical right (root includes camera orientation); "
            "wrist_rotation_camera original-handedness"
        ),
        "gap_policy": "short bounded interpolation only",
        "absolute_depth_bias_recovery_guaranteed": False,
    }
    atomic_savez(path, **arrays, meta=json.dumps(metadata))
    return path
