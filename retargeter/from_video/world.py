"""Hand keypoints from camera coordinates to the world frame the retargeter uses (z up, metres).

hand_motion gives joints in camera axes (x right, y down, z forward), which move with the camera.
The camera's pose turns them into world coordinates:

* per frame, e.g. ARCTIC's egocentric camera (``cam_R``, ``cam_T`` in an export such as
  ``data/ketchup_grab_01.npz``, ``meta.config.extrinsics_mode`` "w2c": ``p_cam = R p_world + T``),
  or later a SLAM track;
* one fixed pose for a camera on a tripod (the same arrays with one row, broadcast).

The formulas are hand_motion's ``geometry.world_to_cam`` / ``cam_to_world``. For ARCTIC exports
``cam_to_world(*_gt_cam, cam_R, cam_T)`` reproduces ``*_gt_world`` to under 0.001 mm.
"""

from __future__ import annotations

import numpy as np

MODES = ("w2c", "c2w")


def _broadcast(rotation: np.ndarray, translation: np.ndarray, frames: int) -> tuple[np.ndarray, np.ndarray]:
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    if rotation.shape == (3, 3):
        rotation = rotation[None]
    if translation.shape == (3,):
        translation = translation[None]
    if rotation.shape[1:] != (3, 3) or translation.shape[1:] != (3,):
        raise ValueError(f"camera rotation must be (T, 3, 3) or (3, 3) and translation (T, 3) or (3,), "
                         f"got {rotation.shape} and {translation.shape}")
    if len(rotation) == 1:
        rotation = np.repeat(rotation, frames, axis=0)
    if len(translation) == 1:
        translation = np.repeat(translation, frames, axis=0)
    if len(rotation) != frames or len(translation) != frames:
        raise ValueError(f"{frames} frames of points but {len(rotation)} camera rotations and {len(translation)} translations")
    return rotation, translation


def cam_to_world(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray, mode: str = "w2c") -> np.ndarray:
    """(T, ..., 3) camera-frame points in world coordinates. ``mode`` says what (rotation, translation) is:
    "w2c" world to camera (``p_cam = R p_world + T``, ARCTIC exports), "c2w" camera to world. NaN stays NaN."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    points = np.asarray(points, dtype=np.float64)
    if points.ndim < 2 or points.shape[-1] != 3:
        raise ValueError(f"points must be (T, ..., 3), got {points.shape}")
    frames = len(points)
    rotation, translation = _broadcast(rotation, translation, frames)
    flat = points.reshape(frames, -1, 3)
    if mode == "w2c":
        world = np.einsum("nji,nik->njk", flat - translation[:, None], rotation)  # R^T (p - T)
    else:
        world = np.einsum("nki,nji->njk", rotation, flat) + translation[:, None]  # R p + T
    return world.reshape(points.shape)


def world_to_cam(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray, mode: str = "w2c") -> np.ndarray:
    """The inverse of ``cam_to_world``."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    points = np.asarray(points, dtype=np.float64)
    frames = len(points)
    rotation, translation = _broadcast(rotation, translation, frames)
    flat = points.reshape(frames, -1, 3)
    if mode == "w2c":
        camera = np.einsum("nki,nji->njk", rotation, flat) + translation[:, None]
    else:
        camera = np.einsum("nji,nik->njk", flat - translation[:, None], rotation)
    return camera.reshape(points.shape)
