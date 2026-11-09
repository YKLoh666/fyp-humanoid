from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- crops and frame offsets
# Source: ARCTIC's scripts_data/crop_images.py (commit 7e3f736). The stored 2D joints and boxes are in
# FULL-resolution pixels (about 2800x2000). Each allocentric image (views 1-8) was cut to a square centred
# on the stored box (cx, cy, scale) with side 200*scale*LOOSE_FACTOR, then resized to CROP_SIZE x CROP_SIZE.
# The egocentric view (0) is only resized by EGO_SCALE. Verify on your data with an overlay.
CROP_SIZE = 1000
LOOSE_FACTOR = 1.5
EGO_SCALE = 0.3


def crop_box(bbox) -> tuple[float, float, float]:
    """bbox = (cx, cy, scale) as stored. Returns (x0, y0, side) of the square cut out of the full image."""
    cx, cy, scale = np.asarray(bbox, dtype=np.float64)[:3]
    side = 200.0 * scale * LOOSE_FACTOR
    return cx - side / 2, cy - side / 2, side


def full_to_crop(pts, bbox) -> np.ndarray:
    """Full-resolution pixel coordinates (..., 2) -> coordinates in the CROP_SIZE x CROP_SIZE crop."""
    x0, y0, side = crop_box(bbox)
    return (np.asarray(pts, dtype=np.float64) - np.array([x0, y0])) * (CROP_SIZE / side)


def crop_to_full(pts, bbox) -> np.ndarray:
    """Inverse of full_to_crop."""
    x0, y0, side = crop_box(bbox)
    return np.asarray(pts, dtype=np.float64) * (side / CROP_SIZE) + np.array([x0, y0])


def map_points(pts, bbox, cropped: bool = False, view: int = 1) -> np.ndarray:
    """Stored full-resolution points -> the pixel space of the image you are using.

    cropped=False: the full-resolution image, points returned unchanged.
    cropped=True:  the downloaded crop. Allocentric views (1-8) are cut around bbox and resized to CROP_SIZE;
                   the egocentric view (0) is only resized by EGO_SCALE.
    """
    pts = np.asarray(pts, dtype=np.float64)
    if not cropped:
        return pts
    return pts * EGO_SCALE if int(view) == 0 else full_to_crop(pts, bbox)


def ioi_offset(misc: dict, subject: str) -> int:
    """Per-subject offset between image numbers and ground-truth frame indices (misc.json)."""
    try:
        return int(misc[subject]["ioi_offset"])
    except (KeyError, TypeError, ValueError) as e:
        raise KeyError(f"no usable misc[{subject!r}]['ioi_offset']; misc keys: {list(misc)[:10]}") from e


def image_number(frame_gt: int, offset: int) -> int:
    return frame_gt + offset


def gt_frame(image_no: int, offset: int) -> int:
    return image_no - offset
