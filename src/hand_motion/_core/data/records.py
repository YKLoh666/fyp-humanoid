"""Frozen WiLoR recordings, GT supervision, and evaluation-only visibility diagnostics."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hand_motion._core.config import Config
from hand_motion._core.constants import SIDES
from hand_motion._core.geometry import crop_rotation
from hand_motion._core.utils import runs


@dataclass
class Recording:
    subject: str
    name: str
    split: str
    raw: np.ndarray
    gt: np.ndarray
    confidence: np.ndarray
    frame_indices: np.ndarray
    timestamps: np.ndarray
    rotations: np.ndarray | None
    intrinsics: np.ndarray
    image_paths: np.ndarray
    metadata: dict
    visibility: np.ndarray | None = None
    visibility_known: np.ndarray | None = None
    physical_occlusion: np.ndarray | None = None
    object_occlusion: np.ndarray | None = None
    object_occlusion_known: np.ndarray | None = None
    hand_occlusion: np.ndarray | None = None
    hand_occlusion_known: np.ndarray | None = None
    out_of_frame: np.ndarray | None = None
    pose: np.ndarray | None = None
    betas: np.ndarray | None = None
    crop_rotations: np.ndarray | None = None
    gt_root_rotations: np.ndarray | None = None

    @property
    def key(self):
        return f"{self.subject}/{self.name}"


def load_sequence(path):
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in archive.files}
    key = "meta" if "meta" in result else "metadata"
    result[key] = json.loads(str(result[key]))
    return result


def load_recording(path, cfg=None):
    cfg = cfg or Config()
    d = load_sequence(path)
    meta = d.get("meta", d.get("metadata"))
    subject, name = meta["subject"], meta.get("seq", meta.get("sequence"))
    if meta.get("unit", "metre") != "metre" or meta.get("coordinate_system", "camera") != "camera":
        raise ValueError(f"{path}: camera-frame metres required")
    split = (
        "train"
        if subject in cfg.train_subjects
        else "val"
        if subject in cfg.val_subjects
        else "test"
        if subject in cfg.test_subjects
        else "excluded"
    )
    if meta.get("split") != split:
        raise ValueError(f"{path}: subject split disagrees with configuration")
    if "left_pred_cam" not in d:
        raise ValueError(
            f"{path}: expected camera-aligned side_pred_cam arrays; "
            "rebuild paired GT/geometry from retained detection caches"
        )
    raw = np.stack([d[f"{side}_pred_cam"] for side in SIDES], 1)
    gt = np.stack([d.get(f"{side}_gt_cam", np.full_like(raw[:, 0], np.nan)) for side in SIDES], 1)
    confidence = np.stack([d[f"{side}_pred_conf"] for side in SIDES], 1)
    if "frame_indices" not in d:
        raise ValueError(
            f"{path}: missing verified frame mapping; rebuild GT from cached detections"
        )
    indices, annotation = d["frame_indices"], d["annotation_indices"]
    intrinsics = d["K"]
    directory = cfg.data_root / "cropped_images" / subject / name / "0"
    images = np.asarray([str(directory / f"{int(i):05d}.jpg") for i in indices])
    if raw.shape != gt.shape or raw.shape[1:] != (2, 21, 3):
        raise ValueError(f"{path}: expected (T,2,21,3) paired joints")
    n = len(raw)
    if confidence.shape != (n, 2) or not n:
        raise ValueError(f"{path}: invalid confidence shape or empty recording")
    if len(indices) != n or np.any(np.diff(indices) <= 0):
        raise ValueError(f"{path}: frame indices must be strictly increasing")
    misc_path = cfg.data_root / "meta" / "misc.json"
    offset = meta.get("ioi_offset")
    if misc_path.exists():
        reference_offset = json.loads(misc_path.read_text())[subject]["ioi_offset"]
        if offset is not None and offset != reference_offset:
            raise ValueError(f"{path}: stored offset disagrees with ARCTIC metadata")
        offset = reference_offset
    if offset is None or not np.array_equal(indices - offset, annotation):
        raise ValueError(f"{path}: missing/incorrect filename/ioi_offset annotation mapping")
    rotations = d.get("cam_R")
    ego_path = cfg.data_root / "raw_seqs" / subject / f"{name}.egocam.dist.npy"
    if rotations is None and ego_path.exists():
        ego = np.load(ego_path, allow_pickle=True).item()
        rotations = np.asarray(ego["R_k_cam_np"])[annotation]
    if rotations is not None and np.shape(rotations) != (n, 3, 3):
        raise ValueError(f"{path}: malformed camera rotations")
    timestamps = np.asarray(d.get("timestamps", (indices - indices[0]) / 30), float)
    if len(timestamps) != n or np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"{path}: invalid timestamps")
    # This implementation uses fixed-rate differences and never bridges missing source images.
    if not np.all(np.diff(indices) == 1) or not np.allclose(np.diff(timestamps), 1 / 30, atol=1e-6):
        raise ValueError(
            f"{path}: discontinuous/non-30Hz recording; split/resample it before training"
        )
    visibility = (
        np.stack([d[f"{side}_vis_mask"] for side in SIDES], 1) if "left_vis_mask" in d else None
    )
    known = (
        np.stack([d[f"{side}_visibility_known"] for side in SIDES], 1)
        if "left_visibility_known" in d
        else None
    )
    physical = None
    if all(f"{side}_vis_occluded_obj" in d and f"{side}_vis_occluded_hand" in d for side in SIDES):
        physical = np.stack(
            [d[f"{side}_vis_occluded_obj"] | d[f"{side}_vis_occluded_hand"] for side in SIDES], 1
        ).astype(bool)
    parameters = []
    shape = []
    crop = []
    for side in SIDES:
        orient = d.get(f"{side}_pred_global_orient", np.full((n, 3), np.nan)).reshape(n, 1, 3)
        fingers = d.get(f"{side}_pred_hand_pose", np.full((n, 15, 3), np.nan))
        aa = np.concatenate((orient, fingers), 1).copy()
        if side == "left":
            aa[..., 1:] *= -1  # WiLoR's output axis-angle reflection -> canonical right
        parameters.append(aa)
        shape.append(d.get(f"{side}_pred_betas", np.full((n, 10), np.nan)))
        boxes = d.get(f"{side}_pred_box", np.full((n, 4), np.nan))
        alpha = float(meta.get("config", {}).get("crop_alpha", 1.0))
        crop.append(
            np.stack(
                [
                    crop_rotation(b, intrinsics, alpha) if np.isfinite(b).all() else np.eye(3)
                    for b in boxes
                ]
            )
        )
    return Recording(
        subject,
        name,
        split,
        raw.astype(np.float32),
        gt.astype(np.float32),
        confidence.astype(np.float32),
        indices,
        timestamps,
        rotations,
        intrinsics,
        images,
        meta,
        visibility,
        known,
        physical,
        pose=np.stack(parameters, 1),
        betas=np.stack(shape, 1),
        crop_rotations=np.stack(crop, 1),
        gt_root_rotations=(
            np.stack([d[f"{side}_gt_wrist_R_world"] for side in SIDES], 1)
            if all(f"{side}_gt_wrist_R_world" in d for side in SIDES)
            else None
        ),
        **(
            {
                name: np.stack([d[f"{side}_{key}"] for side in SIDES], 1).astype(bool)
                for name, key in (
                    ("object_occlusion", "vis_occluded_obj"),
                    ("object_occlusion_known", "vis_obj_known"),
                    ("hand_occlusion", "vis_occluded_hand"),
                    ("hand_occlusion_known", "vis_hand_known"),
                    ("out_of_frame", "vis_out_of_frame"),
                )
            }
            if "left_vis_obj_known" in d
            else {}
        ),
    )


def load_recordings(directory, splits=None, cfg=None):
    source = Path(directory)
    files = [source] if source.is_file() else sorted(
        p for p in source.rglob("*.npz") if not p.name.endswith(".tmp.npz")
    )
    recordings = [load_recording(path, cfg) for path in files]
    recordings = [
        r for r in recordings if r.split != "excluded" and (splits is None or r.split in splits)
    ]
    if not recordings:
        raise ValueError(f"no usable paired recordings in {directory}")
    return recordings


def relative(joints, left=False):
    root_valid = np.isfinite(joints[:, 0]).all(-1)
    valid = np.isfinite(joints).all(-1) & root_valid[:, None]
    out = joints - joints[:, :1]
    out[~valid] = np.nan
    if left:
        out[..., 0] *= -1
    return out, valid


def supported(available, max_gap):
    out = available.copy()
    for a, b in runs(~available):
        if a > 0 and b < len(out) and b - a <= max_gap:
            out[a:b] = True
    return out


def interpolate(values, available):
    """Finite internal initialization; exported validity is always separate."""
    result = np.zeros(np.shape(values), dtype=float)
    indices = np.flatnonzero(available)
    if len(indices):
        flat = values.reshape(len(values), -1)
        filled = result.reshape(len(values), -1)
        for k in range(flat.shape[1]):
            filled[:, k] = np.interp(np.arange(len(values)), indices, flat[indices, k])
    return result
