"""Paired recordings, wrist-relative preprocessing and context-halo datasets."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import Config
from .constants import SIDES
from .utils import runs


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
    gt = np.stack([d[f"{side}_gt_cam"] for side in SIDES], 1)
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
    files = sorted(p for p in Path(directory).glob("**/*.npz") if not p.name.endswith(".tmp.npz"))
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


def support_mask(available, radius, max_gap):
    """Per-joint support using only original/synthetically surviving observations."""
    support = available.copy()
    for j in range(available.shape[1]):
        for start, end in runs(~available[:, j]):
            if (
                end - start <= max_gap
                and start > 0
                and end < len(available)
                and available[start - 1, j]
                and available[end, j]
            ):
                for t in range(start, end):
                    support[t, j] = t - (start - 1) <= radius and end - t <= radius
    return support


def initialize(pose, available):
    out = np.zeros_like(pose)
    time = np.arange(len(pose))
    for j in range(21):
        anchors = np.flatnonzero(available[:, j])
        if len(anchors):
            for axis in range(3):
                out[:, j, axis] = np.interp(time, anchors, pose[anchors, j, axis])
    out[:, 0] = 0
    return out


def prepare(recording, side, config, rng=None):
    pose, available = relative(recording.raw[:, side], left=side == 0)
    available &= np.isfinite(recording.raw[:, side]).all((1, 2))[:, None]
    target, valid = relative(recording.gt[:, side], left=side == 0)
    confidence = np.nan_to_num(recording.confidence[:, side], nan=0.0, posinf=0.0, neginf=0.0)
    confidence = np.clip(confidence, 0, 1)
    if rng is not None and config.augmentation:
        # Remove observations before interpolating the sequence.
        individual = rng.random(available.shape) < config.joint_mask_probability
        individual[:, 0] = False
        available &= ~individual
        if rng.random() < config.gap_probability:
            start = int(rng.integers(len(pose)))
            length = int(rng.integers(1, 6))
            available[start : start + length] = False
        if rng.random() < config.gap_probability:
            finger = int(rng.integers(5))
            start = int(rng.integers(len(pose)))
            length = int(rng.integers(3, 11))
            available[start : start + length, 1 + finger * 4 : 5 + finger * 4] = False
        noise = rng.normal(0, config.noise_mm / 1000, pose.shape)
        pose = np.where(available[..., None], pose + noise, np.nan)
        pose[:, 0] = 0
    confidence[~available[:, 0]] = 0
    initialized = initialize(pose, available)
    native = support_mask(available, config.radius, config.max_gap)
    common = support_mask(available, config.common_radius, config.max_gap)
    features = np.concatenate(
        (
            initialized.reshape(len(pose), 63) * config.scale,
            available.astype(np.float32),
            confidence[:, None],
        ),
        -1,
    ).astype(np.float32)
    gt = np.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0) * config.scale
    time_reversed = rng is not None and config.augmentation and rng.random() < 0.5
    if time_reversed:
        features, gt, valid, native, common, initialized, available = [
            a[::-1].copy() for a in (features, gt, valid, native, common, initialized, available)
        ]
    return {
        "features": features,
        "target": gt.astype(np.float32),
        "gt_valid": valid,
        "native": native,
        "common": common,
        "initialized": initialized,
        "available": available,
        "time_reversed": time_reversed,
    }


class HaloDataset(Dataset):
    def __init__(self, recordings, config):
        self.config = config
        self.tracks = []
        self.windows = []
        for recording in recordings:
            for side in range(2):
                detected = np.isfinite(recording.raw[:, side]).all((1, 2))
                if detected.sum() < config.min_detections:
                    continue
                index = len(self.tracks)
                self.tracks.append((recording, side))
                self.windows.extend(
                    (index, start) for start in range(0, len(detected), config.train_stride)
                )
        if not self.windows:
            raise ValueError("no eligible training tracks")
        self.refresh()

    def __len__(self):
        return len(self.windows)

    def refresh(self):
        rng = np.random.default_rng(int(np.random.randint(2**31)))
        self.prepared = [
            prepare(recording, side, self.config, rng) for recording, side in self.tracks
        ]

    def sampling_weights(self):
        """Half uniform / half group-balanced; cap rare-window weights at 3x."""
        from .visibility import occlusion_groups

        groups = []
        annotations = []
        has_known_labels = False
        for (recording, side), batch in zip(self.tracks, self.prepared):
            strata = occlusion_groups(recording, side)
            if not strata:
                raise ValueError(
                    "balanced training requires per-source occlusion annotations; run annotate first"
                )
            positive = strata["object_occluded"] | strata["other_hand_occluded"]
            has_known_labels |= bool(positive.any() or strata["externally_clear"].any())
            clear = strata["externally_clear"][:, 1:].all(-1)
            occluded = positive[:, 1:].any(-1)
            frames = np.where(occluded, 1, np.where(clear, 0, -1))
            if batch["time_reversed"]:
                frames = frames[::-1]
            annotations.append(frames)
        if not has_known_labels:
            raise ValueError(
                "balanced training requires known external occlusion labels; run annotate first"
            )
        for track, start in self.windows:
            frames = annotations[track][start : start + self.config.supervised_length]
            batch = self.prepared[track]
            eligible = (batch["gt_valid"] & batch["native"])[start : start + len(frames), 1:].all(
                -1
            )
            frames = frames[eligible & (frames >= 0)]
            # Clear / mixed / predominantly occluded / unknown or unsupported.
            ratio = frames.mean() if len(frames) else -1
            groups.append(3 if ratio < 0 else 0 if ratio == 0 else 1 if ratio < 0.5 else 2)
        groups = np.asarray(groups)
        _, counts = np.unique(groups, return_counts=True)
        count_map = {g: int((groups == g).sum()) for g in np.unique(groups)}
        weights = np.minimum(
            3.0, 0.5 + 0.5 * len(groups) / (len(counts) * np.array([count_map[g] for g in groups]))
        )
        self.sampling_counts = {
            ("clear", "mixed", "occluded", "unknown")[g]: count_map[g] for g in count_map
        }
        return torch.as_tensor(weights, dtype=torch.double)

    def __getitem__(self, index):
        track, start = self.windows[index]
        recording, _side = self.tracks[track]
        batch = self.prepared[track]
        radius = self.config.radius
        input_indices = np.arange(start - radius, start + self.config.supervised_length + radius)
        pad = (input_indices < 0) | (input_indices >= len(recording.raw))
        clipped = input_indices.clip(0, len(recording.raw) - 1)
        features = batch["features"][clipped].copy()
        features[pad, 63:] = 0
        targets = np.arange(start, start + self.config.supervised_length)
        keep = targets < len(recording.raw)
        targets = targets.clip(0, len(recording.raw) - 1)
        valid = batch["gt_valid"][targets] & batch["native"][targets] & keep[:, None]
        return (
            torch.from_numpy(features),
            torch.from_numpy(batch["target"][targets]),
            torch.from_numpy(valid),
        )
