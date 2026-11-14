from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .core import HANDS
from .detection import HandDetection, WiLoRDetection
from .normalization import HandNormalizer

# --------------------------------------------------------------------------- sequence
FORMAT_VERSION = 1
NPZ_NAME, META_NAME = "sequence.npz", "meta.json"
POSE_FORMAT_VERSION = 1
POSE_NPZ_NAME, POSE_META_NAME = "pose.npz", "meta.json"
WILOR_EXTRAS = {"betas": (10,), "global_orient": (3,), "hand_pose": (15, 3), "cam_t": (3,), "focal": ()}
FRAME_DEFINITION = {
    "origin": "wrist (joint 0)",
    "y": "wrist -> middle MCP (joint 9)",
    "x": "pinky MCP (17) -> index MCP (5), made perpendicular to y",
    "z": "x cross y",
    "units": "metres",
    "joint_order": "OpenPose/MediaPipe: wrist, thumb 1-4, index 5-8, middle 9-12, ring 13-16, pinky 17-20",
    "handedness": "left and right hands are stored as they are (not mirrored into one convention)",
}


@dataclass
class HandSequence:
    """Per-frame results from one backend on one video, plus NaN-aligned array views."""
    backend: str
    fps: float
    size: tuple[int, int]                        # (width, height)
    frames: list[dict[str, HandDetection]]       # one dict per frame, keyed by side
    meta: dict = field(default_factory=dict)     # video path, thresholds, ...
    timing: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    dropped_frames: int = 0

    def __len__(self):
        return len(self.frames)

    def sides_present(self) -> list[str]:
        return [s for s in HANDS if any(s in f for f in self.frames)]

    def valid(self, side: str) -> np.ndarray:
        return np.array([side in f for f in self.frames])

    def stack(self, side: str, getter: Callable[[HandDetection], np.ndarray], shape=()) -> np.ndarray:
        """(T, *shape) array, NaN in frames where `side` was not detected."""
        out = np.full((len(self), *shape), np.nan)
        for i, f in enumerate(self.frames):
            if side in f:
                out[i] = getter(f[side])
        return out

    def kp_raw(self, side):
        return self.stack(side, lambda d: d.kp, (21, 3))

    def det_conf(self, side):
        return self.stack(side, lambda d: d.det_conf)

    def bbox(self, side):
        return self.stack(side, lambda d: d.bbox, (4,))

    def kp2d(self, side):
        """(T,21,2) pixel positions; NaN where not detected or not recorded."""
        return self.stack(side, lambda d: d.kp2d if d.kp2d is not None else np.full((21, 2), np.nan), (21, 2))

    def timing_summary(self) -> dict:
        """Return JSON-friendly inference timing and frame-accounting statistics."""
        values = np.asarray(self.timing.get("inference_ms", []), dtype=np.float64)
        values = values[np.isfinite(values)]
        summary = {
            "decoded_frames": len(self),
            "dropped_frames": int(self.dropped_frames),
        }
        if len(values):
            summary.update({
                "inference_ms_mean": float(values.mean()),
                "inference_ms_p50": float(np.percentile(values, 50)),
                "inference_ms_p95": float(np.percentile(values, 95)),
                "inference_ms_max": float(values.max()),
            })
        else:
            summary.update({
                "inference_ms_mean": None,
                "inference_ms_p50": None,
                "inference_ms_p95": None,
                "inference_ms_max": None,
            })
        return summary

    # ---- persistence -------------------------------------------------------
    def save(self, path: str, normalizer: HandNormalizer | None = None):
        """Write <path>/sequence.npz and <path>/meta.json.

        Always stores the raw keypoints (so you can re-normalise without re-running the model),
        plus WiLoR extras when present. If a fitted `normalizer` is given, also stores kp_local,
        which is the stable hand-keypoint interface consumed by evaluation. Arrays are float32; frames where a
        hand was not detected are NaN and flagged False in `<side>_valid`.
        """
        os.makedirs(path, exist_ok=True)
        sides = self.sides_present()
        frame_ids = np.asarray(self.meta.get("frames", np.arange(len(self))), dtype=np.int64)
        if frame_ids.shape != (len(self),):
            raise ValueError(f"frames metadata has shape {frame_ids.shape}; expected {(len(self),)}")
        arrays = {
            "t": np.arange(len(self)) / self.fps,
            "frame_id": frame_ids,
            "timestamp_s": np.asarray(self.timing.get("timestamp_s", frame_ids / self.fps), dtype=np.float64),
            "inference_ms": np.asarray(self.timing.get("inference_ms", np.full(len(self), np.nan)), dtype=np.float32),
        }
        for name, values in arrays.items():
            if values.shape != (len(self),):
                raise ValueError(f"timing array {name!r} has shape {values.shape}; expected {(len(self),)}")
        wilor_sides = []
        for s in sides:
            arrays[f"{s}_valid"] = self.valid(s)
            arrays[f"{s}_kp_raw"] = self.kp_raw(s).astype(np.float32)
            arrays[f"{s}_det_conf"] = self.det_conf(s).astype(np.float32)
            arrays[f"{s}_bbox"] = self.bbox(s).astype(np.float32)
            if all(f[s].kp2d is not None for f in self.frames if s in f):
                arrays[f"{s}_kp2d"] = self.kp2d(s).astype(np.float32)
            if all(isinstance(f[s], WiLoRDetection) for f in self.frames if s in f):
                wilor_sides.append(s)
                for name, shape in WILOR_EXTRAS.items():
                    arrays[f"{s}_{name}"] = self.stack(
                        s, lambda d, n=name: getattr(d, n), shape).astype(np.float32)

        meta = {"format_version": FORMAT_VERSION, "backend": self.backend, "fps": self.fps,
                "size": list(self.size), "n_frames": len(self), "sides": sides,
                "wilor_extras_sides": wilor_sides, "frame_definition": FRAME_DEFINITION,
                "params": self.meta, "normalizer": None,
                "timing": self.timing_summary()}
        meta["dropped_frames"] = int(self.dropped_frames)
        if "frames" in self.meta:
            meta["frames"] = self.meta["frames"]
        if normalizer is not None:
            kp_local = normalizer.transform_sequence(self)
            for s in sides:
                arrays[f"{s}_kp_local"] = kp_local[s].astype(np.float32)
            meta["normalizer"] = {"name": type(normalizer).__name__, "state": normalizer.state()}

        np.savez_compressed(os.path.join(path, NPZ_NAME), **arrays)
        with open(os.path.join(path, META_NAME), "w") as f:
            json.dump(meta, f, indent=2)

    def save_pose(self, path: str, normalizer: HandNormalizer, sides=None):
        """Write a model-independent, local 3D pose demonstration artifact."""
        os.makedirs(path, exist_ok=True)
        sides = list(self.sides_present() if sides is None else sides)
        unknown = set(sides) - set(HANDS)
        if unknown:
            raise ValueError(f"unknown hand sides: {sorted(unknown)}")
        poses = normalizer.transform_sequence(self)
        frame_ids = np.asarray(self.meta.get("frames", np.arange(len(self))), dtype=np.int64)
        timestamps = np.asarray(self.timing.get("timestamp_s", frame_ids / self.fps), dtype=np.float64)
        if frame_ids.shape != (len(self),) or timestamps.shape != (len(self),):
            raise ValueError("frame IDs and timestamps must contain one value per frame")

        arrays = {
            "frame_id": frame_ids,
            "timestamp_s": timestamps,
            "t": np.arange(len(self), dtype=np.float64) / self.fps,
        }
        for side in sides:
            arrays[f"{side}_pose_local"] = np.asarray(poses[side], dtype=np.float32)
            arrays[f"{side}_valid"] = self.valid(side)
            arrays[f"{side}_confidence"] = self.det_conf(side).astype(np.float32)
        meta = {
            "schema": "fyp_humanoid.hand_pose_sequence",
            "schema_version": POSE_FORMAT_VERSION,
            "n_frames": len(self),
            "fps": float(self.fps),
            "size": list(self.size),
            "hands": sides,
            "representation": "pose_local",
            "units": "metres",
            "coordinate_frame": FRAME_DEFINITION,
            "joint_order": FRAME_DEFINITION["joint_order"],
            "missing_data": "valid=false; pose and confidence values are NaN",
            "source_backend": self.backend,
            "source_video": self.meta.get("video"),
            "normalizer": {"name": type(normalizer).__name__, "state": normalizer.state()},
            "dropped_frames": int(self.dropped_frames),
        }
        np.savez_compressed(os.path.join(path, POSE_NPZ_NAME), **arrays)
        with open(os.path.join(path, POSE_META_NAME), "w") as handle:
            json.dump(meta, handle, indent=2)

    @classmethod
    def load(cls, path: str) -> HandSequence:
        """Rebuild the full sequence (detections included) from a save() directory."""
        meta = _read_meta(path)
        with np.load(os.path.join(path, NPZ_NAME)) as z:
            a = {k: z[k] for k in z.files}                 # read each array once
        frames = [{} for _ in range(meta["n_frames"])]
        for s in meta["sides"]:
            wilor = s in meta["wilor_extras_sides"]
            for i in np.flatnonzero(a[f"{s}_valid"]):
                base = {
                    "side": s,
                    "kp": a[f"{s}_kp_raw"][i],
                    "det_conf": float(a[f"{s}_det_conf"][i]),
                    "bbox": a[f"{s}_bbox"][i],
                    "kp2d": a[f"{s}_kp2d"][i] if f"{s}_kp2d" in a else None,
                }
                if wilor:
                    frames[i][s] = WiLoRDetection(
                        **base, betas=a[f"{s}_betas"][i], global_orient=a[f"{s}_global_orient"][i],
                        hand_pose=a[f"{s}_hand_pose"][i], cam_t=a[f"{s}_cam_t"][i],
                        focal=float(a[f"{s}_focal"][i]))
                else:
                    frames[i][s] = HandDetection(**base)
        timing = {name: a[name] for name in ("frame_id", "timestamp_s", "inference_ms") if name in a}
        params = dict(meta["params"])
        if "frames" in meta:
            params["frames"] = meta["frames"]
        return cls(meta["backend"], meta["fps"], tuple(meta["size"]), frames, params,
                   timing=timing, dropped_frames=int(meta.get("dropped_frames", 0)))


def _read_meta(path: str) -> dict:
    with open(os.path.join(path, META_NAME)) as f:
        meta = json.load(f)
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported format_version {meta.get('format_version')} (expected {FORMAT_VERSION})")
    return meta
