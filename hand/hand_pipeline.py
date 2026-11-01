"""Video -> hand keypoints -> kp_local (interface frame).

Layers (each depends only on the one above it):

    Video                   frames in
    HandBackend (ABC)       one frame -> list[HandDetection]       WiLoRBackend, MediaPipeBackend
    HandSequence            per-frame results + NaN-aligned arrays + save()/load()
    load_interface()        numpy-only reader for Student B (no models needed)
    HandNormalizer (ABC)    HandDetection -> kp_local              WiLoRNormalizer, PalmFrameNormalizer
    HandEstimator           ties a backend to a video
    HandAnimator            plotly viewer for kp_local

Interface frame (kp_local): origin = wrist, +y = wrist -> middle MCP,
+x = pinky MCP -> index MCP (made perpendicular to y), +z = x cross y. Units: metres.
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Iterator

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from tqdm.auto import tqdm

# --------------------------------------------------------------------------- constants
WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 0, 5, 9, 13, 17
HANDS = ("left", "right")
BONES = [(0, 1), (1, 2), (2, 3), (3, 4),
         (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16),
         (0, 17), (17, 18), (18, 19), (19, 20)]


def palm_axes(P: np.ndarray) -> np.ndarray:
    """Palm frame of a wrist-centred hand P (21,3).
    Columns are the interface x, y, z axes, written in the axes P is expressed in."""
    y = P[MIDDLE_MCP] / np.linalg.norm(P[MIDDLE_MCP])
    x = P[INDEX_MCP] - P[PINKY_MCP]
    x = x - y * (x @ y)
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


def bone_lengths(J: np.ndarray) -> np.ndarray:
    a, b = np.array(BONES).T
    return np.linalg.norm(J[..., b, :] - J[..., a, :], axis=-1)


# --------------------------------------------------------------------------- video
class Video:
    """Frame source. Yields RGB frames by default. Use as a context manager."""

    def __init__(self, path: str, rgb: bool = True):
        self.path, self.rgb = path, rgb
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise ValueError(f"Failed to open video file: {path}")
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self.frame_count <= 0 or self.fps <= 0 or self.width <= 0 or self.height <= 0:
            self.close()
            raise ValueError(f"Invalid video metadata: frames={self.frame_count}, fps={self.fps}, "
                             f"size=({self.width}, {self.height}): {path}")

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            ok, frame = self.cap.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if self.rgb else frame

    def close(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------- detections
@dataclass
class HandDetection:
    """One hand in one frame. Model-agnostic part: this is all the interface needs."""
    side: str             # "left" | "right"
    kp: np.ndarray        # (21,3) raw keypoints in the model's own frame, OpenPose joint order
    det_conf: float       # detector confidence (a weak proxy for pose accuracy)
    bbox: np.ndarray      # (4,) x1,y1,x2,y2 in pixels


@dataclass
class WiLoRDetection(HandDetection):
    """WiLoR-only extras (MediaPipe has no equivalent)."""
    betas: np.ndarray         # (10,)
    global_orient: np.ndarray  # (3,) axis-angle. Never filter this raw; convert to quaternions first.
    hand_pose: np.ndarray     # (15,3) axis-angle, MANO joint order
    cam_t: np.ndarray         # (3,) pred_cam_t_full (virtual-camera, not metric)
    focal: float              # scaled_focal_length


# --------------------------------------------------------------------------- backends
class HandBackend(ABC):
    """Anything that turns one RGB frame into hand detections."""
    name = "base"

    @abstractmethod
    def detect(self, frame_rgb: np.ndarray) -> list[HandDetection]:
        """All hands found in the frame, no filtering by side."""

    @abstractmethod
    def default_normalizer(self) -> "HandNormalizer":
        """The natural way to put this backend's keypoints into the interface frame."""

    def reset(self):
        """Clear any temporal state (call between videos). Stateless backends do nothing."""

    def params(self) -> dict:
        """Settings worth recording next to the results (thresholds etc.)."""
        return {}

    def predict(self, frame_rgb: np.ndarray) -> dict[str, HandDetection]:
        """Best detection per side, so a second same-side hit can't overwrite the first."""
        best: dict[str, HandDetection] = {}
        for d in self.detect(frame_rgb):
            if d.side not in best or d.det_conf > best[d.side].det_conf:
                best[d.side] = d
        return best


class WiLoRBackend(HandBackend):
    name = "wilor"

    def __init__(self, pipe=None, hand_conf: float = 0.1, device=None, dtype=None):
        """hand_conf is deliberately low: the pipeline's default (0.3) silently drops weak
        detections that you want to study. Filter on det_conf later in your own code."""
        if pipe is None:
            import torch
            from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
                WiLorHandPose3dEstimationPipeline)
            device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
            pipe = WiLorHandPose3dEstimationPipeline(device=device, dtype=dtype or torch.float32,
                                                     verbose=False)
        self.pipe = pipe
        self.hand_conf = hand_conf

    def detect(self, frame_rgb):
        det = self.pipe.hand_detector(frame_rgb, conf=self.hand_conf, verbose=False)[0]
        if len(det.boxes) == 0:
            return []
        data = det.boxes.data.cpu().numpy()                    # (N,6): x1,y1,x2,y2,conf,cls
        outs = self.pipe.predict_with_bboxes(frame_rgb, data[:, :4], data[:, 5])
        dets = []
        for out, row in zip(outs, data):
            p = out["wilor_preds"]
            dets.append(WiLoRDetection(
                side="right" if float(row[5]) == 1.0 else "left",
                kp=np.asarray(p["pred_keypoints_3d"][0], dtype=np.float32),
                det_conf=float(row[4]),
                bbox=np.asarray(row[:4], dtype=np.float32),
                betas=np.asarray(p["betas"][0], dtype=np.float32),
                global_orient=np.asarray(p["global_orient"][0], dtype=np.float32).reshape(3),
                hand_pose=np.asarray(p["hand_pose"][0], dtype=np.float32),
                cam_t=np.asarray(p["pred_cam_t_full"][0], dtype=np.float32),
                focal=float(p["scaled_focal_length"]),
            ))
        return dets

    def default_normalizer(self):
        return WiLoRNormalizer()

    def params(self):
        return {"hand_conf": self.hand_conf}


class MediaPipeBackend(HandBackend):
    """Stub. To implement:
      * run mediapipe Hands / HandLandmarker on the RGB frame
      * kp = world landmarks (metres), re-rooted on the wrist: kp - kp[0]
        (use the same 21-joint order, which already matches OpenPose order)
      * side: MediaPipe handedness assumes a mirrored (selfie) image; flip it if your
        video is not mirrored, and document the choice
      * det_conf = presence/handedness score; bbox from the 2D landmarks' min/max
      * in video mode keep the tracker; implement reset() to clear it between videos
      * also run once with static_image_mode=True to separate tracking effects
    """
    name = "mediapipe"

    def detect(self, frame_rgb):
        raise NotImplementedError

    def default_normalizer(self):
        return PalmFrameNormalizer()


# --------------------------------------------------------------------------- sequence
FORMAT_VERSION = 1
NPZ_NAME, META_NAME = "sequence.npz", "meta.json"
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

    # ---- persistence -------------------------------------------------------
    def save(self, path: str, normalizer: "HandNormalizer | None" = None):
        """Write <path>/sequence.npz and <path>/meta.json.

        Always stores the raw keypoints (so you can re-normalise without re-running the model),
        plus WiLoR extras when present. If a fitted `normalizer` is given, also stores kp_local,
        which is what Student B reads (see load_interface). Arrays are float32; frames where a
        hand was not detected are NaN and flagged False in `<side>_valid`.
        """
        os.makedirs(path, exist_ok=True)
        sides = self.sides_present()
        arrays = {"t": np.arange(len(self)) / self.fps}
        wilor_sides = []
        for s in sides:
            arrays[f"{s}_valid"] = self.valid(s)
            arrays[f"{s}_kp_raw"] = self.kp_raw(s).astype(np.float32)
            arrays[f"{s}_det_conf"] = self.det_conf(s).astype(np.float32)
            arrays[f"{s}_bbox"] = self.bbox(s).astype(np.float32)
            if all(isinstance(f[s], WiLoRDetection) for f in self.frames if s in f):
                wilor_sides.append(s)
                for name, shape in WILOR_EXTRAS.items():
                    arrays[f"{s}_{name}"] = self.stack(
                        s, lambda d, n=name: getattr(d, n), shape).astype(np.float32)

        meta = {"format_version": FORMAT_VERSION, "backend": self.backend, "fps": self.fps,
                "size": list(self.size), "n_frames": len(self), "sides": sides,
                "wilor_extras_sides": wilor_sides, "frame_definition": FRAME_DEFINITION,
                "params": self.meta, "normalizer": None}
        if normalizer is not None:
            kp_local = normalizer.transform_sequence(self)
            for s in sides:
                arrays[f"{s}_kp_local"] = kp_local[s].astype(np.float32)
            meta["normalizer"] = {"name": type(normalizer).__name__, "state": normalizer.state()}

        np.savez_compressed(os.path.join(path, NPZ_NAME), **arrays)
        with open(os.path.join(path, META_NAME), "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "HandSequence":
        """Rebuild the full sequence (detections included) from a save() directory."""
        meta = _read_meta(path)
        with np.load(os.path.join(path, NPZ_NAME)) as z:
            a = {k: z[k] for k in z.files}                 # read each array once
        frames = [{} for _ in range(meta["n_frames"])]
        for s in meta["sides"]:
            wilor = s in meta["wilor_extras_sides"]
            for i in np.flatnonzero(a[f"{s}_valid"]):
                base = dict(side=s, kp=a[f"{s}_kp_raw"][i], det_conf=float(a[f"{s}_det_conf"][i]),
                            bbox=a[f"{s}_bbox"][i])
                if wilor:
                    frames[i][s] = WiLoRDetection(
                        **base, betas=a[f"{s}_betas"][i], global_orient=a[f"{s}_global_orient"][i],
                        hand_pose=a[f"{s}_hand_pose"][i], cam_t=a[f"{s}_cam_t"][i],
                        focal=float(a[f"{s}_focal"][i]))
                else:
                    frames[i][s] = HandDetection(**base)
        return cls(meta["backend"], meta["fps"], tuple(meta["size"]), frames, meta["params"])


def _read_meta(path: str) -> dict:
    with open(os.path.join(path, META_NAME)) as f:
        meta = json.load(f)
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"unsupported format_version {meta.get('format_version')} (expected {FORMAT_VERSION})")
    return meta


@dataclass
class HandTrack:
    """One hand over the whole video, as Student B receives it."""
    kp_local: np.ndarray      # (T,21,3) metres, interface frame, NaN where not detected
    valid: np.ndarray         # (T,) bool
    det_conf: np.ndarray      # (T,) NaN where not detected
    bbox: np.ndarray          # (T,4) pixels, NaN where not detected


@dataclass
class InterfaceData:
    meta: dict                # includes frame_definition, backend, fps, normalizer, params
    t: np.ndarray             # (T,) seconds
    tracks: dict[str, HandTrack]


def load_interface(path: str) -> InterfaceData:
    """Read the interface only (numpy + json, no torch / wilor_mini / mediapipe needed)."""
    meta = _read_meta(path)
    if meta["normalizer"] is None:
        raise ValueError("saved without a normalizer, so there is no kp_local. "
                         "Load with HandSequence.load() and normalise, or re-save with a normalizer.")
    with np.load(os.path.join(path, NPZ_NAME)) as z:
        a = {k: z[k] for k in z.files}
    tracks = {s: HandTrack(a[f"{s}_kp_local"], a[f"{s}_valid"], a[f"{s}_det_conf"], a[f"{s}_bbox"])
              for s in meta["sides"]}
    return InterfaceData(meta, a["t"], tracks)


# --------------------------------------------------------------------------- normalizers
class HandNormalizer(ABC):
    """HandDetection -> kp_local (21,3) in the interface frame. Subclasses choose the route."""

    def fit(self, seq: HandSequence) -> "HandNormalizer":
        return self

    @abstractmethod
    def transform(self, det: HandDetection) -> np.ndarray: ...

    def state(self) -> dict:
        """JSON-serialisable fitted state, recorded in meta.json for auditing."""
        return {}

    def transform_sequence(self, seq: HandSequence) -> dict[str, np.ndarray]:
        """{side: (T,21,3)}, NaN where the hand was not detected."""
        return {side: seq.stack(side, self.transform, (21, 3)) for side in seq.sides_present()}


class PalmFrameNormalizer(HandNormalizer):
    """Needs only keypoints (works for any backend): build the palm frame every frame.
    kp_local = (J - J[0]) @ palm_axes(J - J[0])"""

    def transform(self, det):
        P = det.kp.astype(np.float64) - det.kp[WRIST]
        return P @ palm_axes(P)


class WiLoRNormalizer(HandNormalizer):
    """Uses WiLoR's own wrist rotation: kp_local = R_go^-1 (J - J[0]) @ R0[side].
    R0 is a constant per hand estimated once in fit(). Needs WiLoRDetection."""

    def __init__(self):
        self.R0: dict[str, np.ndarray] = {}

    @staticmethod
    def to_canonical(det: WiLoRDetection) -> np.ndarray:
        """Wrist-centre, then undo global_orient. Result is in MANO's own axes."""
        rel = det.kp.astype(np.float64) - det.kp[WRIST]
        return Rot.from_rotvec(np.asarray(det.global_orient).reshape(3)).inv().apply(rel)

    def fit(self, seq):
        for side in seq.sides_present():
            Rs = [palm_axes(self.to_canonical(f[side])) for f in seq.frames if side in f]
            self.R0[side] = Rot.from_matrix(np.array(Rs)).mean().as_matrix()   # always det +1
        return self

    def state(self):
        return {"R0": {side: R.tolist() for side, R in self.R0.items()}}

    def transform(self, det):
        if det.side not in self.R0:
            raise RuntimeError(f"call fit() first (no R0 for {det.side})")
        return self.to_canonical(det) @ self.R0[det.side]


# --------------------------------------------------------------------------- estimator
class HandEstimator:
    """Runs a backend over a video and returns a HandSequence."""

    def __init__(self, backend: HandBackend):
        self.backend = backend

    def run(self, video_path: str) -> HandSequence:
        self.backend.reset()
        frames = []
        with Video(video_path) as video:
            print(f"{self.backend.name}: {video_path}, {video.frame_count} frames, "
                  f"{video.fps:.1f} fps, {video.width}x{video.height}")
            for frame in tqdm(video, total=video.frame_count, desc="Processing frames"):
                frames.append(self.backend.predict(frame))
            fps, size = video.fps, (video.width, video.height)
        if len(frames) != video.frame_count:
            print(f"warning: container reported {video.frame_count} frames, decoded {len(frames)}")
        return HandSequence(self.backend.name, fps, size, frames,
                            meta={"video": video_path, **self.backend.params()})


# --------------------------------------------------------------------------- viewer
class HandAnimator:
    """Interactive plotly animation of {side: (T,21,3)} kp_local arrays."""
    COLORS = {"left": "royalblue", "right": "crimson"}

    def __init__(self, kp_local: dict[str, np.ndarray], frame_ms=33, stride=1, separation=0.25):
        self.kp = kp_local
        self.frame_ms, self.stride, self.sep = frame_ms, stride, separation
        self.sides = [s for s in HANDS if s in kp_local]
        self.offset = {s: (-separation / 2 if s == "left" else separation / 2) for s in self.sides}

    def _hand_data(self, kp, offset):
        if kp is None or not np.all(np.isfinite(kp)):
            return [None] * 3, [None] * 3                 # empty hand = detection failure
        P = kp.copy()
        P[:, 0] += offset
        bx, by, bz = [], [], []
        for a, b in BONES:
            bx += [P[a, 0], P[b, 0], None]
            by += [P[a, 1], P[b, 1], None]
            bz += [P[a, 2], P[b, 2], None]
        return (bx, by, bz), (P[:, 0], P[:, 1], P[:, 2])

    def _frame_traces(self, i):
        import plotly.graph_objects as go
        traces = []
        for s in self.sides:
            (bx, by, bz), (jx, jy, jz) = self._hand_data(self.kp[s][i], self.offset[s])
            c = self.COLORS[s]
            traces.append(go.Scatter3d(x=bx, y=by, z=bz, mode="lines", line=dict(color=c, width=6),
                                       name=f"{s}", legendgroup=s, showlegend=True))
            traces.append(go.Scatter3d(x=jx, y=jy, z=jz, mode="markers", marker=dict(size=4, color=c),
                                       legendgroup=s, showlegend=False))
        return traces

    def build(self):
        import plotly.graph_objects as go
        T = len(next(iter(self.kp.values())))
        idx = list(range(0, T, self.stride))
        r = max(np.nanmax(np.abs(a)) for a in self.kp.values()) * 1.1
        span = r + (self.sep if len(self.sides) > 1 else 0)
        rx, ry, rz = [-span, span], [-r, r], [-r, r]

        fig = go.Figure(data=self._frame_traces(idx[0]),
                        frames=[go.Frame(data=self._frame_traces(i), name=str(i)) for i in idx])
        play = dict(frame=dict(duration=self.frame_ms, redraw=True), transition=dict(duration=0),
                    fromcurrent=True, mode="immediate")
        pause = dict(frame=dict(duration=0, redraw=False), transition=dict(duration=0), mode="immediate")
        step = lambda i: dict(label=str(i), method="animate",
                              args=[[str(i)], dict(frame=dict(duration=0, redraw=True),
                                                   transition=dict(duration=0), mode="immediate")])
        fig.update_layout(
            title="Normalised hand keypoints (kp_local)", height=700, uirevision="keep",
            scene=dict(xaxis=dict(title="X (palm)", range=rx), yaxis=dict(title="Y (fingers)", range=ry),
                       zaxis=dict(title="Z (palm normal)", range=rz), aspectmode="manual",
                       aspectratio=dict(x=(rx[1] - rx[0]) / (2 * r), y=1, z=1),
                       camera=dict(eye=dict(x=1.6, y=-1.6, z=1.0))),
            updatemenus=[dict(type="buttons", direction="left", x=0.05, y=0, xanchor="left", yanchor="top",
                              buttons=[dict(label="Play", method="animate", args=[None, play]),
                                       dict(label="Pause", method="animate", args=[[None], pause])])],
            sliders=[dict(active=0, x=0.2, len=0.75, currentvalue=dict(prefix="Frame: "),
                          steps=[step(i) for i in idx])])
        return fig

    def show(self):
        self.build().show()