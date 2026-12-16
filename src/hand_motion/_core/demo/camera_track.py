"""Parser and post-processing helpers for camera-tracker exports."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from hand_motion._core.geometry import cam_to_world
from hand_motion._core.utils import atomic_savez


@dataclass(frozen=True)
class CameraTrack:
    device: str
    fps: float
    size: tuple[int, int]
    K: np.ndarray
    times: np.ndarray
    state: np.ndarray
    position: np.ndarray
    quat_xyzw: np.ndarray
    placeholder_dropped: bool
    summary: dict


def _read(data):
    if isinstance(data, bytes):
        if len(data) > 20_000_000:
            raise ValueError("Camera tracker file exceeds 20 MB")
        raw = data.decode("utf-8")
    elif isinstance(data, Path):
        if data.stat().st_size > 20_000_000:
            raise ValueError("Camera tracker file exceeds 20 MB")
        raw = data.read_text(encoding="utf-8")
    elif isinstance(data, str):
        if len(data.encode("utf-8")) > 20_000_000:
            raise ValueError("Camera tracker file exceeds 20 MB")
        candidate = Path(data)
        if "\n" not in data and len(data) < 4096:
            try:
                if candidate.is_file():
                    return _read(candidate)
            except OSError:
                pass
        raw = data
    else:
        raise TypeError("data must be bytes, JSON text, or a Path")
    try:
        return json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid camera tracker JSON") from exc


def load_camera_track(data):
    doc = _read(data)
    if not isinstance(doc, dict):
        raise TypeError("Camera tracker JSON must contain an object")
    for key, expected in (("format", "camera-tracker"), ("version", 1), ("units", "metres"), ("up", "+Y")):
        if doc.get(key) != expected:
            raise ValueError(f"Camera tracker {key} must be {expected!r}")
    width, height = int(doc.get("width", 0)), int(doc.get("height", 0))
    fps = float(doc.get("fps", 0))
    if width <= 0 or height <= 0 or not 5 <= fps <= 120:
        raise ValueError("Camera tracker dimensions must be positive and fps must be in [5, 120]")
    lens = doc.get("lens")
    if not isinstance(lens, list) or len(lens) != 1:
        raise ValueError("Camera tracker must contain exactly one lens entry")
    entry = np.asarray(lens[0], dtype=float)
    if entry.shape != (5,) or not np.isfinite(entry).all() or min(entry[1:3]) <= 0:
        raise ValueError("Lens entry must contain [id, fx, fy, cx, cy] finite values with positive focal lengths")
    _, fx, fy, cx, cy = entry
    rows = np.asarray(doc.get("frames"), dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 9 or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError("Each camera tracker frame must contain 9 finite numbers")
    ms, state = rows[:, 0], rows[:, 1].astype(int)
    pos, quat = rows[:, 2:5], rows[:, 5:9]
    norms = np.linalg.norm(quat, axis=1)
    if np.any((norms < .9) | (norms > 1.1)):
        raise ValueError("Camera tracker quaternion norm must be between 0.9 and 1.1")
    quat = quat / norms[:, None]
    dropped = False
    if len(ms) > 2 and ms[0] == 0 and ms[1] - ms[0] > 5 * np.median(np.diff(ms[1:])):
        ms, state, pos, quat = ms[1:], state[1:], pos[1:], quat[1:]
        dropped = True
    if np.any(np.diff(ms) <= 0):
        raise ValueError("Camera tracker times must be strictly increasing")
    times = ms / 1000.
    rotations = Rotation.from_quat(quat)
    translation_range = np.ptp(pos, axis=0)
    summary = {"device": str(doc.get("device", "unknown")), "duration_s": float(times[-1] - times[0]),
               "samples": len(times), "tracking_fraction": float(np.mean(state == 1)),
               "translation_range_m": translation_range.tolist(),
               "rotation_range_deg": float(np.degrees(np.max(np.linalg.norm((rotations * rotations[0].inv()).as_rotvec(), axis=1)))),
               "placeholder_dropped": dropped}
    return CameraTrack(summary["device"], fps, (width, height),
                       np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]], float),
                       times, state, pos, quat, dropped, summary)


def to_camera_profile(track):
    return {"schema_version": 1, "name": f"{track.device} (tracker)", "model": "opencv_pinhole",
            "image_size": list(track.size), "K": track.K.tolist(), "distortion": [0, 0, 0, 0, 0],
            "calibration": {"status": "tracker_reported", "note": "Intrinsics reported by the phone tracker; no distortion model"}}


def pose_at(track, frame_times_s, sync_offset_s=0., max_gap_s=.1):
    requested = np.asarray(frame_times_s, dtype=float) + sync_offset_s
    usable = np.flatnonzero(track.state == 1)
    times = track.times[usable]
    R = np.full((len(requested), 3, 3), np.nan)
    t = np.full((len(requested), 3), np.nan)
    valid = np.zeros(len(requested), dtype=bool)
    if len(usable) < 2:
        return R, t, valid
    samples = Rotation.from_quat(track.quat_xyzw[usable])
    right = np.searchsorted(times, requested, side="right")
    ok = (right > 0) & (right < len(times))
    indices = np.flatnonzero(ok)
    left, r = right[indices] - 1, right[indices]
    ok[indices] = times[r] - times[left] <= max_gap_s
    indices = np.flatnonzero(ok)
    left, r = right[indices] - 1, right[indices]
    # Exact sample times are valid when bracketed by a usable adjacent sample.
    interp = Slerp(times, samples)(requested[indices])
    R[indices] = interp.as_matrix() @ np.diag([1., -1., -1.])
    alpha = (requested[indices] - times[left]) / (times[r] - times[left])
    t[indices] = track.position[usable[left]] * (1 - alpha[:, None]) + track.position[usable[r]] * alpha[:, None]
    valid[indices] = True
    return R, t, valid


def convention_check(raw_json):
    doc = _read(raw_json)
    points = doc.get("points")
    if not points:
        return {"available": False, "warning": None, "scores": {}}
    try:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        rows = np.asarray(doc["frames"], dtype=float)
        lens = np.asarray(doc["lens"][0], dtype=float)
        width, height = int(doc["width"]), int(doc["height"])
        fx, fy, cx, cy = lens[1:]
        counts = {}
        for pose_name in ("camera_to_world", "world_to_camera"):
            for axes in ("OpenGL", "OpenCV"):
                per_frame = []
                for row in rows[::10]:
                    rot = Rotation.from_quat(row[5:9] / np.linalg.norm(row[5:9])).as_matrix()
                    if pose_name == "camera_to_world":
                        camera = (pts - row[2:5]) @ rot
                    else:
                        camera = pts @ rot.T + row[2:5]
                    z = camera[:, 2]
                    if axes == "OpenGL":
                        z = -z
                        u = fx * camera[:, 0] / np.maximum(z, 1e-12) + cx
                        v = cy - fy * camera[:, 1] / np.maximum(z, 1e-12)
                    else:
                        u = fx * camera[:, 0] / np.maximum(z, 1e-12) + cx
                        v = fy * camera[:, 1] / np.maximum(z, 1e-12) + cy
                    inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
                    per_frame.append(int(inside.sum()))
                counts[f"{pose_name}/{axes}"] = np.asarray(per_frame)
        scores = {name: int(values.max()) for name, values in counts.items()}
        moved = bool(np.ptp(rows[:, 2:5], axis=0).max() > 0.10)

        def varies(values):
            return values.std() >= 0.1 * max(values.mean(), 1.0)

        assumed = scores["camera_to_world/OpenGL"]
        rivals = [
            scores[name]
            for name, per_frame in counts.items()
            if name != "camera_to_world/OpenGL" and (varies(per_frame) or not moved)
        ]
        warning = None if assumed >= 10 and assumed >= 2 * max(rivals, default=0) else (
            "Tracker pose convention is uncertain; verify alignment with a scene overlay."
        )
        return {"available": True, "scores": scores, "warning": warning}
    except (KeyError, TypeError, ValueError, IndexError):
        return {"available": True, "scores": {},
                "warning": "Could not score map points; verify tracker pose convention with a scene overlay."}


def attach_world_frame(paths, track, n_frames, sync_offset_s=0.):
    R, t, camera_valid = pose_at(track, np.arange(n_frames) / 30., sync_offset_s)
    coverage = float(camera_valid.mean()) if n_frames else 0.
    for path in paths.values():
        path = Path(path)
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        camera = arrays["joints_camera"]
        world = np.full_like(camera, np.nan, dtype=float)
        raw_cam = arrays.get("joints_raw_camera", np.full_like(camera, np.nan))
        raw_world = np.full_like(raw_cam, np.nan, dtype=float)
        relative = np.full_like(camera, np.nan, dtype=float)
        valid_world = arrays.get("valid", np.isfinite(camera[:, :, 0]).all(-1)) & camera_valid[:, None]
        for side in range(2):
            mask = camera_valid
            world[mask, side] = cam_to_world(camera[mask, side], R[mask], t[mask], "c2w")
            raw_world[mask, side] = cam_to_world(raw_cam[mask, side], R[mask], t[mask], "c2w")
            relative[mask, side] = np.einsum("nij,nkj->nki", R[mask], camera[mask, side] - camera[mask, side, :1])
        arrays.update(joints_world=world, joints_raw_world=raw_world, wrist_world=world[:, :, 0],
                      joints_relative_world=relative, camera_valid=camera_valid, valid_world=valid_world)
        if "wrist_rotation_camera" in arrays:
            wr = np.full_like(arrays["wrist_rotation_camera"], np.nan, dtype=float)
            wr[camera_valid] = np.einsum("nij,nskl->nsil", R[camera_valid], arrays["wrist_rotation_camera"][camera_valid])
            arrays["wrist_rotation_world"] = wr
        matrix = np.full((n_frames, 4, 4), np.nan)
        matrix[camera_valid, :3, :3] = R[camera_valid]
        matrix[camera_valid, :3, 3] = t[camera_valid]
        matrix[camera_valid, 3, 3] = 1
        arrays["camera_to_world"] = matrix
        meta = json.loads(arrays["meta"].item())
        meta["world_schema_version"] = 1
        meta["world_frame"] = {"source": "phone camera tracker", "device": track.device,
                               "frame": "tracker world, metres, +Y up", "camera_axes_for_pose": "OpenCV after conversion from OpenGL",
                               "convention": "camera_to_world", "sync_offset_s": sync_offset_s,
                               "placeholder_sample_dropped": track.placeholder_dropped,
                               "coverage": coverage, "accuracy": "not verified; tracker estimate"}
        arrays["meta"] = json.dumps(meta)
        atomic_savez(path, **arrays)
    ids = np.flatnonzero(camera_valid)
    return {"coverage": coverage, "first_valid_frame": int(ids[0]) if len(ids) else None,
            "last_valid_frame": int(ids[-1]) if len(ids) else None}
