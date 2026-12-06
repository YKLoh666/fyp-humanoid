"""Shared demo inference, reference metrics and projected-video playback.

Research sources and frozen results remain read-only. All generated data is under work/demo.
"""

import json
import subprocess
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from hand_motion._core.config import MotionConfig
from hand_motion._core.constants import MANO_EDGES, SIDES
from hand_motion._core.data import load_recording
from hand_motion._core.demo.state import projection_key
from hand_motion._core.refinement.export import export
from hand_motion._core.evaluation.metrics import motion_metrics
from hand_motion._core.refinement.pipeline import verify_policy
from hand_motion._core.utils import atomic_savez

LABELS = {
    "raw": "Original WiLoR", "linear": "Gap filling", "savgol": "Savitzky–Golay smoothing",
    "one_euro": "One Euro smoothing", "shape": "Fixed hand shape",
    "articulation": "Shape + rotation smoothing", "stabilized": "Structured stabilizer",
    "calibrated": "Fixed rotation correction", "orientation_refined": "Learned hand orientation",
    "wrist_refined": "Learned wrist movement", "refined": "Combined refinement",
    "gt": "Ground truth",
}
METHODS = tuple(m for m in LABELS if m != "gt")
COLORS = dict(zip(LABELS, ("#d97706", "#a3a3a3", "#9268bb", "#ca5694", "#8e7948",
                          "#769522", "#386cb0", "#9b6670", "#19a7b3", "#477b66",
                          "#00876c", "#f04f9a")))
METRICS = {
    "mpjpe20": "Pose position · wrist-relative (mm)",
    "aperture_mm": "Finger aperture error (mm)",
    "palm_fingertips_mm": "Palm-relative fingertip error (mm)",
    "wrist_mm": "Wrist position · camera (mm)",
    "wrist_velocity": "Wrist velocity error (mm/s)",
    "wrist_acceleration": "Wrist acceleration error (mm/s²)",
}
def export_methods(
    recording,
    destination,
    policy,
    parameters,
    metadata,
    progress=None,
    methods=None,
    motion_override=None,
):
    methods = tuple(METHODS if methods is None else methods)
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown refinement methods: {sorted(unknown)}")
    policy = Path(policy) if policy is not None else None
    parameters = Path(parameters) if parameters is not None else None
    learned = {"orientation_refined", "wrist_refined", "refined"}
    if learned.intersection(methods):
        if policy is None or parameters is None:
            raise ValueError("Learned refinement requires a model policy and tuning parameters")
        frozen = verify_policy(policy)
        if str(parameters.resolve()) not in frozen["sha256"]:
            raise ValueError("Selected parameters do not belong to the frozen model")
    selected = json.loads(parameters.read_text()) if parameters and parameters.is_file() else {}
    if "calibrated" in methods and parameters is None:
        raise ValueError("Calibrated refinement requires the parameter bundle containing calibration.json")
    paths = {}
    for i, method in enumerate(methods):
        if progress:
            progress(i / len(methods), f"Preparing {LABELS[method]}")
        defaults = selected.get(method, selected.get("stabilized", {}))
        motion = motion_override or MotionConfig(**defaults)
        checkpoint = (
            parameters.parent / "calibration.json"
            if method == "calibrated"
            else policy if method in learned else None
        )
        path = export(recording, motion, Path(destination) / method, method, checkpoint)
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        meta = json.loads(arrays["meta"].item())
        meta["demo_input"] = metadata
        arrays["meta"] = json.dumps(meta)
        atomic_savez(path, **arrays)
        paths[method] = str(path)
    return paths


def load_run(run):
    run = Path(run)
    metadata = json.loads((run / "run.json").read_text())
    tracks = {}
    for method, path in metadata["exports"].items():
        with np.load(path, allow_pickle=False) as archive:
            tracks[method] = {key: archive[key] for key in archive.files}
    prediction_inputs = run / "prediction_inputs.npz"
    if prediction_inputs.is_file():
        with np.load(prediction_inputs, allow_pickle=False) as archive:
            if "detection_boxes" in archive.files:
                boxes = archive["detection_boxes"]
                for track in tracks.values():
                    track["detection_boxes"] = boxes
    reference = None
    if (run / "reference.npz").is_file():
        with np.load(run / "reference.npz", allow_pickle=False) as archive:
            reference = {key: archive[key] for key in archive.files}
    return metadata, tracks, reference


def dataset_model(recording_key, root="work/cross_subject"):
    candidates = []
    for folder in sorted(Path(root).glob("fold_*")):
        splits = folder / "splits.json"
        if splits.is_file() and json.loads(splits.read_text()).get(recording_key) == "test":
            candidates.append(folder)
    if len(candidates) != 1:
        raise ValueError("A unique held-out fold model was not found for this recording")
    return candidates[0]


def prepare_dataset(path, output_root="work/demo/dataset", progress=None):
    recording = load_recording(path)
    model = dataset_model(recording.key)
    # Verify the frozen source/data manifest as well as this fold's weights.
    verify_policy(model.parent / "protocol.json")
    destination = Path(output_root) / uuid.uuid4().hex
    destination.mkdir(parents=True)
    metadata = {
        "mode": "dataset", "source_name": recording.key, "frames": len(recording.raw),
        "fps": 30, "K": recording.intrinsics.tolist(), "camera_calibrated": True,
        "model_label": f"{model.name} · selected subject held out",
        "policy": str(model / "models/policy.json"), "ground_truth_available": True,
        "image_paths": recording.image_paths.tolist(),
    }
    reference = {
        "joints_camera": recording.gt, "timestamps": recording.timestamps,
        "frame_indices": recording.frame_indices, "meta": json.dumps({
            "unit": "metre", "coordinates": "camera", "joint_order": "openpose21"}),
    }
    if recording.rotations is not None:
        reference["rotations"] = recording.rotations
    atomic_savez(destination / "reference.npz", **reference)
    paths = export_methods(recording, destination, model / "models/policy.json",
                           model / "tuning/parameters.json", metadata, progress)
    metadata["exports"] = paths
    (destination / "run.json").write_text(json.dumps(metadata, indent=2))
    if progress:
        progress(1., "Ready")
    return destination


def attach_reference(run, source):
    """Require explicit camera-space metres and the normalized clip's exact time base."""
    metadata, tracks, _ = load_run(run)
    with np.load(source, allow_pickle=False) as archive:
        joints = np.asarray(archive["joints_camera"], float)
        timestamps = np.asarray(archive["timestamps"], float)
        meta = json.loads(archive["meta"].item())
    raw = tracks["raw"]
    if joints.shape != raw["joints_camera"].shape:
        raise ValueError("Ground truth must have shape (frames, 2, 21, 3) matching this clip")
    if timestamps.shape != raw["timestamps"].shape or not np.allclose(
            timestamps, raw["timestamps"], atol=1e-6, rtol=0):
        raise ValueError("Ground-truth timestamps must match the normalized 30 Hz clip exactly")
    if (meta.get("unit") != "metre" or meta.get("coordinates") != "camera"
            or meta.get("joint_order") != "openpose21"):
        raise ValueError("Ground truth must declare metre, camera coordinates and openpose21 in meta")
    if not np.isfinite(joints).all(-1).all(-1).any():
        raise ValueError("Ground truth contains no complete finite hand frames")
    atomic_savez(Path(run) / "reference.npz", joints_camera=joints, timestamps=timestamps,
                 frame_indices=raw["frame_indices"], meta=json.dumps(meta))
    metadata["ground_truth_available"] = True
    (Path(run) / "run.json").write_text(json.dumps(metadata, indent=2))


def compare_metrics(tracks, reference, subset="detected", sides=(0, 1), min_detections=50):
    """Equal-hand means on fixed common support across all computed methods, not UI selection."""
    rows, coverage = [], []
    raw = tracks["raw"]
    for side in sides:
        available = raw["available"][:, side]
        common = np.logical_and.reduce([
            t["valid"][:, side] for m, t in tracks.items() if m != "raw"
        ]) if len(tracks) > 1 else available
        frames = {"detected": common & available, "gaps": common & ~available,
                  "common": common}[subset]
        for method, track in tracks.items():
            valid = track["valid"][:, side]
            coverage.append({"method": method, "hand": SIDES[side],
                             "Detected (%)": available.mean() * 100,
                             "Supported (%)": valid.mean() * 100,
                             "Filled frames": int((valid & ~available).sum())})
            if (reference is None or available.sum() < min_detections
                    or (method == "raw" and subset != "detected")):
                continue
            mask = frames & valid & np.isfinite(reference["joints_camera"][:, side]).all((1, 2))
            if not mask.any():
                continue
            values = motion_metrics(track["joints_camera"][:, side],
                                    reference["joints_camera"][:, side], mask,
                                    reference.get("rotations"))
            rows.append({"method": method, "hand": SIDES[side], "Matched frames": int(mask.sum()),
                         **values})
    detail = pd.DataFrame(rows)
    summary = (detail.drop(columns="hand").groupby("method", sort=False).mean().reset_index()
               if rows else pd.DataFrame())
    if rows:
        summary["Matched frames"] = summary.method.map(detail.groupby("method")["Matched frames"].sum())
    return summary, detail, pd.DataFrame(coverage)


def _anchor_pixels_to_box(pixels, box):
    """Keep projected hand shape, but fit its centre and scale to the image detection."""
    x1, y1, x2, y2 = box
    extent = np.ptp(pixels, axis=0).max()
    box_extent = max(x2 - x1, y2 - y1)
    if not np.isfinite(box).all() or min(extent, box_extent) <= 0:
        return pixels
    centre = (pixels.min(0) + pixels.max(0)) / 2
    box_centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    return (pixels - centre) * (.85 * box_extent / extent) + box_centre


def draw_projection(image, joints, k, color, boxes=None, anchor_to_boxes=False):
    """RGB canvas, full hand validity and positive depth required."""
    image = image.copy()
    for index, hand in enumerate(joints):
        if not np.isfinite(hand).all() or np.any(hand[:, 2] <= 0):
            continue
        projected = hand @ k.T
        pixels = projected[:, :2] / projected[:, 2:]
        if anchor_to_boxes and boxes is not None:
            pixels = _anchor_pixels_to_box(pixels, boxes[index])
        pixels = np.clip(pixels, -100000, 100000).astype(int)
        for a, b in MANO_EDGES:
            cv2.line(image, tuple(pixels[a]), tuple(pixels[b]), (20, 20, 20), 5, cv2.LINE_AA)
            cv2.line(image, tuple(pixels[a]), tuple(pixels[b]), color, 2, cv2.LINE_AA)
        for point in pixels:
            cv2.circle(image, tuple(point), 3, color, -1, cv2.LINE_AA)
    return image


def rgb_color(method):
    return tuple(int(COLORS[method][i:i + 2], 16) for i in (1, 3, 5))


def read_frame(run, metadata, frame):
    if metadata.get("mode") == "dataset":
        image = cv2.imread(metadata["image_paths"][frame])
    else:
        cap = cv2.VideoCapture(str(Path(run) / "clip.mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        cap.release()
        if not ok:
            image = None
    if image is None:
        raise ValueError("Source RGB frame is missing or could not be decoded")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def iter_rgb(run, metadata, start, stop):
    if metadata.get("mode") == "dataset":
        for frame in range(start, stop):
            yield frame, read_frame(run, metadata, frame)
        return
    cap = cv2.VideoCapture(str(Path(run) / "clip.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    try:
        for frame in range(start, stop):
            ok, image = cap.read()
            if not ok:
                raise ValueError("Source video ended before the trajectory timestamps")
            yield frame, cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def render_video(run, tracks, methods, show_gt=False, start=0, stop=None, progress=None, sides=(0, 1)):
    """Synchronized H.264 comparison panels with each method's projected skeleton."""
    metadata, _, reference = load_run(run)
    stop = metadata["frames"] if stop is None else stop
    if not 0 <= start < stop <= metadata["frames"] or not 1 <= len(methods) <= 2:
        raise ValueError("Select one or two methods and a nonempty frame interval")
    token = projection_key(run, methods, show_gt, start, stop, sides)
    output = Path(run) / f"projection_{token}.mp4"
    if output.is_file():
        return output
    temporary = output.with_suffix(".tmp.mp4")
    k = np.asarray(metadata["K"])
    first = read_frame(run, metadata, start)
    panel_width = 640
    panel_height = round(first.shape[0] * panel_width / first.shape[1] / 2) * 2
    with tempfile.TemporaryFile() as errors:
        encoder = subprocess.Popen([
            "ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{panel_width * len(methods)}x{panel_height}", "-r", "30", "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-y", str(temporary),
        ], stdin=subprocess.PIPE, stderr=errors)
        try:
            for frame, image in iter_rgb(run, metadata, start, stop):
                panels = []
                anchor_to_boxes = not metadata.get("camera_calibrated", False)
                for method in methods:
                    panel = image
                    boxes = (tracks[method]["detection_boxes"][frame, list(sides)]
                             if "detection_boxes" in tracks[method] else None)
                    if show_gt and reference is not None:
                        panel = draw_projection(panel, reference["joints_camera"][frame, list(sides)],
                                                k, rgb_color("gt"), boxes, anchor_to_boxes)
                    panel = draw_projection(
                        panel, tracks[method]["joints_camera"][frame, list(sides)], k,
                        rgb_color(method), boxes, anchor_to_boxes,
                    )
                    panel = cv2.resize(panel, (panel_width, panel_height))
                    cv2.rectangle(panel, (0, 0), (panel_width, 56), (20, 28, 34), -1)
                    cv2.putText(panel, LABELS[method].replace("–", "-"), (12, 23),
                                cv2.FONT_HERSHEY_SIMPLEX, .6, rgb_color(method), 1, cv2.LINE_AA)
                    time = tracks[method]["timestamps"][frame]
                    cv2.putText(panel, f"{time:.2f} s | frame {frame}", (12, 46),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (235, 235, 235), 1, cv2.LINE_AA)
                    panels.append(panel)
                encoder.stdin.write(np.concatenate(panels, axis=1).tobytes())
                if progress:
                    progress((frame - start + 1) / (stop - start), "Rendering projected video")
            encoder.stdin.close()
            if encoder.wait():
                errors.seek(0)
                raise RuntimeError(errors.read().decode())
        finally:
            if encoder.poll() is None:
                encoder.kill()
                encoder.wait()
    temporary.replace(output)
    return output
