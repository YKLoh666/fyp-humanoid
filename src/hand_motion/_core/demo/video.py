"""GT-free recorded-video adapter. Kept separate from the frozen research pipeline."""

import argparse
import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np

from hand_motion._core.config import Config
from hand_motion._core.constants import SIDES
from hand_motion._core.data import Recording
from hand_motion._core.data.extract import extract_arrays, select_hands
from hand_motion._core.data.wilor import LazyPipe, infer_frame
from hand_motion._core.demo.calibration import profile_for_video
from hand_motion._core.demo.camera_track import CameraTrack, attach_world_frame, to_camera_profile
from hand_motion._core.demo.demonstration import METHODS, export_methods
from hand_motion._core.geometry import crop_rotation
from hand_motion._core.refinement.pipeline import verify_policy
from hand_motion._core.utils import atomic_savez


def camera_matrix(width, height, horizontal_fov=60.0, original_k=None, original_size=None):
    """K for decoded frames, using either original-image calibration or an assumed FOV."""
    if original_k is None:
        if not 10 <= horizontal_fov <= 150:
            raise ValueError("Horizontal field of view must be between 10 and 150 degrees")
        focal = width / (2 * np.tan(np.radians(horizontal_fov) / 2))
        return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.]])
    k = np.asarray(original_k, dtype=float)
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1]) or not np.isclose(k[0, 1], 0)
            or not np.isclose(k[1, 0], 0)):
        raise ValueError("K must be a finite, positive-focal, zero-skew 3 x 3 intrinsic matrix")
    if original_size is None or min(original_size) <= 0:
        raise ValueError("Original image dimensions are required with calibrated K")
    return np.diag([width / original_size[0], height / original_size[1], 1.]) @ k


def boxes_from_detections(detections):
    """Return one highest-confidence box per hand and frame."""
    boxes = np.full((len(detections), len(SIDES), 4), np.nan, dtype=np.float32)
    for frame, selected in enumerate(select_hands(detections)):
        for side_index, side in enumerate(SIDES):
            if selected[side] is not None:
                boxes[frame, side_index] = selected[side][0]["box"]
    return boxes


def make_recording(detections, k, name="clip", metadata=None, fps=30):
    """Reuse the corpus's WiLoR conversion, including left-hand rotation reflection."""
    cfg = Config()
    arrays = extract_arrays(detections, k, cfg.wilor_rescale, cfg.crop_alpha)
    n = len(detections)
    if not n:
        raise ValueError("The video contains no decoded frames")
    raw = np.stack([arrays[s]["joints_cam"] for s in SIDES], 1).astype(np.float32)
    poses, crops = [], []
    for side in SIDES:
        a = arrays[side]
        pose = np.concatenate([a["global_orient"][:, None], a["hand_pose"]], 1)
        if side == "left":
            pose[..., 1:] *= -1
        poses.append(pose)
        crops.append(np.stack([
            crop_rotation(b, k, cfg.crop_alpha) if np.isfinite(b).all() else np.eye(3)
            for b in a["box"]
        ]))
    return Recording(
        subject="video", name=name, split="inference", raw=raw,
        gt=np.full_like(raw, np.nan),
        confidence=np.stack([arrays[s]["conf"] for s in SIDES], 1).astype(np.float32),
        frame_indices=np.arange(n), timestamps=np.arange(n) / fps, rotations=None,
        intrinsics=k, image_paths=np.full(n, ""), metadata=metadata or {},
        pose=np.stack(poses, 1), betas=np.stack([arrays[s]["betas"] for s in SIDES], 1),
        crop_rotations=np.stack(crops, 1),
    )


def rectify_video(path, k, distortion):
    """Undistort before inference and keep the displayed clip in the same pinhole frame."""
    cap = cv2.VideoCapture(str(path))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    maps = cv2.initUndistortRectifyMap(k, distortion, None, k, (width, height), cv2.CV_32FC1)
    output = path.with_name("rectified.mp4")
    try:
        with tempfile.TemporaryFile() as errors:
            encoder = subprocess.Popen([
                "ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}", "-r", "30", "-i", "pipe:0", "-an",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
            ], stdin=subprocess.PIPE, stderr=errors)
            try:
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    encoder.stdin.write(cv2.remap(frame, *maps, cv2.INTER_LINEAR).tobytes())
                encoder.stdin.close()
                code = encoder.wait()
                if code:
                    errors.seek(0)
                    raise RuntimeError(f"Camera rectification failed: {errors.read().decode()}")
            finally:
                if encoder.poll() is None:
                    encoder.kill()
                    encoder.wait()
    finally:
        cap.release()
    output.replace(path)


def process_video(source, output_root="work/demo", seconds=10., horizontal_fov=60.,
                  original_k=None, policy="work/study/models/policy.json",
                  parameters="work/study/tuning/parameters.json", progress=None,
                  camera_profile=None, hand_confidence=.5, methods=None, motion_override=None,
                  detector=None, detector_dtype="float32", target_fps=30, max_dimension=960,
                  camera_track: CameraTrack | None = None, sync_offset_s=0.):
    """Normalize a clip, infer WiLoR, then export raw, structured and learned tracks.

    FFmpeg's display orientation and presentation timestamps determine the normalized
    image stream. A supplied K must describe that display-oriented source image.
    Each call gets a new directory. No study artifacts or models are changed.
    """
    if not 2 <= seconds <= 60:
        raise ValueError("Choose a clip length between 2 and 60 seconds")
    if not 0 <= hand_confidence <= 1:
        raise ValueError("Hand confidence threshold must be between 0 and 1")
    if target_fps != 30:
        raise ValueError("The current refinement models require 30 Hz input")
    if max_dimension < 64:
        raise ValueError("Maximum image dimension must be at least 64 pixels")
    if camera_profile is not None and original_k is not None:
        raise ValueError("Supply either a camera profile or a K matrix, not both")
    if camera_track is not None and (camera_profile is not None or original_k is not None):
        raise ValueError("Supply either a camera profile or a camera tracker, not both")
    if not -1 <= sync_offset_s <= 1:
        raise ValueError("sync_offset_s must be between -1 and 1")
    if camera_track is not None and camera_profile is None:
        camera_profile = to_camera_profile(camera_track)
    requested = tuple(METHODS if methods is None else methods)
    unknown_methods = set(requested) - set(METHODS)
    if unknown_methods:
        raise ValueError(f"Unknown refinement methods: {sorted(unknown_methods)}")
    if not requested:
        raise ValueError("Choose at least one refinement method")
    learned = {"orientation_refined", "wrist_refined", "refined"}
    if learned.intersection(requested):
        if policy is None or parameters is None or not policy.is_file() or not parameters.is_file():
            raise FileNotFoundError("Learned refinement requires existing policy and parameter files")
        frozen = verify_policy(policy)
        if str(parameters.resolve()) not in frozen["sha256"]:
            raise ValueError("Parameters must be the file bound to this frozen model policy")
    if "calibrated" in requested and (
        parameters is None or not (parameters.parent / "calibration.json").is_file()
    ):
        raise FileNotFoundError("Calibrated refinement requires calibration.json beside its parameters")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("Install FFmpeg (including ffprobe) before processing video")
    policy = Path(policy) if policy is not None else None
    parameters = Path(parameters) if parameters is not None else None
    probe = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
        "-of", "json", str(source),
    ], check=True, capture_output=True, text=True)
    streams = json.loads(probe.stdout)["streams"]
    if not streams:
        raise ValueError("No video stream was found")
    stream = streams[0]
    original_size = (int(stream["width"]), int(stream["height"]))
    rotation = next((d.get("rotation", 0) for d in stream.get("side_data_list", [])
                     if "rotation" in d), stream.get("tags", {}).get("rotate", 0))
    if abs(float(rotation)) % 180 == 90:
        original_size = original_size[::-1]
    distortion = np.zeros(5)
    if camera_profile is not None:
        if original_k is not None:
            raise ValueError("Supply either a camera profile or a K matrix, not both")
        try:
            original_k, distortion = profile_for_video(camera_profile, original_size)
        except ValueError as exc:
            if camera_track is not None and "aspect ratio" in str(exc):
                raise ValueError("Camera tracker image aspect ratio differs from the video. Use a matching tracker.") from exc
            raise
    numerator, denominator = stream.get("avg_frame_rate", "0/1").split("/")
    source_fps = float(numerator) / max(float(denominator), 1)
    destination = Path(output_root) / uuid.uuid4().hex
    destination.mkdir(parents=True)
    video = destination / "clip.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(source), "-t", str(seconds),
        "-map", "0:v:0", "-an", "-vf",
        (f"fps={target_fps},scale=w='min({max_dimension},iw)':h='min({max_dimension},ih)':"
         "force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video),
    ], check=True, capture_output=True, text=True)
    cap = cv2.VideoCapture(str(video))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if min(width, height, total) <= 0:
        cap.release()
        raise ValueError("The normalized clip could not be decoded")
    k = camera_matrix(width, height, horizontal_fov, original_k, original_size)
    if np.any(distortion):
        cap.release()
        if progress:
            progress(0., "Correcting lens distortion")
        rectify_video(video, k, distortion)
        cap = cv2.VideoCapture(str(video))
    metadata = {
        "schema_version": 1, "source_name": Path(source).name,
        "source_fps": source_fps, "fps": target_fps, "processed_size": [width, height],
        "K": k.tolist(), "camera_calibrated": original_k is not None,
        "distortion_corrected": bool(np.any(distortion)),
        "camera_profile": camera_profile,
        "assumed_horizontal_fov_degrees": horizontal_fov if original_k is None else None,
        "camera_pose_available": camera_track is not None, "ground_truth_available": False,
        "camera_source": "tracker" if camera_track is not None else "profile" if camera_profile else "assumed_fov",
        "camera_track": camera_track.summary if camera_track is not None else None,
        "sync_offset_s": float(sync_offset_s), "source_start_time": stream.get("start_time"),
        "policy": str(policy.resolve()) if policy else None,
        "parameters": str(parameters.resolve()) if parameters else None,
        "hand_selection": "highest confidence per handedness; one person only",
        "hand_confidence_threshold": hand_confidence,
        "detector": type(detector).__name__ if detector is not None else "WiLoR-mini",
        "timing": f"FFmpeg presentation-time resampling to {target_fps} Hz, starting at clip time zero",
    }
    detections = []
    try:
        if progress:
            progress(0., "Loading WiLoR" if detector is None else "Loading hand detector")
        pipe = LazyPipe(detector_dtype).get() if detector is None else None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if detector is None:
                result = infer_frame(pipe, rgb, hand_confidence)
            elif hasattr(detector, "infer_frame"):
                result = detector.infer_frame(rgb, hand_confidence)
            elif callable(detector):
                result = detector(rgb, hand_confidence)
            else:
                raise TypeError("detector must be callable or implement infer_frame(rgb, confidence)")
            detections.append(result)
            if progress:
                progress(min(.85, .85 * len(detections) / total),
                         f"Estimating hands · {len(detections)}/{total} frames")
    finally:
        cap.release()
    recording = make_recording(detections, k, metadata=metadata, fps=target_fps)
    detection_boxes = boxes_from_detections(detections)
    atomic_savez(destination / "prediction_inputs.npz", raw=recording.raw,
                 confidence=recording.confidence, pose=recording.pose, betas=recording.betas,
                 crop_rotations=recording.crop_rotations, K=k, timestamps=recording.timestamps,
                 detection_boxes=detection_boxes, frame_indices=recording.frame_indices,
                 meta=json.dumps(metadata))
    paths = export_methods(
        recording,
        destination,
        policy,
        parameters,
        metadata,
        (lambda f, message: progress(.85 + .15 * f, message)) if progress else None,
        methods=requested,
        motion_override=motion_override,
    )
    if camera_track is not None:
        attach_world_frame(paths, camera_track, len(detections), sync_offset_s)
        atomic_savez(destination / "camera_track.npz", times=camera_track.times,
                     state=camera_track.state, position=camera_track.position,
                     quat_xyzw=camera_track.quat_xyzw, K=camera_track.K,
                     size=np.asarray(camera_track.size))
    metadata.update({"mode": "video", "frames": len(detections), "exports": paths,
                     "model_label": "Deployment model", "ground_truth_available": False})
    (destination / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if progress:
        progress(1., "Ready")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--seconds", type=float, default=10.)
    parser.add_argument("--horizontal-fov", type=float, default=60.)
    parser.add_argument("--hand-confidence", type=float, default=.5)
    parser.add_argument("--intrinsics", type=Path, help='JSON with {"K": [[...], ...]}')
    parser.add_argument("--camera-track", type=Path)
    parser.add_argument("--sync-offset", type=float, default=0.)
    parser.add_argument("--output", type=Path, default=Path("work/demo"))
    args = parser.parse_args(argv)
    profile = json.loads(args.intrinsics.read_text()) if args.intrinsics else None
    from hand_motion._core.demo.camera_track import load_camera_track
    track = load_camera_track(args.camera_track) if args.camera_track else None
    path = process_video(args.video, args.output, args.seconds, args.horizontal_fov,
                         camera_profile=profile, camera_track=track, sync_offset_s=args.sync_offset,
                         hand_confidence=args.hand_confidence,
                         progress=lambda fraction, message: print(message, flush=True))
    print(f"Saved demo to {path}")


if __name__ == "__main__":
    main()
