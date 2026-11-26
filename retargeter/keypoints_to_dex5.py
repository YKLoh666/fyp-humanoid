"""Retarget a 21-keypoint hand pose sequence (pose.npz) to Dex5 q_ref sequences.

Input: a ``pose.npz`` written with the ``fyp_humanoid.hand_pose_sequence``
schema. For each hand it holds ``<side>_pose_local`` with shape (T, 21, 3) in
metres and ``<side>_valid`` with shape (T,). Joint order is OpenPose/MediaPipe:
wrist, thumb 1-4, index 5-8, middle 9-12, ring 13-16, little 17-20.

Run from the repository root:

    python -m retargeter.keypoints_to_dex5 --pose D:/download/clip/pose.npz --output-dir output/keypoints/clip

Output, one folder per hand:

    <output-dir>/<side>/q_ref_sequence.npy     (T, 16) radians, Dex5 command order
    <output-dir>/<side>/retarget_losses.npy    (T,) mean squared fingertip error, m^2
    <output-dir>/<side>/valid.npy              (T,) False where the hand was not detected
    <output-dir>/retarget_summary.json

``q_ref_sequence.npy`` can be passed to ``rl.evaluate_residual --q-ref-path``.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from retargeter.dex5_retargeting import FINGER_NAMES, Dex5Retargeter, HumanHandState
except ModuleNotFoundError:
    # Also support running this file from inside the retargeter directory.
    from dex5_retargeting import FINGER_NAMES, Dex5Retargeter, HumanHandState


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KEYPOINT_COUNT = 21
# OpenPose/MediaPipe indices of the points the retargeter needs.
KEYPOINT_TIP_IDS = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "little": 20}
# Thumb base (CMC) and the four knuckles (MCP): rigid with the palm.
KEYPOINT_PALM_IDS = {"thumb": 1, "index": 5, "middle": 9, "ring": 13, "little": 17}


@dataclass(frozen=True)
class KeypointRetargetingResult:
    side: str
    # (T, 16) commanded joint angles; missing frames are filled in.
    q_ref: np.ndarray
    # (T,) mean squared fingertip error in m^2; 0 for missing frames.
    losses: np.ndarray
    # (T,) True where the hand was detected and retargeted directly.
    valid: np.ndarray
    # (T, 5) per-finger fingertip error in metres; nan for missing frames.
    tip_errors: np.ndarray
    # (T,) palm fit residual in metres; nan for missing frames.
    alignment_rmse: np.ndarray
    # (T,) index of each row in the original sequence.
    source_frames: np.ndarray


def default_urdf(side: str) -> Path:
    letter = "R" if side == "right" else "L"
    return PROJECT_ROOT / "assets" / "robots" / "Dex5-1P" / letter / f"Dex5-URDF-{letter}.urdf"


def load_hand_pose_sequence(path: str | Path) -> dict[str, np.ndarray]:
    """Load pose.npz and return its arrays after checking shapes."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    sides = [side for side in ("right", "left") if f"{side}_pose_local" in data]
    if not sides:
        raise ValueError(f"{path} has no right_pose_local or left_pose_local array")
    for side in sides:
        pose = data[f"{side}_pose_local"]
        if pose.ndim != 3 or pose.shape[1:] != (KEYPOINT_COUNT, 3):
            raise ValueError(f"{side}_pose_local must have shape (T, 21, 3), got {pose.shape}")
        valid = data.get(f"{side}_valid")
        if valid is not None and valid.shape != (pose.shape[0],):
            raise ValueError(f"{side}_valid must have shape ({pose.shape[0]},), got {valid.shape}")
    return data


def read_sequence_fps(pose_path: str | Path, default: float = 30.0) -> float:
    """Frame rate from the meta.json beside pose.npz, if there is one."""
    meta_path = Path(pose_path).with_name("meta.json")
    if not meta_path.is_file():
        return default
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        joint_order = str(meta.get("joint_order", ""))
        if joint_order and "mediapipe" not in joint_order.lower() and "openpose" not in joint_order.lower():
            warnings.warn(
                f"{meta_path} reports joint order {joint_order!r}; this loader assumes OpenPose/MediaPipe order.",
                stacklevel=2,
            )
        fps = float(meta.get("fps", default))
        return fps if fps > 0 else default
    except (ValueError, OSError):
        return default


def hand_state_from_keypoints(keypoints: np.ndarray, side: str) -> HumanHandState:
    """Build the retargeter input from one frame of 21 keypoints (metres)."""
    keypoints = np.asarray(keypoints, dtype=np.float32)
    if keypoints.shape != (KEYPOINT_COUNT, 3):
        raise ValueError(f"Expected keypoints with shape (21, 3), got {keypoints.shape}")
    if not np.all(np.isfinite(keypoints)):
        raise ValueError("Keypoints must be finite; skip frames where the hand is not detected")
    if side not in ("right", "left"):
        raise ValueError("side must be 'right' or 'left'")
    palm_landmarks = {name: keypoints[index].copy() for name, index in KEYPOINT_PALM_IDS.items()}
    palm_pose = np.eye(4, dtype=np.float32)
    palm_pose[:3, 3] = np.stack(list(palm_landmarks.values())).mean(axis=0)
    return HumanHandState(
        palm_pose=palm_pose,
        fingertips={name: keypoints[index].copy() for name, index in KEYPOINT_TIP_IDS.items()},
        palm_landmarks=palm_landmarks,
        side=side,
    )


def smooth_keypoints(poses: np.ndarray, detected: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average over detected frames only (window in frames).

    Per-frame hand estimators jitter by a few millimetres; averaging a short
    window removes that without smearing across frames where the hand is lost.
    """
    if window <= 1:
        return poses
    half = window // 2
    smoothed = poses.copy()
    for frame_index in np.flatnonzero(detected):
        start = max(0, frame_index - half)
        stop = min(len(poses), frame_index + half + 1)
        neighbours = detected[start:stop]
        smoothed[frame_index] = poses[start:stop][neighbours].mean(axis=0)
    return smoothed


def _fill_missing(q_ref: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Linear interpolation over missing frames; ends hold the nearest valid frame."""
    filled = q_ref.copy()
    valid_indices = np.flatnonzero(valid)
    all_indices = np.arange(len(q_ref))
    for joint in range(q_ref.shape[1]):
        filled[:, joint] = np.interp(all_indices, valid_indices, q_ref[valid_indices, joint])
    return filled


def retarget_keypoint_sequence(
    poses: np.ndarray,
    valid: np.ndarray | None,
    retargeter: Dex5Retargeter,
    *,
    steps: int = 250,
    warm_steps: int = 60,
    lr: float = 0.04,
    smooth_weight: float = 30.0,
    filter_window: int = 5,
    missing: str = "interpolate",
    progress_every: int = 0,
) -> KeypointRetargetingResult:
    """Retarget every detected frame, warm-starting each frame from the last.

    The first detected frame uses ``steps`` optimiser steps from the default
    start; later frames start from the previous result and use ``warm_steps``.
    ``missing`` is ``"interpolate"`` (keep all frames, fill gaps) or ``"drop"``
    (return detected frames only).

    ``smooth_weight`` pulls every frame towards the previous one. It is much
    larger than the single-frame default on purpose: joints that barely move a
    fingertip (for example the sideways roll of an out-of-reach finger) would
    otherwise jump between their limits from frame to frame. ``filter_window``
    averages the keypoints over that many frames first (1 turns it off).
    """
    if missing not in ("interpolate", "drop"):
        raise ValueError("missing must be 'interpolate' or 'drop'")
    poses = np.asarray(poses, dtype=np.float32)
    if poses.ndim != 3 or poses.shape[1:] != (KEYPOINT_COUNT, 3):
        raise ValueError(f"Expected poses with shape (T, 21, 3), got {poses.shape}")
    frame_count = poses.shape[0]
    finite = np.all(np.isfinite(poses), axis=(1, 2))
    detected = finite if valid is None else (np.asarray(valid, dtype=bool) & finite)
    if not detected.any():
        raise ValueError("No detected frames to retarget")
    if filter_window < 1:
        raise ValueError("filter_window must be at least 1")
    poses = smooth_keypoints(poses, detected, filter_window)

    side = retargeter.kinematics.side
    q_ref = np.zeros((frame_count, 16), dtype=np.float32)
    losses = np.zeros(frame_count, dtype=np.float64)
    tip_errors = np.full((frame_count, len(FINGER_NAMES)), np.nan, dtype=np.float64)
    alignment_rmse = np.full(frame_count, np.nan, dtype=np.float64)
    previous: np.ndarray | None = None
    done = 0
    total = int(detected.sum())
    for frame_index in np.flatnonzero(detected):
        state = hand_state_from_keypoints(poses[frame_index], side)
        result = retargeter.retarget(
            state,
            initial_q_ref=previous,
            steps=steps if previous is None else warm_steps,
            lr=lr,
            smooth_weight=smooth_weight,
        )
        previous = result.q_ref
        q_ref[frame_index] = result.q_ref
        losses[frame_index] = result.loss
        tip_errors[frame_index] = [result.tip_errors[name] for name in FINGER_NAMES]
        alignment_rmse[frame_index] = result.alignment_rmse
        done += 1
        if progress_every and done % progress_every == 0:
            print(f"  {side}: {done}/{total} frames", flush=True)

    source_frames = np.arange(frame_count)
    if missing == "drop":
        keep = detected
        return KeypointRetargetingResult(
            side=side,
            q_ref=q_ref[keep],
            losses=losses[keep],
            valid=np.ones(int(keep.sum()), dtype=bool),
            tip_errors=tip_errors[keep],
            alignment_rmse=alignment_rmse[keep],
            source_frames=source_frames[keep],
        )
    return KeypointRetargetingResult(
        side=side,
        q_ref=_fill_missing(q_ref, detected),
        losses=losses,
        valid=detected,
        tip_errors=tip_errors,
        alignment_rmse=alignment_rmse,
        source_frames=source_frames,
    )


def save_result(result: KeypointRetargetingResult, output_dir: Path) -> Path:
    side_dir = output_dir / result.side
    side_dir.mkdir(parents=True, exist_ok=True)
    np.save(side_dir / "q_ref_sequence.npy", result.q_ref.astype(np.float32))
    np.save(side_dir / "retarget_losses.npy", result.losses)
    np.save(side_dir / "valid.npy", result.valid)
    np.save(side_dir / "source_frames.npy", result.source_frames)
    return side_dir / "q_ref_sequence.npy"


def summarize(result: KeypointRetargetingResult) -> dict[str, object]:
    detected_errors = result.tip_errors[result.valid] * 1000.0
    worst_per_frame = detected_errors.max(axis=1)
    step_change = np.abs(np.diff(result.q_ref, axis=0)).max(axis=1) if len(result.q_ref) > 1 else np.zeros(1)
    return {
        "side": result.side,
        "frames": int(len(result.q_ref)),
        "detected_frames": int(result.valid.sum()),
        "filled_frames": int((~result.valid).sum()),
        "palm_fit_mm_median": float(np.nanmedian(result.alignment_rmse) * 1000.0),
        "palm_fit_mm_max": float(np.nanmax(result.alignment_rmse) * 1000.0),
        "tip_error_mm_median": {
            name: float(np.median(detected_errors[:, index])) for index, name in enumerate(FINGER_NAMES)
        },
        "worst_finger_mm_median": float(np.median(worst_per_frame)),
        "worst_finger_mm_p90": float(np.percentile(worst_per_frame, 90)),
        "worst_finger_mm_max": float(worst_per_frame.max()),
        "joint_change_per_frame_rad_median": float(np.median(step_change)),
        "joint_change_per_frame_rad_max": float(step_change.max()),
    }


# Bones of the 21-keypoint hand skeleton: wrist to each finger base, then along the finger.
KEYPOINT_BONES = tuple(
    (chain[index], chain[index + 1])
    for chain in ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12), (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
    for index in range(4)
)


def keypoints_in_robot_frame(
    poses: np.ndarray,
    valid: np.ndarray | None,
    retargeter: Dex5Retargeter,
    *,
    filter_window: int = 5,
) -> np.ndarray:
    """Map every frame of keypoints into the Dex5 base frame for overlay checks.

    Uses the same smoothing and the same palm alignment as the retargeting, so
    the fingertip keypoints returned here are exactly the optimiser's targets.
    Frames where the hand was not detected are nan.
    """
    poses = np.asarray(poses, dtype=np.float32)
    finite = np.all(np.isfinite(poses), axis=(1, 2))
    detected = finite if valid is None else (np.asarray(valid, dtype=bool) & finite)
    smoothed = smooth_keypoints(poses, detected, filter_window)
    mapped = np.full(poses.shape, np.nan, dtype=np.float64)
    side = retargeter.kinematics.side
    for frame_index in np.flatnonzero(detected):
        matrix, _, _, _ = retargeter.align(hand_state_from_keypoints(smoothed[frame_index], side))
        mapped[frame_index] = smoothed[frame_index].astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    return mapped


def draw_keypoint_overlay(scene, keypoints: np.ndarray, robot_tips: np.ndarray, offset: np.ndarray) -> None:
    """Add the human skeleton (blue, red fingertips) and Dex5 fingertips (green) to a scene."""
    import mujoco

    def add_sphere(position: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0.0, 0.0]),
            np.asarray(position, dtype=np.float64),
            np.eye(3).reshape(9),
            np.asarray(rgba, dtype=np.float32),
        )
        scene.ngeom += 1

    for tip in robot_tips:
        add_sphere(tip, 0.005, (0.1, 0.9, 0.1, 1.0))
    if not np.all(np.isfinite(keypoints)):
        return
    points = keypoints + offset
    tip_ids = set(KEYPOINT_TIP_IDS.values())
    for index, point in enumerate(points):
        if index in tip_ids:
            add_sphere(point, 0.006, (1.0, 0.1, 0.1, 1.0))
        else:
            add_sphere(point, 0.004, (0.2, 0.6, 1.0, 1.0))
    for first, second in KEYPOINT_BONES:
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).reshape(9),
            np.asarray((0.2, 0.6, 1.0, 1.0), dtype=np.float32),
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0015, points[first], points[second])
        scene.ngeom += 1


class _OverlayScene:
    """Robot model plus what is needed to draw the human keypoints on top of it."""

    def __init__(
        self,
        sequences: dict[str, tuple[Path, np.ndarray]],
        keypoints: dict[str, np.ndarray] | None,
        *,
        hide_robot: bool = False,
    ):
        import mujoco

        from simulation.mujoco_dex5_qref_test import load_bimanual_dex5_model, load_dex5_model

        self._mujoco = mujoco
        if len(sequences) == 2:
            (right_kinematics, left_kinematics), self.model, self._loaded = load_bimanual_dex5_model(
                sequences["right"][0], sequences["left"][0]
            )
            self.hands = [
                ("right", right_kinematics, sequences["right"][1]),
                ("left", left_kinematics, sequences["left"][1]),
            ]
        else:
            side, (urdf_path, q_ref) = next(iter(sequences.items()))
            kinematics, self.model, self._loaded = load_dex5_model(urdf_path)
            self.hands = [(side, kinematics, q_ref)]
        self.data = mujoco.MjData(self.model)
        self.keypoints = keypoints or {}
        self.frame_count = max(len(q_ref) for _, _, q_ref in self.hands)
        if hide_robot:
            # Make the robot meshes fully transparent; the overlay spheres stay.
            self.model.geom_matid[:] = -1
            self.model.geom_rgba[:, 3] = 0.0

    def set_frame(self, frame_index: int) -> None:
        from simulation.mujoco_dex5_qref_test import apply_q_ref

        for _, kinematics, q_ref in self.hands:
            row = q_ref[min(frame_index % self.frame_count, len(q_ref) - 1)]
            apply_q_ref(self.model, self.data, kinematics, row, reset_qpos=False)

    def draw(self, scene, frame_index: int) -> None:
        mujoco = self._mujoco
        for side, kinematics, q_ref in self.hands:
            row_index = min(frame_index % self.frame_count, len(q_ref) - 1)
            # Where this hand's base frame sits in the scene: the thumb base joint is
            # fixed in the base frame, so its world position gives the offset.
            thumb_body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"Link_11{kinematics.suffix}")
            offset = self.data.xpos[thumb_body] - kinematics.palm_landmarks["thumb"]
            tips = []
            for finger in FINGER_NAMES:
                body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, kinematics.tip_link_names[finger])
                tips.append(self.data.xpos[body] + self.data.xmat[body].reshape(3, 3) @ kinematics.tip_offsets[finger])
            frames = self.keypoints.get(side)
            points = frames[row_index] if frames is not None else np.full((KEYPOINT_COUNT, 3), np.nan)
            draw_keypoint_overlay(scene, points, np.asarray(tips), offset)

    def close(self) -> None:
        if hasattr(self._loaded, "cleanup"):
            self._loaded.cleanup()
        else:
            self._loaded.unlink(missing_ok=True)


def play_in_viewer(
    sequences: dict[str, tuple[Path, np.ndarray]],
    fps: float,
    keypoints: dict[str, np.ndarray] | None = None,
    *,
    hide_robot: bool = False,
) -> None:
    """Loop the retargeted motion in the MuJoCo viewer.

    ``sequences`` maps "right" and/or "left" to (urdf_path, q_ref). With both
    hands they are shown side by side in one scene. ``keypoints`` maps the same
    sides to (T, 21, 3) human keypoints in the Dex5 base frame; when given, the
    human skeleton is drawn on top of the robot.
    """
    from mujoco import viewer as mujoco_viewer

    overlay = _OverlayScene(sequences, keypoints, hide_robot=hide_robot)
    try:
        frame_delay = 1.0 / max(fps, 1e-6)
        print("viewer: blue = human keypoints, red = human fingertips (targets), green = Dex5 fingertips")
        with mujoco_viewer.launch_passive(overlay.model, overlay.data) as handle:
            frame_index = 0
            while handle.is_running():
                overlay.set_frame(frame_index)
                with handle.lock():
                    handle.user_scn.ngeom = 0
                    overlay.draw(handle.user_scn, frame_index)
                handle.sync()
                frame_index += 1
                time.sleep(frame_delay)
    finally:
        overlay.close()


def save_overlay_snapshot(
    sequences: dict[str, tuple[Path, np.ndarray]],
    keypoints: dict[str, np.ndarray] | None,
    frame_index: int,
    path: Path,
    *,
    hide_robot: bool = False,
) -> None:
    """Write one frame of the overlay to a PNG (palm view and side view)."""
    import struct
    import zlib

    import mujoco

    overlay = _OverlayScene(sequences, keypoints, hide_robot=hide_robot)
    try:
        overlay.set_frame(frame_index)
        model = overlay.model
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, 800)
        model.vis.global_.offheight = max(model.vis.global_.offheight, 600)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = (-0.02, 0.07, 0.0)
        camera.distance = 0.32 if len(overlay.hands) == 1 else 0.5
        palm_sign = -1.0 if overlay.hands[0][0] == "left" and len(overlay.hands) == 1 else 1.0
        images = []
        with mujoco.Renderer(model, height=600, width=800) as renderer:
            for azimuth, elevation in ((90.0, -65.0 * palm_sign), (180.0, -10.0 * palm_sign)):
                camera.azimuth = azimuth
                camera.elevation = elevation
                renderer.update_scene(overlay.data, camera)
                overlay.draw(renderer.scene, frame_index)
                images.append(renderer.render())
        image = np.concatenate(images, axis=1).astype(np.uint8)
    finally:
        overlay.close()

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Retarget a 21-keypoint hand pose sequence to Dex5 q_ref.")
    parser.add_argument("--pose", type=Path, required=True, help="pose.npz with <side>_pose_local arrays.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--side", choices=("right", "left", "both"), default="both")
    parser.add_argument("--right-urdf", type=Path, default=default_urdf("right"))
    parser.add_argument("--left-urdf", type=Path, default=default_urdf("left"))
    parser.add_argument("--steps", type=int, default=250, help="Optimiser steps for the first detected frame.")
    parser.add_argument("--warm-steps", type=int, default=60, help="Optimiser steps for every later frame.")
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument(
        "--smooth-weight",
        type=float,
        default=30.0,
        help="Pull towards the previous frame. Lower follows the fingertips more closely but jumps more.",
    )
    parser.add_argument(
        "--filter-window",
        type=int,
        default=5,
        help="Average the keypoints over this many frames before retargeting (1 = off).",
    )
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--missing",
        choices=("interpolate", "drop"),
        default="interpolate",
        help="Frames where the hand was not detected: fill by interpolation, or leave them out.",
    )
    parser.add_argument("--viewer", action="store_true", help="Play the result in MuJoCo (one or both hands).")
    parser.add_argument(
        "--hide-robot",
        action="store_true",
        help="Show only the spheres and the human skeleton, without the Dex5 meshes.",
    )
    parser.add_argument(
        "--no-keypoints",
        action="store_true",
        help="Do not draw the human keypoints on top of the robot in the viewer or snapshot.",
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="Write one overlay frame (robot plus human keypoints) to this PNG file.",
    )
    parser.add_argument("--snapshot-frame", type=int, default=0, help="Frame index used for --snapshot.")
    parser.add_argument(
        "--play-only",
        action="store_true",
        help="Skip retargeting and play the q_ref sequences already saved in --output-dir.",
    )
    args = parser.parse_args()
    if args.frame_stride <= 0 or args.steps <= 0 or args.warm_steps <= 0 or args.filter_window <= 0:
        parser.error("--frame-stride, --steps, --warm-steps and --filter-window must be positive")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")

    fps = read_sequence_fps(args.pose) / args.frame_stride
    sides = ("right", "left") if args.side == "both" else (args.side,)
    urdf_paths = {"right": args.right_urdf, "left": args.left_urdf}
    show_keypoints = not args.no_keypoints and (args.viewer or args.snapshot is not None)
    data = load_hand_pose_sequence(args.pose)

    def sliced(side: str) -> tuple[np.ndarray, np.ndarray | None]:
        poses = data[f"{side}_pose_local"][:: args.frame_stride]
        valid = data.get(f"{side}_valid")
        valid = None if valid is None else valid[:: args.frame_stride]
        if args.max_frames is not None:
            poses = poses[: args.max_frames]
            valid = None if valid is None else valid[: args.max_frames]
        return poses, valid

    def show(sequences: dict[str, tuple[Path, np.ndarray]], overlay: dict[str, np.ndarray]) -> None:
        if args.snapshot is not None:
            save_overlay_snapshot(
                sequences, overlay or None, args.snapshot_frame, args.snapshot, hide_robot=args.hide_robot
            )
            print(f"snapshot of frame {args.snapshot_frame}: {args.snapshot}")
        if args.viewer:
            play_in_viewer(sequences, fps, overlay or None, hide_robot=args.hide_robot)

    if args.play_only:
        saved: dict[str, tuple[Path, np.ndarray]] = {}
        overlay: dict[str, np.ndarray] = {}
        for side in sides:
            q_ref_path = args.output_dir / side / "q_ref_sequence.npy"
            if not q_ref_path.is_file():
                continue
            saved[side] = (urdf_paths[side], np.load(q_ref_path))
            if show_keypoints and f"{side}_pose_local" in data:
                poses, valid = sliced(side)
                mapped = keypoints_in_robot_frame(
                    poses, valid, Dex5Retargeter(urdf_paths[side]), filter_window=args.filter_window
                )
                frames_path = q_ref_path.with_name("source_frames.npy")
                rows = np.load(frames_path) if frames_path.is_file() else np.arange(len(saved[side][1]))
                if len(rows) == len(saved[side][1]) and rows.max() < len(mapped):
                    overlay[side] = mapped[rows]
                else:
                    print(f"{side}: saved sequence does not match --pose with these options; keypoints not drawn")
        if not saved:
            print(f"No saved q_ref_sequence.npy for {', '.join(sides)} under {args.output_dir}")
            return 1
        print("showing saved sequences:", ", ".join(saved))
        show(saved, overlay)
        return 0

    summaries = []
    retargeted: dict[str, tuple[Path, np.ndarray]] = {}
    retargeted_keypoints: dict[str, np.ndarray] = {}
    for side in sides:
        key = f"{side}_pose_local"
        if key not in data:
            print(f"{side}: not in {args.pose}, skipped")
            continue
        poses, valid = sliced(side)
        urdf_path = urdf_paths[side]
        retargeter = Dex5Retargeter(urdf_path)
        print(f"{side}: retargeting {len(poses)} frames with {urdf_path.name}")
        result = retarget_keypoint_sequence(
            poses,
            valid,
            retargeter,
            steps=args.steps,
            warm_steps=args.warm_steps,
            lr=args.lr,
            smooth_weight=args.smooth_weight,
            filter_window=args.filter_window,
            missing=args.missing,
            progress_every=100,
        )
        q_ref_path = save_result(result, args.output_dir)
        summary = summarize(result)
        summary["q_ref_path"] = str(q_ref_path)
        summary["fps"] = fps
        summaries.append(summary)
        print(
            f"{side}: {summary['detected_frames']} detected, {summary['filled_frames']} filled, "
            f"palm fit {summary['palm_fit_mm_median']:.1f} mm, worst finger median "
            f"{summary['worst_finger_mm_median']:.1f} mm / p90 {summary['worst_finger_mm_p90']:.1f} mm / "
            f"max {summary['worst_finger_mm_max']:.1f} mm, largest joint change per frame "
            f"{summary['joint_change_per_frame_rad_max']:.2f} rad"
        )
        print(f"{side}: saved {q_ref_path}")
        retargeted[side] = (urdf_path, result.q_ref)
        if show_keypoints:
            mapped = keypoints_in_robot_frame(poses, valid, retargeter, filter_window=args.filter_window)
            retargeted_keypoints[side] = mapped[result.source_frames]

    if not summaries:
        print("Nothing was retargeted.")
        return 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "retarget_summary.json"
    summary_path.write_text(
        json.dumps({"source": str(args.pose), "hands": summaries}, indent=2),
        encoding="utf-8",
    )
    print(f"summary: {summary_path}")
    show(retargeted, retargeted_keypoints)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
