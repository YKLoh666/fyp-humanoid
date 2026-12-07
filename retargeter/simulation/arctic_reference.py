"""The person's object motion in an ARCTIC sequence: recorded poses, holds, rests and carry phases.

ARCTIC records every object's pose per frame (``raw_seqs/<subject>/<sequence>.object.npy``,
(T, 7) float32: articulation angle (rad), axis-angle rotation, translation (mm)),
``world_from_object`` in the same world frame as the npz keypoints. It is read
from the object's data folder, e.g. ``data/ketchup/ketchup_grab_01.object.npy``.

For ketchup_grab_01 the file has the npz's 654 frames and lines up at offset 0:
while the person holds the bottle, their three closest fingertip keypoints are
8-9 mm from its surface (a finger pad's radius); shifting by -2..+1 frames
changes that by under 0.4 mm. Its frame-0 pose is 1.9 cm and 2.4 degrees from
the rest pose fitted from the hands (``simulation/arctic_ketchup.py``).

Labels per frame, from the recorded pose and the person's fingertips:

* ``held[side]``: at least ``min_tips`` fingertips within ``hold_distance`` of the surface.
* ``resting``: standing on the block as at frame 0 (lowest point within
  ``rest_height`` of the block top, tilted under ``rest_tilt_deg``, slower than ``rest_speed``).
* ``free``: resting and no fingertip within ``free_distance`` (default: the hold
  distance, i.e. untouched). The person rarely lets go completely: in
  ketchup_grab_01 only frames 93 and 497 precede a carry untouched.
* carry segments: runs of frames not resting (gaps under ``merge_gap`` frames merged).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from simulation.arctic_object import ArcticObjectConfig, object_module, object_vertices


SIDES = ("right", "left")
FINGERTIP_KEYPOINTS = (4, 8, 12, 16, 20)


@dataclass(frozen=True)
class ObjectReference:
    object_name: str
    poses: np.ndarray  # (T, 4, 4) world_from_object, metres
    articulation: np.ndarray  # (T,) radians
    object_config: ArcticObjectConfig  # with initial_angle = the recorded articulation
    support_top: float  # world z of the block top (the object's lowest point at frame 0)
    tip_distance: dict[str, np.ndarray]  # side -> (T, 5) fingertip distance to the surface, metres
    held: dict[str, np.ndarray]  # side -> (T,) bool
    resting: np.ndarray  # (T,) bool
    free: np.ndarray  # (T,) bool
    tilt_deg: np.ndarray  # (T,) angle of the object's frame-0 "up" direction from vertical
    lowest: np.ndarray  # (T,) world z of the object's lowest point
    carry_segments: tuple[tuple[int, int], ...]  # inclusive frame ranges

    @property
    def frame_count(self) -> int:
        return len(self.poses)

    @property
    def first_contact(self) -> int:
        held = self.held["right"] | self.held["left"]
        return int(np.argmax(held))

    @property
    def final_release(self) -> int:
        held = self.held["right"] | self.held["left"]
        return int(len(held) - 1 - np.argmax(held[::-1]))

    def carrying(self) -> np.ndarray:
        mask = np.zeros(self.frame_count, dtype=bool)
        for first, last in self.carry_segments:
            mask[first : last + 1] = True
        return mask

    def stage_ends(self) -> list[int]:
        """Curriculum horizons: the middle of each rest between carry segments, then the last frame."""
        ends = []
        segments = self.carry_segments
        for (_, last), (following, _) in zip(segments[:-1], segments[1:]):
            ends.append((last + following) // 2)
        ends.append(self.frame_count - 1)
        return ends

    def start_candidates(self, window_start: int) -> list[int]:
        """Frames an episode can start from with the object standing alone on the block:
        the episode start and, before each later carry segment, the last free frame."""
        starts = [window_start]
        previous_end = -1
        for first, last in self.carry_segments:
            free = np.flatnonzero(self.free[previous_end + 1 : first]) + previous_end + 1
            if len(free) and int(free[-1]) > window_start + 10:
                starts.append(int(free[-1]))
            previous_end = last
        return sorted(set(starts))

    def centre_of_mass(self, local_com: np.ndarray) -> np.ndarray:
        """(T, 3) world positions of a point given in the object frame (e.g. its centre of mass)."""
        return np.einsum("tij,j->ti", self.poses[:, :3, :3], np.asarray(local_com)) + self.poses[:, :3, 3]

    def for_object(self, config: ArcticObjectConfig, rest_pose: np.ndarray) -> "ObjectReference":
        """The person's motion carried over to another object (``simulation/bottles.py``) that stands at
        ``rest_pose`` at frame 0: it moves rigidly as the recorded object did,
        ``poses_new(t) = poses(t) @ inv(poses(0)) @ rest_pose``. The labels (holds, rests, carries,
        the person's lift) describe what the person did and are kept."""
        transform = np.linalg.inv(self.poses[0]) @ np.asarray(rest_pose, dtype=np.float64)
        return replace(self, poses=self.poses @ transform, object_config=config)


def _export_subject(sequence_path: Path) -> str | None:
    """The subject an ARCTIC export (hand_motion's builder) records in its meta, if any."""
    import json

    try:
        with np.load(sequence_path, allow_pickle=False) as archive:
            return json.loads(str(archive["meta"])).get("subject") if "meta" in archive.files else None
    except (OSError, ValueError):
        return None


def object_pose_path(object_name: str) -> Path:
    """``<object data folder>/<sequence>.object.npy`` (ARCTIC raw_seqs layout), or the same in the
    recording's subject folder (``data/ketchup/s01/ketchup_grab_01.object.npy``, the layout of the
    per-subject recordings in ``simulation/demos.py``)."""
    module = object_module(object_name)
    folder = Path(module.config().mesh_dir)
    name = f"{Path(module.SEQUENCE_PATH).stem}.object.npy"
    candidates = [folder / name]
    subject = _export_subject(Path(module.SEQUENCE_PATH))
    if subject:
        candidates.append(folder / subject / name)
    return next((path for path in candidates if path.is_file()), candidates[0])


def load_object_poses(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(T, 4, 4) world_from_object poses (metres) and (T,) articulation from an ARCTIC object.npy."""
    from scipy.spatial.transform import Rotation

    values = np.asarray(np.load(path), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 7:
        raise ValueError(f"{path}: expected (T, 7) ARCTIC object parameters, got {values.shape}")
    poses = np.tile(np.eye(4), (len(values), 1, 1))
    poses[:, :3, :3] = Rotation.from_rotvec(values[:, 1:4]).as_matrix()
    poses[:, :3, 3] = values[:, 4:7] / 1000.0
    return poses, values[:, 0].copy()


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        if not value and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def build_reference(
    object_name: str = "ketchup",
    *,
    path: Path | None = None,
    sequence_path: Path | None = None,
    keypoint_array: str = "gt_world",
    object_config: ArcticObjectConfig | None = None,
    hold_distance: float = 0.025,
    min_tips: int = 2,
    free_distance: float = 0.025,
    rest_height: float = 0.01,
    rest_tilt_deg: float = 10.0,
    rest_speed: float = 0.02,
    merge_gap: int = 5,
    min_segment: int = 3,
    fps: float = 30.0,
) -> ObjectReference:
    """The recorded object motion of ``object_name``'s sequence, with hold, rest and carry labels.

    By default the object's own sequence (``object_module(object_name).SEQUENCE_PATH`` and its
    object.npy); another recording of the same object (``simulation/demos.py``) gives its object
    poses (``path``), its export (``sequence_path``) and which keypoints label the holds
    (``keypoint_array``, the motion-capture ``gt_world`` by default). ``object_config`` replaces
    the object's own (its ``initial_angle`` is still set to the recording's median articulation)."""
    from scipy.spatial import cKDTree

    module = object_module(object_name)
    poses, articulation = load_object_poses(path or object_pose_path(object_name))
    with np.load(sequence_path or module.SEQUENCE_PATH, allow_pickle=False) as archive:
        hands = {side: archive[f"{side}_{keypoint_array}"].astype(np.float64) for side in SIDES}
    if any(len(keypoints) != len(poses) for keypoints in hands.values()):
        raise ValueError(
            f"{object_name}: {len(poses)} object poses but {len(hands['right'])} keypoint frames; "
            "the recording and the npz are not aligned"
        )
    config = replace(object_config or module.config(texture=False), initial_angle=float(np.median(articulation)))
    vertices = object_vertices(config)
    surface = cKDTree(vertices[:: max(1, len(vertices) // 8000)])
    hull = vertices[:: max(1, len(vertices) // 2000)]

    tip_distance, held = {}, {}
    for side, keypoints in hands.items():
        tips = keypoints[:, FINGERTIP_KEYPOINTS]
        local = np.einsum("tki,tij->tkj", tips - poses[:, None, :3, 3], poses[:, :3, :3])
        distances, _ = surface.query(local.reshape(-1, 3))
        tip_distance[side] = distances.reshape(len(poses), len(FINGERTIP_KEYPOINTS))
        held[side] = (tip_distance[side] < hold_distance).sum(axis=1) >= min_tips

    lowest = np.einsum("vi,tji->tvj", hull, poses[:, :3, :3])[:, :, 2].min(axis=1) + poses[:, 2, 3]
    support_top = float(lowest[0])
    up = poses[0, :3, :3].T @ np.array([0.0, 0.0, 1.0])  # the object's vertical at frame 0
    tilt = np.degrees(np.arccos(np.clip((poses[:, :3, :3] @ up)[:, 2], -1.0, 1.0)))
    centre = poses[:, :3, :3] @ hull.mean(axis=0) + poses[:, :3, 3]
    speed = np.zeros(len(poses))
    speed[1:-1] = np.linalg.norm(centre[2:] - centre[:-2], axis=1) * fps / 2.0
    resting = (np.abs(lowest - support_top) < rest_height) & (tilt < rest_tilt_deg) & (speed < rest_speed)
    nearest = np.minimum(tip_distance["right"].min(axis=1), tip_distance["left"].min(axis=1))
    free = resting & (nearest > free_distance)

    segments: list[list[int]] = []
    for first, last in _runs(~resting):
        if segments and first - segments[-1][1] - 1 < merge_gap:
            segments[-1][1] = last
        else:
            segments.append([first, last])
    carry = tuple((first, last) for first, last in segments if last - first + 1 >= min_segment)
    return ObjectReference(
        object_name=object_name,
        poses=poses,
        articulation=articulation,
        object_config=config,
        support_top=support_top,
        tip_distance=tip_distance,
        held=held,
        resting=resting,
        free=free,
        tilt_deg=tilt,
        lowest=lowest,
        carry_segments=carry,
    )


def contact_distance(reference: ObjectReference, offset: int = 0) -> float:
    """Mean distance (m) of the three closest fingertips to the surface over the frames the
    person holds the object, with the poses shifted by ``offset`` frames (alignment check)."""
    from scipy.spatial import cKDTree

    vertices = object_vertices(reference.object_config)
    surface = cKDTree(vertices[:: max(1, len(vertices) // 8000)])
    module = object_module(reference.object_name)
    values = []
    with np.load(module.SEQUENCE_PATH) as archive:
        for side in SIDES:
            tips = archive[f"{side}_gt_world"][:, FINGERTIP_KEYPOINTS].astype(np.float64)
            for frame in np.flatnonzero(reference.held[side]):
                shifted = frame + offset
                if not 0 <= shifted < reference.frame_count:
                    continue
                pose = reference.poses[shifted]
                distances, _ = surface.query((tips[frame] - pose[:3, 3]) @ pose[:3, :3])
                values.append(np.sort(distances)[:3].mean())
    return float(np.mean(values))


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Summarise the recorded object motion of an ARCTIC sequence.")
    parser.add_argument("--object", default="ketchup")
    args = parser.parse_args()
    reference = build_reference(args.object)
    print(f"{args.object}: {reference.frame_count} frames, block top z = {reference.support_top:.4f} m")
    print(f"first contact {reference.first_contact}, final release {reference.final_release}")
    for side in SIDES:
        runs = [run for run in _runs(reference.held[side]) if run[1] - run[0] >= 3]
        print(f"held by {side}: {runs}")
    rise = reference.poses[:, 2, 3] - reference.poses[0, 2, 3]
    for first, last in reference.carry_segments:
        tilt = reference.tilt_deg[first : last + 1]
        print(
            f"carry {first}-{last}: rise {rise[first:last + 1].max() * 100:.1f} cm, "
            f"max tilt {tilt.max():.0f} deg, {int((tilt > 90).sum())} frames past 90 deg"
        )
    print(f"curriculum horizons: {reference.stage_ends()}")
    print(f"free starts: {reference.start_candidates(max(0, reference.first_contact - 10))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
