"""Check and look at the H2 wrist + Dex5 assembly.

Run from the repository root:

    python -m simulation.h2_wrist_preview --measure
    python -m simulation.h2_wrist_preview --snapshot output/wrist/preview.png --q-wrist 0 0.3 0.6
    python -m simulation.h2_wrist_preview --viewer --sweep
    python -m simulation.h2_wrist_preview --viewer --sequence output/keypoints/clip/right
    python -m simulation.h2_wrist_preview --side left --viewer --sweep
    python -m simulation.h2_wrist_preview --bimanual output/keypoints/ketchup_grab_01 --pose data/ketchup_grab_01.npz --follow

``--bimanual`` plays the output of ``retargeter.arctic_to_dex5`` on both H2 wrists.

``--measure`` recomputes the mount from the STL meshes (centre of the yaw-link
flange and of the Dex5 wrist-end boss) and compares it with
``retargeter/h2_wrist.py``. ``--sweep`` moves one wrist joint at a time through
its range: roll turns the palm over (pronation), pitch swings the hand towards
the thumb or little finger (deviation), yaw bends the palm (flexion).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from retargeter.dex5_hand import read_binary_stl
from retargeter.h2_wrist import H2WristKinematics, h2_wrist_model, matrix_to_quat_wxyz, project_to_rotation
from simulation.dex5_physics_scene import (
    DEFAULT_DEX5_URDF,
    DEFAULT_WRIST_BASE_LIFT_FORCE_LIMIT,
    Dex5PhysicsScene,
    SceneConfig,
)


DEX5_URDFS = {
    "right": DEFAULT_DEX5_URDF,
    "left": DEFAULT_DEX5_URDF.parents[1] / "L" / "Dex5-URDF-L.urdf",
}

# Vertices within this distance of a mesh's extreme plane belong to that face.
_FACE_BAND = 0.0005


def measure_mount(side: str = "right") -> dict[str, np.ndarray]:
    """Mount translation that puts the Dex5 boss centre on the flange centre."""
    model = h2_wrist_model(side)
    palm_mesh = DEX5_URDFS[side].parent / "meshes" / ("base_link00.STL" if side == "right" else "base_link00L.STL")
    yaw_link = next(link for link in model.links if link.name.endswith("yaw_link"))
    yaw = np.asarray(read_binary_stl(model.mesh_dir / yaw_link.mesh_file), dtype=np.float64)
    flange = yaw[yaw[:, 0] > yaw[:, 0].max() - _FACE_BAND]
    flange_centre = np.array(
        [
            yaw[:, 0].max(),
            0.5 * (flange[:, 1].min() + flange[:, 1].max()),
            0.5 * (flange[:, 2].min() + flange[:, 2].max()),
        ]
    )
    palm = np.asarray(read_binary_stl(palm_mesh), dtype=np.float64)
    boss = palm[palm[:, 1] < palm[:, 1].min() + _FACE_BAND]
    boss_centre = np.array(
        [
            0.5 * (boss[:, 0].min() + boss[:, 0].max()),
            palm[:, 1].min(),
            0.5 * (boss[:, 2].min() + boss[:, 2].max()),
        ]
    )
    mount_rotation = H2WristKinematics(model).mount_rotation
    suggested = flange_centre - mount_rotation @ boss_centre
    return {
        "flange_centre": flange_centre,
        "flange_size": np.ptp(flange[:, 1:], axis=0),
        "boss_centre": boss_centre,
        "boss_size": np.ptp(boss[:, [0, 2]], axis=0),
        "suggested_mount_xyz": suggested,
        "current_mount_xyz": np.asarray(model.mount_xyz, dtype=np.float64),
    }


def _wrist_scene(side: str = "right", simplified: bool = False) -> Dex5PhysicsScene:
    return Dex5PhysicsScene.create(
        SceneConfig(
            urdf_path=DEX5_URDFS[side],
            simplified=simplified,
            wrist=True,
            movable_base=False,
            bottle_support=False,
            base_lift_force_limit=DEFAULT_WRIST_BASE_LIFT_FORCE_LIMIT,
        )
    )


def flange_gap(scene: Dex5PhysicsScene) -> float:
    """Signed distance between the yaw-link and palm collision hulls at the reset pose."""
    yaw_geom = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, "h2_wrist_collision_yaw")
    palm_geom = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_GEOM, "dex5_collision_0")
    fromto = np.zeros(6)
    return float(mujoco.mj_geomDistance(scene.model, scene.data, yaw_geom, palm_geom, 0.05, fromto))


def _set_pose(scene: Dex5PhysicsScene, q_ref: np.ndarray, q_wrist: np.ndarray) -> None:
    full = scene.kinematics.full_qpos_from_q_ref(np.asarray(q_ref, dtype=np.float32)).detach().cpu().numpy()
    scene.data.qpos[scene.qpos_addresses] = full
    scene.data.qpos[scene.wrist_qpos_addresses] = np.clip(q_wrist, scene.wrist_lower, scene.wrist_upper)
    mujoco.mj_forward(scene.model, scene.data)


def write_png(path: Path, image: np.ndarray) -> None:
    from PIL import Image

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)


def save_snapshot(path: Path, q_wrist: np.ndarray, q_ref: np.ndarray, side: str = "right") -> None:
    with _wrist_scene(side) as scene:
        scene.reset()
        _set_pose(scene, q_ref, q_wrist)
        scene.model.vis.global_.offwidth = max(scene.model.vis.global_.offwidth, 640)
        scene.model.vis.global_.offheight = max(scene.model.vis.global_.offheight, 480)
        stub = scene.data.xpos[mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "h2_wrist_forearm_stub")]
        hand = scene.data.xpos[scene.hand_body_id]
        camera = mujoco.MjvCamera()
        camera.lookat[:] = 0.5 * (stub + hand)
        camera.distance = 0.55
        options = mujoco.MjvOption()
        options.frame = mujoco.mjtFrame.mjFRAME_BODY
        images = []
        with mujoco.Renderer(scene.model, height=480, width=640) as renderer:
            # Look at the palm: it faces +y on the right hand and -y on the left.
            views = ((90.0, -15.0), (0.0, -89.0), (150.0, -25.0))
            if side == "left":
                views = ((-90.0, -15.0), (0.0, -89.0), (-150.0, -25.0))
            for azimuth, elevation in views:
                camera.azimuth = azimuth
                camera.elevation = elevation
                renderer.update_scene(scene.data, camera, options)
                images.append(renderer.render())
    write_png(path, np.concatenate(images, axis=1))


def run_viewer(*, sweep: bool, sequence: Path | None, fps: float, side: str = "right") -> None:
    from mujoco import viewer as mujoco_viewer

    q_ref_sequence = np.zeros((1, 16), dtype=np.float32)
    q_wrist_sequence = np.zeros((1, 3))
    if sequence is not None:
        q_ref_sequence = np.atleast_2d(np.load(sequence / "q_ref_sequence.npy"))
        wrist_path = sequence / "q_wrist_ref_sequence.npy"
        q_wrist_sequence = (
            np.atleast_2d(np.load(wrist_path)) if wrist_path.is_file() else np.zeros((len(q_ref_sequence), 3))
        )
        if len(q_wrist_sequence) != len(q_ref_sequence):
            raise ValueError("q_ref and q_wrist sequences have different lengths")
    with _wrist_scene(side) as scene, mujoco_viewer.launch_passive(scene.model, scene.data) as handle:
        scene.reset()
        start = time.perf_counter()
        frame = 0
        while handle.is_running():
            elapsed = time.perf_counter() - start
            if sweep:
                joint = int(elapsed // 4.0) % 3
                phase = np.sin(2.0 * np.pi * (elapsed % 4.0) / 4.0)
                q_wrist = np.zeros(3)
                q_wrist[joint] = phase * scene.wrist_upper[joint]
                q_ref = q_ref_sequence[0]
            else:
                frame = int(elapsed * fps) % len(q_ref_sequence)
                q_wrist = q_wrist_sequence[frame]
                q_ref = q_ref_sequence[frame]
            with handle.lock():
                _set_pose(scene, q_ref, q_wrist)
            handle.sync()
            time.sleep(1.0 / 60.0)


class BimanualWristModel:
    """Both Dex5 hands, each on its own H2 wrist, in one kinematic MuJoCo model.

    Each side's wrist scene (simulation/dex5_physics_scene.py) is built and
    its forearm stub subtree is attached to a new model with a side prefix. The
    right arm sits at -y and the left at +y, both forearms pointing along +x,
    so the palms face each other. Poses are set directly (no dynamics).

    With ``free_forearms`` each forearm stub gets a free joint instead, so
    ``set_hand_pose`` can put each hand anywhere (for example on the human
    hand's path); the floor then sits at ``floor_z``.
    """

    def __init__(self, separation: float = 0.30, *, free_forearms: bool = False, floor_z: float = -0.15) -> None:
        self.scenes = {side: _wrist_scene(side) for side in ("right", "left")}
        try:
            spec = mujoco.MjSpec()
            spec.compiler.degree = False
            # Same options as the attached scenes (avoids attach-conflict warnings);
            # the viewer only sets poses, so they do not affect the playback.
            spec.option.timestep = 0.001
            spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
            spec.option.gravity = [0.0, 0.0, -9.81]
            spec.visual.global_.offwidth = 1280
            spec.visual.global_.offheight = 720
            spec.worldbody.add_light(pos=[0.0, 0.0, 1.5], dir=[0.0, 0.0, -1.0], diffuse=[0.8, 0.8, 0.8])
            spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                size=[1.0, 1.0, 0.02],
                pos=[0.0, 0.0, floor_z],
                rgba=[0.20, 0.22, 0.25, 1.0],
            )
            for side, y in (("right", -0.5 * separation), ("left", 0.5 * separation)):
                scene_xml = Path(self.scenes[side]._temporary_directory.name) / "dex5_physics_scene.xml"
                child = mujoco.MjSpec.from_file(str(scene_xml))
                if free_forearms:
                    child.body("h2_wrist_forearm_stub").add_freejoint(name="h2_wrist_forearm_free")
                    y = 0.0
                frame = spec.worldbody.add_frame(pos=[0.0, y, 0.0])
                frame.attach_body(child.body("h2_wrist_forearm_stub"), f"{side}_", "")
            self.model = spec.compile()
        except Exception:
            self.close()
            raise
        self.data = mujoco.MjData(self.model)
        self.free_forearms = free_forearms
        self.finger_qpos = {}
        self.wrist_qpos = {}
        self.forearm_qpos = {}
        for side, scene in self.scenes.items():
            self.finger_qpos[side] = np.asarray(
                [self._qpos_address(f"{side}_{name}") for name in scene.kinematics.joint_names]
            )
            self.wrist_qpos[side] = np.asarray(
                [self._qpos_address(f"{side}_{name}") for name in scene.wrist_joint_names]
            )
            if free_forearms:
                self.forearm_qpos[side] = self._qpos_address(f"{side}_h2_wrist_forearm_free")

    def _qpos_address(self, joint_name: str) -> int:
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Bimanual model has no joint {joint_name}")
        return int(self.model.jnt_qposadr[joint_id])

    def set_pose(self, side: str, q_ref: np.ndarray, q_wrist: np.ndarray) -> None:
        scene = self.scenes[side]
        full = scene.kinematics.full_qpos_from_q_ref(np.asarray(q_ref, dtype=np.float32)).detach().cpu().numpy()
        self.data.qpos[self.finger_qpos[side]] = full
        self.data.qpos[self.wrist_qpos[side]] = np.clip(q_wrist, scene.wrist_lower, scene.wrist_upper)

    def set_hand_pose(self, side: str, hand_pose: np.ndarray, q_wrist: np.ndarray) -> None:
        """Move the free forearm so the Dex5 base lands at ``hand_pose`` (4x4, world)
        with the given wrist angles: T_stub = T_hand * hand_transform(q_wrist)^-1."""
        if not self.free_forearms:
            raise RuntimeError("set_hand_pose needs BimanualWristModel(free_forearms=True)")
        scene = self.scenes[side]
        assert scene.wrist_kinematics is not None
        q_wrist = np.clip(np.asarray(q_wrist, dtype=np.float64), scene.wrist_lower, scene.wrist_upper)
        stub = np.asarray(hand_pose, dtype=np.float64) @ np.linalg.inv(scene.wrist_kinematics.hand_transform(q_wrist))
        address = self.forearm_qpos[side]
        self.data.qpos[address : address + 3] = stub[:3, 3]
        self.data.qpos[address + 3 : address + 7] = matrix_to_quat_wxyz(project_to_rotation(stub[:3, :3]))

    def hand_frame(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_dex5_base")
        return self.data.xpos[body].copy(), self.data.xmat[body].reshape(3, 3).copy()

    def fingertips(self, side: str) -> np.ndarray:
        kinematics = self.scenes[side].kinematics
        tips = []
        for finger in kinematics.tip_link_names:
            body = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{kinematics.tip_link_names[finger]}")
            tips.append(self.data.xpos[body] + self.data.xmat[body].reshape(3, 3) @ kinematics.tip_offsets[finger])
        return np.asarray(tips)

    def close(self) -> None:
        for scene in self.scenes.values():
            scene.close()


def _load_side_sequences(directory: Path) -> tuple[np.ndarray, np.ndarray]:
    q_ref = np.atleast_2d(np.load(directory / "q_ref_sequence.npy"))
    wrist_path = directory / "q_wrist_ref_sequence.npy"
    q_wrist = np.atleast_2d(np.load(wrist_path)) if wrist_path.is_file() else np.zeros((len(q_ref), 3))
    if len(q_wrist) != len(q_ref):
        raise ValueError(f"q_ref and q_wrist sequences in {directory} have different lengths")
    return q_ref, q_wrist


def _load_hand_poses(directory: Path, frame_count: int) -> np.ndarray:
    """(T, 4, 4) Dex5 base poses saved by retargeter.arctic_to_dex5; gaps hold the last pose."""
    path = directory / "robot_base_pose.npy"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: retarget with retargeter.arctic_to_dex5 first")
    poses = np.asarray(np.load(path), dtype=np.float64)
    if poses.shape != (frame_count, 4, 4):
        raise ValueError(
            f"{path} must hold (T, 4, 4) hand poses for {frame_count} frames, got {poses.shape}; "
            "files from before full poses were saved hold rotations only: retarget again"
        )
    valid = np.all(np.isfinite(poses), axis=(1, 2))
    if not valid.any():
        raise ValueError(f"{path} has no valid hand pose")
    last = poses[np.flatnonzero(valid)[0]].copy()
    for index in range(frame_count):
        if valid[index]:
            last = poses[index]
        else:
            poses[index] = last
    return poses


def run_bimanual_viewer(
    directory: Path,
    *,
    fps: float,
    pose: Path | None = None,
    follow: bool = False,
) -> None:
    """Play <directory>/right and <directory>/left (q_ref + q_wrist) on both H2 wrists.

    ``follow`` places each Dex5 at its retargeted pose in every frame
    (robot_base_pose.npy) and lets the forearm follow, so the hands move along
    the person's real paths. Otherwise the forearms stay fixed side by side.

    With ``pose`` (the ARCTIC export that was retargeted) the person's
    keypoints are drawn too (see ``retargeter.arctic_to_dex5.draw_keypoints``):
    where the hand really was with ``follow``, otherwise carried along with
    each robot hand.
    """
    from mujoco import viewer as mujoco_viewer

    from retargeter.arctic_to_dex5 import draw_keypoints, load_sequence
    from retargeter.dex5_hand import Dex5Hand

    sides = ("right", "left")
    sequences = {side: _load_side_sequences(directory / side) for side in sides}
    frame_count = max(len(q_ref) for q_ref, _ in sequences.values())
    hand_poses = {side: _load_hand_poses(directory / side, len(sequences[side][0])) for side in sides}
    hands = {side: Dex5Hand(side) for side in sides}
    # The person's keypoints in each Dex5 base frame (the inverse of the retargeted base pose).
    overlay: dict[str, np.ndarray] = {}
    if pose is not None:
        human = load_sequence(pose)
        for side in sides:
            poses = hand_poses[side]
            overlay[side] = np.einsum("tji,tkj->tki", poses[:, :3, :3], human[side][: len(poses)] - poses[:, None, :3, 3])
        print("viewer: red = person's fingertips, blue = person's joints, green = Dex5 fingertips, yellow = Dex5 joints")

    if follow:
        positions = np.concatenate([poses[:, :3, 3] for poses in hand_poses.values()])
        floor_z = float(positions[:, 2].min()) - 0.25
        look_at = positions.mean(axis=0)
        bimanual = BimanualWristModel(free_forearms=True, floor_z=floor_z)
        # The hands move far from the fixed scene light: light them from the camera.
        bimanual.model.vis.headlight.ambient[:] = 0.35
        bimanual.model.vis.headlight.diffuse[:] = 0.65
    else:
        look_at = np.array([-0.12, 0.0, 0.0])
        bimanual = BimanualWristModel()
    try:
        with mujoco_viewer.launch_passive(bimanual.model, bimanual.data) as handle:
            handle.cam.lookat[:] = look_at
            handle.cam.distance = 1.0 if follow else 0.85
            handle.cam.azimuth = 180.0
            handle.cam.elevation = -25.0
            start = time.perf_counter()
            while handle.is_running():
                frame = int((time.perf_counter() - start) * fps) % frame_count
                with handle.lock():
                    for side, (q_ref, q_wrist) in sequences.items():
                        row = min(frame, len(q_ref) - 1)
                        bimanual.set_pose(side, q_ref[row], q_wrist[row])
                        if follow:
                            bimanual.set_hand_pose(side, hand_poses[side][row], q_wrist[row])
                    mujoco.mj_forward(bimanual.model, bimanual.data)
                    handle.user_scn.ngeom = 0
                    for side in overlay:
                        row = min(frame, len(overlay[side]) - 1)
                        position, rotation = bimanual.hand_frame(side)
                        human = overlay[side][row] @ rotation.T + position
                        robot = hands[side].keypoints(sequences[side][0][row].astype(np.float64)) @ rotation.T + position
                        draw_keypoints(handle.user_scn, human, robot)
                handle.sync()
                time.sleep(1.0 / 60.0)
    finally:
        bimanual.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure, render or view the H2 wrist + Dex5 assembly.")
    parser.add_argument("--side", choices=("right", "left"), default="right", help="Which hand and H2 wrist.")
    parser.add_argument("--measure", action="store_true", help="Recompute the mount from the meshes.")
    parser.add_argument("--snapshot", type=Path, default=None, help="Write three views to this PNG file.")
    parser.add_argument("--q-wrist", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("ROLL", "PITCH", "YAW"))
    parser.add_argument("--q-ref", type=Path, default=None, help="Finger pose: a q_ref_sequence.npy (first row).")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--sweep", action="store_true", help="With --viewer: sweep each wrist joint in turn.")
    parser.add_argument("--sequence", type=Path, default=None, help="With --viewer: folder with q_ref/q_wrist sequences.")
    parser.add_argument("--fps", type=float, default=30.0, help="Playback rate (ARCTIC: 30).")
    parser.add_argument(
        "--bimanual",
        type=Path,
        default=None,
        help="Folder with right/ and left/ q_ref + q_wrist sequences: play both hands on their H2 wrists.",
    )
    parser.add_argument("--pose", type=Path, default=None, help="With --bimanual: the ARCTIC export, to draw the person's keypoints.")
    parser.add_argument(
        "--follow",
        action="store_true",
        help="With --bimanual: move each hand along the human hand path (forearms follow).",
    )
    args = parser.parse_args()
    if not (args.measure or args.snapshot or args.viewer or args.bimanual):
        parser.error("choose --measure, --snapshot, --viewer and/or --bimanual")

    if args.measure:
        result = measure_mount(args.side)
        np.set_printoptions(precision=5, suppress=True)
        print(f"yaw-link flange centre (yaw frame):   {result['flange_centre']}  size y,z {result['flange_size']}")
        print(f"Dex5 wrist boss centre (Dex5 frame):  {result['boss_centre']}  size x,z {result['boss_size']}")
        print(f"suggested mount_xyz:                  {result['suggested_mount_xyz']}")
        print(f"current mount_xyz (h2_wrist.py):      {result['current_mount_xyz']}")
        difference = result["suggested_mount_xyz"] - result["current_mount_xyz"]
        print(f"difference:                           {difference}  ({np.linalg.norm(difference) * 1000:.2f} mm)")
        with _wrist_scene(args.side) as scene:
            scene.reset()
            print(f"yaw-palm collision hull distance at q=0: {flange_gap(scene) * 1000:.2f} mm (negative = overlap)")

    if args.snapshot is not None:
        q_ref = np.zeros(16, dtype=np.float32) if args.q_ref is None else np.atleast_2d(np.load(args.q_ref))[0]
        save_snapshot(args.snapshot, np.asarray(args.q_wrist, dtype=np.float64), q_ref, args.side)
        print(f"snapshot: {args.snapshot}")

    if args.viewer:
        run_viewer(sweep=args.sweep, sequence=args.sequence, fps=args.fps, side=args.side)
    if args.bimanual is not None:
        run_bimanual_viewer(args.bimanual, fps=args.fps, pose=args.pose, follow=args.follow)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
