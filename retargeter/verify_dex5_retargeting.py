"""Checks that tell you whether the MANO -> Dex5 retargeter is correct.

Run from the repository root.

Robot-only checks (no MANO data needed):

    python -m retargeter.verify_dex5_retargeting

Add a real hand, as an OBJ with the 778 MANO vertices or as an OakInk grasp:

    python -m retargeter.verify_dex5_retargeting --mano-obj output/oakink_mano_grasp.obj
    python -m retargeter.verify_dex5_retargeting --oakink-hand D:/OakInk/hand_param.pkl --mano-root D:/MANO

Add --mano-root alone to also run the flat-hand / fist behaviour check, and
--viewer or --snapshot out.png to look at the human hand on top of the robot.

What each check proves
----------------------
1. fk          The hand-written forward kinematics agrees with MuJoCo, which
               parses the same URDF independently.
2. round-trip  Fingertips produced by a known joint vector are fed back as
               targets. The optimiser must reach them, so any error left here
               is an optimiser problem, not a hand-shape problem.
3. invariance  Moving, rotating or resizing the human hand must not change the
               joint angles. Failure means the palm frame or the scale is wrong.
4. hand report Per-finger error for your data, the palm fit residual, the
               scale and which joints sit on a limit.
5. behaviour   A flat MANO hand must give an open Dex5 hand and a fist must
               give clearly more finger flexion.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retargeter.dex5_retargeting import (  # noqa: E402
    FINGER_NAMES,
    Dex5Retargeter,
    HumanHandState,
    RetargetingResult,
    extract_human_hand_state_from_mano_vertices,
    load_mano_obj_vertices,
)
from simulation.mujoco_dex5_qref_test import apply_q_ref, load_dex5_model  # noqa: E402


FK_TOLERANCE = 1e-5
ROUND_TRIP_MEDIAN_TOLERANCE = 2e-3
ROUND_TRIP_MAX_TOLERANCE = 6e-3
INVARIANCE_TOLERANCE = 0.01
PALM_FIT_TOLERANCE = 0.010
LIMIT_MARGIN = 1e-3


def _status(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def _cleanup(loaded_urdf) -> None:
    if hasattr(loaded_urdf, "cleanup"):
        loaded_urdf.cleanup()
    else:
        loaded_urdf.unlink(missing_ok=True)


def check_forward_kinematics(urdf_path: Path, samples: int, rng: np.random.Generator) -> bool:
    kinematics, model, loaded_urdf = load_dex5_model(urdf_path)
    try:
        data = mujoco.MjData(model)
        lower = kinematics.lower[kinematics.command_indices]
        upper = kinematics.upper[kinematics.command_indices]
        worst = 0.0
        for _ in range(samples):
            q_ref = rng.uniform(lower, upper).astype(np.float32)
            apply_q_ref(model, data, kinematics, q_ref)
            tips = kinematics.fingertip_positions(q_ref)
            for finger in FINGER_NAMES:
                body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, kinematics.tip_link_names[finger])
                reference = data.xpos[body_id] + data.xmat[body_id].reshape(3, 3) @ kinematics.tip_offsets[finger]
                worst = max(worst, float(np.linalg.norm(reference - tips[finger].numpy())))
    finally:
        _cleanup(loaded_urdf)
    passed = worst < FK_TOLERANCE
    print(f"[{_status(passed)}] fk          worst fingertip difference to MuJoCo: {worst * 1000.0:.5f} mm")
    return passed


def check_round_trip(retargeter: Dex5Retargeter, samples: int, steps: int, rng: np.random.Generator) -> bool:
    worst_per_sample = []
    for _ in range(samples):
        q_true = rng.uniform(retargeter.command_lower, retargeter.command_upper).astype(np.float32)
        tips = {name: value.numpy() for name, value in retargeter.kinematics.fingertip_positions(q_true).items()}
        state = HumanHandState(palm_pose=np.eye(4, dtype=np.float32), fingertips=tips)
        result = retargeter.retarget(state, steps=steps)
        worst_per_sample.append(max(result.tip_errors.values()))
    median = float(np.median(worst_per_sample))
    worst = float(np.max(worst_per_sample))
    passed = median < ROUND_TRIP_MEDIAN_TOLERANCE and worst < ROUND_TRIP_MAX_TOLERANCE
    print(
        f"[{_status(passed)}] round-trip  worst finger per pose: median {median * 1000.0:.2f} mm, "
        f"max {worst * 1000.0:.2f} mm over {samples} random poses"
    )
    return passed


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    matrix, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(matrix) < 0.0:
        matrix[:, 0] *= -1.0
    return matrix


def check_invariance(retargeter: Dex5Retargeter, vertices: np.ndarray, steps: int, rng: np.random.Generator) -> bool:
    reference = retargeter.retarget(extract_human_hand_state_from_mano_vertices(vertices), steps=steps)
    rotation = _random_rotation(rng)
    moved = 1.3 * vertices.astype(np.float64) @ rotation.T + rng.uniform(-1.0, 1.0, size=3)
    other = retargeter.retarget(extract_human_hand_state_from_mano_vertices(moved), steps=steps)
    joint_difference = float(np.max(np.abs(reference.q_ref - other.q_ref)))
    target_difference = max(
        float(np.linalg.norm(reference.target_fingertips[name] - other.target_fingertips[name]))
        for name in FINGER_NAMES
    )
    passed = joint_difference < INVARIANCE_TOLERANCE and target_difference < 1e-4
    print(
        f"[{_status(passed)}] invariance  after rotating, moving and scaling the hand by 1.3: "
        f"targets moved {target_difference * 1000.0:.4f} mm, joints changed {joint_difference:.5f} rad"
    )
    return passed


def report_hand(label: str, retargeter: Dex5Retargeter, vertices: np.ndarray, steps: int) -> tuple[bool, RetargetingResult]:
    state = extract_human_hand_state_from_mano_vertices(vertices)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = retargeter.retarget(state, steps=steps)
    side_matches = state.side == retargeter.kinematics.side
    fit_ok = result.alignment_rmse < PALM_FIT_TOLERANCE
    passed = side_matches and fit_ok
    print(f"[{_status(passed)}] hand report {label}")
    print(f"         detected hand side : {state.side} (URDF is {retargeter.kinematics.side})")
    print(f"         palm fit residual  : {result.alignment_rmse * 1000.0:.1f} mm (limit {PALM_FIT_TOLERANCE * 1000.0:.0f} mm)")
    print(f"         human -> Dex5 scale: {result.scale:.3f}")
    print(
        "         fingertip error    : "
        + ", ".join(f"{name} {result.tip_errors[name] * 1000.0:.1f} mm" for name in FINGER_NAMES)
    )
    at_limit = [
        name
        for name, value, lower, upper in zip(
            retargeter.kinematics.command_joint_names,
            result.q_ref,
            retargeter.command_lower,
            retargeter.command_upper,
        )
        if value <= lower + LIMIT_MARGIN or value >= upper - LIMIT_MARGIN
    ]
    print(f"         joints on a limit  : {', '.join(at_limit) if at_limit else 'none'}")
    return passed, result


def _load_mano(mano_root: Path, side: str):
    from retargeter.oakink_to_dex5 import load_mano_model

    return load_mano_model(mano_root, side=side)


def _mano_vertices(mano, backend: str, pose: np.ndarray, shape: np.ndarray | None = None) -> np.ndarray:
    from retargeter.oakink_to_dex5 import generate_mano_vertices

    return generate_mano_vertices(
        mano,
        backend,
        pose,
        np.zeros(10, dtype=np.float32) if shape is None else shape,
        np.zeros(3, dtype=np.float32),
    )


def _curl_pose(side: str, angle: float) -> np.ndarray:
    """Flex every joint of the four fingers by ``angle`` radians (thumb left flat)."""
    pose = np.zeros((16, 3), dtype=np.float32)
    pose[1:13, 2] = angle if side == "right" else -angle
    return pose.reshape(48)


def check_behaviour(retargeter: Dex5Retargeter, mano_root: Path, steps: int) -> bool:
    side = retargeter.kinematics.side
    mano, backend = _load_mano(mano_root, side)
    names = retargeter.kinematics.command_joint_names
    # Pitch joints of the four fingers (skip the thumb, which the curl pose leaves flat).
    pitch = [index for index, name in enumerate(names) if name.startswith("Pitch") and index >= 4]
    flexion = []
    for angle in (0.0, 0.5, 1.0):
        vertices = _mano_vertices(mano, backend, _curl_pose(side, angle))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = retargeter.retarget(extract_human_hand_state_from_mano_vertices(vertices), steps=steps)
        flexion.append(float(np.mean(result.q_ref[pitch])))
    open_ok = flexion[0] < 0.25
    monotonic = flexion[0] < flexion[1] < flexion[2] and flexion[2] > flexion[0] + 0.5
    passed = open_ok and monotonic
    print(
        f"[{_status(passed)}] behaviour   mean finger flexion for MANO curl 0.0 / 0.5 / 1.0 rad: "
        + " / ".join(f"{value:.2f}" for value in flexion)
        + " rad (flat hand must stay open, flexion must rise)"
    )
    return passed


def run_batch(
    retargeter: Dex5Retargeter,
    oakink_dir: Path,
    mano_root: Path,
    *,
    limit: int,
    steps: int,
    csv_path: Path | None,
) -> bool:
    """Retarget many OakInk grasps and summarise how well the retargeter does."""
    import csv

    from retargeter.oakink_to_dex5 import extract_oakink_mano_frames, generate_mano_vertices, load_oakink_hand_param

    paths = sorted(oakink_dir.rglob("hand_param.pkl"))
    if not paths:
        print(f"[FAIL] batch       no hand_param.pkl under {oakink_dir}")
        return False
    if limit < len(paths):
        # Evenly spaced so every object folder is represented.
        paths = [paths[index] for index in np.linspace(0, len(paths) - 1, limit).round().astype(int)]
    side = retargeter.kinematics.side
    mano, backend = _load_mano(mano_root, side)
    lower = retargeter.command_lower
    upper = retargeter.command_upper
    rows = []
    for index, path in enumerate(paths):
        frame = extract_oakink_mano_frames(load_oakink_hand_param(path))[0]
        vertices = generate_mano_vertices(mano, backend, frame.pose_axis_angle, frame.shape, frame.translation)
        state = extract_human_hand_state_from_mano_vertices(vertices)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = retargeter.retarget(state, steps=steps)
        on_limit = int(np.sum((result.q_ref <= lower + LIMIT_MARGIN) | (result.q_ref >= upper - LIMIT_MARGIN)))
        rows.append(
            {
                "path": str(path),
                "side": state.side,
                "palm_fit_mm": result.alignment_rmse * 1000.0,
                "scale": result.scale,
                **{f"{name}_mm": result.tip_errors[name] * 1000.0 for name in FINGER_NAMES},
                "worst_tip_mm": max(result.tip_errors.values()) * 1000.0,
                "joints_on_limit": on_limit,
            }
        )
        if (index + 1) % 50 == 0:
            print(f"         batch progress: {index + 1}/{len(paths)}", flush=True)

    def column(name: str) -> np.ndarray:
        return np.asarray([row[name] for row in rows], dtype=np.float64)

    wrong_side = sum(row["side"] != side for row in rows)
    palm_fit = column("palm_fit_mm")
    passed = wrong_side == 0 and float(np.percentile(palm_fit, 95)) < PALM_FIT_TOLERANCE * 1000.0
    print(f"[{_status(passed)}] batch       {len(rows)} OakInk grasps from {oakink_dir}")
    print(f"         hand side detected as {side}: {len(rows) - wrong_side}/{len(rows)}")
    print("         value                median     p90     max")
    for label, name in (
        ("palm fit residual mm", "palm_fit_mm"),
        ("human -> Dex5 scale ", "scale"),
        *((f"{finger:6s} tip error mm", f"{finger}_mm") for finger in FINGER_NAMES),
        ("worst finger mm     ", "worst_tip_mm"),
        ("joints on a limit   ", "joints_on_limit"),
    ):
        values = column(name)
        print(f"         {label:20s} {np.median(values):6.2f}  {np.percentile(values, 90):6.2f}  {values.max():6.2f}")
    order = np.argsort(column("worst_tip_mm"))
    for label, row_index in (("best", order[0]), ("median", order[len(order) // 2]), ("worst", order[-1])):
        row = rows[row_index]
        print(f"         {label:6s} grasp ({row['worst_tip_mm']:.1f} mm): {row['path']}")
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"         per-grasp table    : {csv_path}")
    return passed


def _add_sphere(scene: mujoco.MjvScene, position: np.ndarray, radius: float, rgba: tuple[float, float, float, float]) -> None:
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


def _draw_overlay(scene: mujoco.MjvScene, result: RetargetingResult, vertices: np.ndarray) -> None:
    """Human hand mapped into the Dex5 base frame, plus targets and robot tips."""
    matrix = result.human_to_robot.astype(np.float64)
    mapped = vertices.astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    for point in mapped[::2]:
        _add_sphere(scene, point, 0.002, (0.3, 0.7, 1.0, 1.0))
    for name in FINGER_NAMES:
        _add_sphere(scene, result.target_fingertips[name], 0.006, (1.0, 0.1, 0.1, 1.0))
        _add_sphere(scene, result.robot_fingertips[name], 0.005, (0.1, 0.9, 0.1, 1.0))


def show_overlay(
    urdf_path: Path,
    result: RetargetingResult,
    vertices: np.ndarray,
    *,
    viewer: bool,
    snapshot: Path | None,
) -> None:
    kinematics, model, loaded_urdf = load_dex5_model(urdf_path)
    try:
        data = mujoco.MjData(model)
        apply_q_ref(model, data, kinematics, result.q_ref)
        palm_sign = 1.0 if kinematics.side == "right" else -1.0
        if snapshot is not None:
            camera = mujoco.MjvCamera()
            camera.lookat[:] = (-0.02, 0.07, 0.03 * palm_sign)
            camera.distance = 0.32
            # MuJoCo elevation is negative when the camera looks down the -z axis.
            views = (("palm", 90.0, -65.0 * palm_sign), ("side", 180.0, -10.0 * palm_sign))
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, 800)
            model.vis.global_.offheight = max(model.vis.global_.offheight, 600)
            with mujoco.Renderer(model, height=600, width=800) as renderer:
                images = []
                for _, azimuth, elevation in views:
                    camera.azimuth = azimuth
                    camera.elevation = elevation
                    renderer.update_scene(data, camera)
                    _draw_overlay(renderer.scene, result, vertices)
                    images.append(renderer.render())
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            _write_png(snapshot, np.concatenate(images, axis=1))
            print(f"         snapshot written   : {snapshot} (left: palm view, right: side view)")
        if viewer:
            from mujoco import viewer as mujoco_viewer

            print("         viewer: blue dots = human hand, red = fingertip targets, green = Dex5 fingertips")
            with mujoco_viewer.launch_passive(model, data) as handle:
                while handle.is_running():
                    with handle.lock():
                        handle.user_scn.ngeom = 0
                        _draw_overlay(handle.user_scn, result, vertices)
                    handle.sync()
    finally:
        _cleanup(loaded_urdf)


def _write_png(path: Path, image: np.ndarray) -> None:
    """Minimal PNG writer so the snapshot needs no extra dependency."""
    import struct
    import zlib

    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[row].astype(np.uint8).tobytes() for row in range(height))

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload))

    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the MANO -> Dex5 retargeter.")
    parser.add_argument("--urdf", type=Path, default=None, help="Dex5 URDF. Defaults to the URDF matching --side.")
    parser.add_argument("--side", choices=("right", "left"), default="right")
    parser.add_argument("--mano-obj", type=Path, default=None, help="OBJ file holding the 778 MANO vertices.")
    parser.add_argument("--oakink-hand", type=Path, default=None, help="OakInk hand_param.pkl (needs --mano-root).")
    parser.add_argument("--mano-root", type=Path, default=None, help="Folder with MANO_RIGHT.pkl / MANO_LEFT.pkl.")
    parser.add_argument("--oakink-dir", type=Path, default=None, help="Folder searched for hand_param.pkl files; runs the batch check (needs --mano-root).")
    parser.add_argument("--limit", type=int, default=200, help="Maximum number of grasps for the batch check.")
    parser.add_argument("--batch-csv", type=Path, default=None, help="Write the per-grasp batch table to this CSV file.")
    parser.add_argument("--samples", type=int, default=20, help="Random poses for the fk and round-trip checks.")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--viewer", action="store_true", help="Open the MuJoCo viewer with the human hand overlaid.")
    parser.add_argument("--snapshot", type=Path, default=None, help="Write the overlay to this PNG file.")
    args = parser.parse_args()

    if args.urdf is None:
        letter = "R" if args.side == "right" else "L"
        args.urdf = PROJECT_ROOT / "assets" / "robots" / "Dex5-1P" / letter / f"Dex5-URDF-{letter}.urdf"
    if (args.oakink_hand is not None or args.oakink_dir is not None) and args.mano_root is None:
        parser.error("--oakink-hand and --oakink-dir need --mano-root")

    rng = np.random.default_rng(args.seed)
    retargeter = Dex5Retargeter(args.urdf)
    side = retargeter.kinematics.side
    print(f"Dex5 URDF: {args.urdf} ({side} hand)")

    results = [
        check_forward_kinematics(args.urdf, args.samples, rng),
        check_round_trip(retargeter, args.samples, args.steps, rng),
    ]

    vertices = None
    label = ""
    if args.mano_obj is not None:
        vertices = load_mano_obj_vertices(args.mano_obj)
        label = str(args.mano_obj)
    elif args.oakink_hand is not None:
        from retargeter.oakink_to_dex5 import extract_oakink_mano_frames, generate_mano_vertices, load_oakink_hand_param

        frame = extract_oakink_mano_frames(load_oakink_hand_param(args.oakink_hand))[0]
        mano, backend = _load_mano(args.mano_root, side)
        vertices = generate_mano_vertices(mano, backend, frame.pose_axis_angle, frame.shape, frame.translation)
        label = str(args.oakink_hand)
    elif args.mano_root is not None:
        mano, backend = _load_mano(args.mano_root, side)
        vertices = _mano_vertices(mano, backend, _curl_pose(side, 0.5))
        label = "MANO half-curled hand"

    result = None
    if vertices is None:
        print("[SKIP] invariance, hand report: pass --mano-obj, --oakink-hand or --mano-root")
    else:
        results.append(check_invariance(retargeter, vertices, args.steps, rng))
        passed, result = report_hand(label, retargeter, vertices, args.steps)
        results.append(passed)

    if args.oakink_dir is not None:
        results.append(
            run_batch(
                retargeter,
                args.oakink_dir,
                args.mano_root,
                limit=args.limit,
                steps=args.steps,
                csv_path=args.batch_csv,
            )
        )

    if args.mano_root is None:
        print("[SKIP] behaviour: pass --mano-root")
    else:
        results.append(check_behaviour(retargeter, args.mano_root, args.steps))

    if args.viewer or args.snapshot is not None:
        if result is None:
            print("[SKIP] overlay: needs a hand (--mano-obj, --oakink-hand or --mano-root)")
        else:
            show_overlay(args.urdf, result, vertices, viewer=args.viewer, snapshot=args.snapshot)

    print("ALL CHECKS PASSED" if all(results) else "SOME CHECKS FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
