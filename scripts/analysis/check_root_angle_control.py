"""Does the fixed-rotation control really carry its rotation into the root-orientation arrays?

Run from the repo root (same environment as the study):
    uv run python scripts/analysis/check_root_angle_control.py

Why: the report says the control lowers joint error (17.99 -> 13.98 mm on s06) but leaves the
direct MANO root-angle error unchanged (10.471 vs 10.465 deg). That is only a real result if the
control's rotation is actually present in the root rotation that the angle metric reads.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hand_motion._core.config import Config, MotionConfig
from hand_motion._core.data import load_recordings
from hand_motion._core.refinement.motion import refine

SIDES = ("left", "right")
S06_JOINT_GAIN_MM = 17.990 - 13.979


def angle_deg(rotation):
    cosine = np.clip((np.trace(rotation, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cosine))


def main(argv=None):
    config = Config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calibration",
        type=Path,
        default=config.work_dir / "study" / "tuning" / "calibration.json",
    )
    parser.add_argument("--sequences", type=Path, default=config.seq_dir)
    args = parser.parse_args(argv)
    if not args.calibration.is_file():
        parser.error(f"calibration file not found: {args.calibration}")
    calibration = json.loads(args.calibration.read_text())
    magnitude = []
    for side, matrix in enumerate(calibration["rotations_row_vectors"]):
        magnitude.append(float(angle_deg(np.asarray(matrix))))
        print(f"{SIDES[side]:>5}: fixed rotation magnitude = {magnitude[-1]:.2f} deg")

    motion = MotionConfig()
    worst, radii, compared = 0.0, [], 0
    for record in load_recordings(args.sequences, ("test",))[:3]:
        for side in (0, 1):
            base = refine(record, side, motion, "structured_init")
            control = refine(record, side, motion, "const_rot_control", args.calibration)
            if base["wrist_rotation"] is None or control["wrist_rotation"] is None:
                print("FAIL: no wrist_rotation in the output; the angle metric has nothing to read")
                return 1
            a, b = base["wrist_rotation"], control["wrist_rotation"]
            ok = np.isfinite(a).all((1, 2)) & np.isfinite(b).all((1, 2))
            if not ok.any():
                continue
            compared += int(ok.sum())
            # This relative rotation measures the control's change from the initializer root.
            change = angle_deg(b[ok] @ np.swapaxes(a[ok], -1, -2))
            worst = max(worst, float(np.abs(change - magnitude[side]).max()))
            joints = base["joints"][ok] - base["joints"][ok][:, :1]
            radii.append(float(np.linalg.norm(joints[:, 1:], axis=-1).mean()))

    if not compared:
        print("FAIL: no finite root rotations were available for comparison")
        return 1
    print(
        f"\nmax | angle(control root, stabilised root) - fixed rotation magnitude | = {worst:.4f} deg"
    )
    radius_mm = 1000 * float(np.mean(radii))
    theta = np.radians(np.mean(magnitude))
    print(
        f"mean joint radius {radius_mm:.0f} mm; a {np.degrees(theta):.2f} deg turn moves a joint by up to "
        f"~{radius_mm * theta:.1f} mm (observed s06 joint-error gain: {S06_JOINT_GAIN_MM:.1f} mm)"
    )
    if worst < 0.05:
        print(
            "\nPASS: the control's rotation is present in the root arrays. The angle metric must read "
            "control['wrist_rotation'] (camera space); the fixed rotation aligns the joint cloud "
            "without matching the MANO root."
        )
        return 0
    print(
        "\nFAIL: the control's root differs from the expected rotation. The reported root-angle result "
        "for the control cannot be trusted until this is fixed."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
