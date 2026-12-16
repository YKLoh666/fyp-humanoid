"""Re-evaluate wrist motion with paired ARCTIC world-to-camera extrinsics."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from hand_motion._core.config import Config, MotionConfig
from hand_motion._core.data.records import load_recording
from hand_motion._core.evaluation.world_frame import perturb_extrinsics, to_world, wrist_metrics
from hand_motion._core.refinement.motion import METHODS, refine


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", type=Path, default=Path("work/seqs"))
    parser.add_argument("--parameters", type=Path, default=Path("work/study/tuning/parameters.json"))
    parser.add_argument("--policy", type=Path, default=Path("work/study/models/policy.json"))
    parser.add_argument("--calibration", type=Path, default=Path("work/study/tuning/calibration.json"))
    parser.add_argument("--output", type=Path, default=Path("work/world_frame"))
    args = parser.parse_args()
    parameters = json.loads(args.parameters.read_text())
    methods = ("raw", "linear", "savgol", "one_euro", "structured_init", "const_rot_control",
               "orientation_refined", "wrist_refined", "refined")
    missing = set(methods) - set(METHODS)
    if missing:
        raise ValueError(f"Refiner does not provide planned methods: {sorted(missing)}")
    configs = {name: MotionConfig(**parameters.get(
        name, parameters.get("structured_init", parameters.get("stabilized", {}))
    ))
               for name in methods}
    checkpoints = {"const_rot_control": args.calibration,
                   "orientation_refined": args.policy, "wrist_refined": args.policy, "refined": args.policy}
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    sensitivity = []
    for path in tqdm(sorted(args.sequences.glob("s*/*.npz")), desc="world-frame recordings"):
        with np.load(path, allow_pickle=False) as pair:
            if not {"cam_R", "cam_T"}.issubset(pair.files):
                continue
            cam_R, cam_T = pair["cam_R"], pair["cam_T"]
        recording = load_recording(path, Config())
        for side, label in enumerate(("left", "right")):
            target = recording.gt[:, side]
            gt_valid = np.isfinite(target).all((1, 2))
            detected = np.isfinite(recording.raw[:, side]).all((1, 2)) & (recording.raw[:, side, 0, 2] > 0)
            predictions = {}
            validity = {}
            for method in methods:
                result = refine(recording, side, configs[method], method, checkpoints.get(method))
                prediction = result["joints"]
                predictions[method] = prediction
                validity[method] = result["valid"]
                valid = result["valid"] & gt_valid & detected
                pred_world = to_world(prediction, cam_R, cam_T)
                gt_world = to_world(target, cam_R, cam_T)
                row = {"recording": recording.key, "subject": recording.subject,
                       "side": label, "method": method, "frames": int(valid.sum())}
                row.update({f"camera_{k}": v for k, v in wrist_metrics(prediction, target, valid).items()})
                row.update({f"world_{k}": v for k, v in wrist_metrics(pred_world, gt_world, valid).items()})
                rows.append(row)
            scenarios = []
            scenarios.extend((f"rotation_noise_{sigma}deg", {"rotation_sigma_deg": sigma})
                             for sigma in (.1, .3, 1.))
            scenarios.extend((f"rotation_drift_{rate}deg_s", {"rotation_drift_deg_s": rate})
                             for rate in (.5, 1., 2.))
            scenarios.extend((f"translation_noise_{sigma}mm", {"translation_sigma_m": sigma / 1000})
                             for sigma in (1., 3., 10.))
            scenarios.extend((f"translation_drift_{rate}mm_s", {"translation_drift_m_s": rate / 1000})
                             for rate in (1., 3., 10.))
            scenarios.extend((f"scale_{scale:+.0%}", {"scale": scale}) for scale in (.98, 1.02, .95, 1.05))
            for scenario, perturbation in scenarios:
                noisy_R, noisy_T = perturb_extrinsics(cam_R, cam_T, seed=42, **perturbation)
                for method in ("raw", "structured_init", "refined"):
                    pred_world = to_world(predictions[method], noisy_R, noisy_T)
                    gt_world = to_world(target, cam_R, cam_T)
                    metrics = wrist_metrics(pred_world, gt_world,
                                            validity[method] & gt_valid & detected)
                    sensitivity.append({"recording": recording.key, "subject": recording.subject,
                                        "side": label, "method": method, "scenario": scenario,
                                        **{k: v for k, v in metrics.items()
                                           if k in ("position_mm", "velocity_error", "acceleration_error")}})
    if not rows:
        raise SystemExit("No paired recordings with cam_R/cam_T found")
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "world_frame_tracks.csv", index=False)
    recording = frame.groupby(["recording", "subject", "method"], as_index=False).mean(numeric_only=True)
    recording.to_csv(args.output / "world_frame_recordings.csv", index=False)
    subjects = recording.groupby(["subject", "method"], as_index=False).mean(numeric_only=True)
    subjects.to_csv(args.output / "world_frame_subjects.csv", index=False)
    summary = subjects.groupby("method", as_index=False).mean(numeric_only=True)
    summary.to_csv(args.output / "world_frame_summary.csv", index=False)
    # Paired subject bootstrap against the structured initializer, deterministic seed.
    rng = np.random.default_rng(42)
    metrics = [c for c in subjects.select_dtypes(include="number") if c != "frames"]
    baseline = subjects[subjects.method == "structured_init"].set_index("subject")
    intervals = []
    for method in methods:
        if method == "structured_init":
            continue
        current = subjects[subjects.method == method].set_index("subject")
        common = baseline.index.intersection(current.index)
        for metric in metrics:
            delta = (current.loc[common, metric] - baseline.loc[common, metric]).dropna().to_numpy()
            if not len(delta):
                continue
            samples = delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(1)
            lo, hi = np.quantile(samples, [.025, .975])
            intervals.append({"method": method, "metric": metric, "difference": delta.mean(),
                              "ci_2.5": lo, "ci_97.5": hi, "reference": "structured_init"})
    pd.DataFrame(intervals).to_csv(args.output / "world_frame_paired.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(args.output / "world_frame_pose_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
