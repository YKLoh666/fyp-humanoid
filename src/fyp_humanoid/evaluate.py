"""Assembled-sequence baselines, evaluation, coverage and NPZ export."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

from .constants import SIDES
from .data import prepare, relative
from .geometry import estimate_wrist_rotation_from_joints
from .metrics import paired_intervals, pose_metrics, summarize
from .train import predict
from .visibility import occlusion_groups


def classical(data, name, window=7):
    parameters = window if isinstance(window, dict) else {"window": window}
    window = int(parameters.get("window", 7))
    if window < 1 or window % 2 == 0:
        raise ValueError("classical window must be a positive odd number")
    polyorder = int(parameters.get("polyorder", 2))
    if name == "savgol" and not 0 <= polyorder < window:
        raise ValueError("Savitzky–Golay polyorder must be smaller than its window")
    pose = data["initialized"].copy()
    if name == "raw":
        pose[~data["available"]] = np.nan
    elif name == "moving_average":
        padded = np.pad(pose, ((window // 2, window // 2), (0, 0), (0, 0)), mode="edge")
        pose = np.stack([padded[i : i + window].mean(0) for i in range(len(pose))])
    elif name == "savgol":
        length = min(window, len(pose) if len(pose) % 2 else len(pose) - 1)
        if length > polyorder:
            pose = savgol_filter(pose, length, polyorder, axis=0)
    elif name == "hermite":
        anchors = np.flatnonzero(data["available"].all(-1))
        if len(anchors) > 1:
            observed = pose[anchors]
            frames = estimate_wrist_rotation_from_joints(observed)
            local = np.einsum("tjc,tcd->tjd", observed, frames).reshape(len(anchors), 63)
            tangents = np.gradient(local, anchors, axis=0)
            times = np.arange(len(pose)).clip(anchors[0], anchors[-1])
            interpolated = CubicHermiteSpline(anchors, local, tangents)(times).reshape(-1, 21, 3)
            rotations = Slerp(anchors, Rotation.from_matrix(frames))(times).as_matrix()
            pose = np.einsum("tjc,tdc->tjd", interpolated, rotations)
    elif name != "linear":
        raise ValueError(f"unknown baseline {name}")
    pose[:, 0] = 0
    return pose


def evaluate(recordings, config, models=None, filters=None, strata=None):
    models = models or {}
    filters = filters or {"moving_average": 7, "savgol": 7}
    rows, coverage = [], []
    for recording in recordings:
        for side in range(2):
            data = prepare(recording, side, config)
            gt = data["target"] / config.scale
            detected = data["available"].all(-1)
            valid_gt_frame = data["gt_valid"].all(-1)
            track_ok = detected.sum() >= config.min_detections
            # Dataset denominator is measured before excluding any track.
            for name in ["raw", "linear", "hermite", *filters, *models]:
                native_support = (
                    prepare(recording, side, models[name][1])["native"]
                    if name in models
                    else data["native"]
                )
                output_valid = detected if name == "raw" else native_support.all(-1) & track_ok
                coverage.append(
                    {
                        "recording": recording.key,
                        "side": SIDES[side],
                        "method": name,
                        "gt_frames": int(valid_gt_frame.sum()),
                        "valid_outputs": int((output_valid & valid_gt_frame).sum()),
                        "track_included": bool(track_ok),
                        "unsupported_frames": int((~output_valid & valid_gt_frame).sum()),
                    }
                )
            if not track_ok:
                continue
            outputs = {
                name: classical(data, name, filters.get(name, 7))
                for name in ("raw", "linear", "hermite", *filters)
            }
            for name, (model, model_config) in models.items():
                own = prepare(recording, side, model_config)
                outputs[name] = predict(model, own["features"], model_config)
            common = data["common"] & data["gt_valid"]
            gap_lengths = np.zeros(len(gt), dtype=int)
            from .utils import runs

            for start, end in runs(~detected):
                gap_lengths[start:end] = end - start
            speed = np.full(len(gt), np.nan)
            valid_speed = data["gt_valid"][1:, 1:].all(-1) & data["gt_valid"][:-1, 1:].all(-1)
            speed[1:] = np.where(
                valid_speed,
                np.linalg.norm(np.diff(gt[:, 1:], axis=0), axis=-1).mean(-1) * 30000,
                np.nan,
            )
            for name, output in outputs.items():
                native = data["native"] & data["gt_valid"]
                if name in models:
                    native = prepare(recording, side, models[name][1])["native"] & data["gt_valid"]
                subsets = {
                    "detected": common & detected[:, None],
                    "gaps": common & ~detected[:, None],
                    "common": common,
                    "native": native,
                }
                for low, high in ((1, 3), (4, 5), (6, 10)):
                    subsets[f"gap_{low}_{high}"] = (
                        common & ((gap_lengths >= low) & (gap_lengths <= high))[:, None]
                    )
                if strata is not None:
                    for feature, values in (
                        ("confidence", recording.confidence[:, side]),
                        ("speed", speed),
                    ):
                        bins = np.digitize(values, strata[feature])
                        for index, label in enumerate(("low", "medium", "high")):
                            group = np.isfinite(values) & (bins == index)
                            if feature == "confidence":
                                group &= detected
                            subsets[f"{feature}_{label}"] = common & group[:, None]
                if recording.visibility is not None and recording.visibility_known is not None:
                    known = recording.visibility_known[:, side]
                    if recording.physical_occlusion is not None:
                        subsets["physical_occluded"] = (
                            common & known & recording.physical_occlusion[:, side]
                        )
                    subsets["known_visible"] = common & known & (recording.visibility[:, side] == 1)
                subsets.update(
                    {
                        key: common & group
                        for key, group in occlusion_groups(recording, side).items()
                    }
                )
                for subset, mask in subsets.items():
                    if name == "raw" and subset not in (
                        "detected",
                        "occluded_detected",
                        "clear_detected",
                    ):
                        continue
                    row = pose_metrics(output, gt, mask, recording.rotations, left=side == 0)
                    rows.append(
                        dict(
                            recording=recording.key,
                            subject=recording.subject,
                            object=recording.name.split("_")[0],
                            side=SIDES[side],
                            method=name,
                            subset=subset,
                            frames=int(mask[:, 1:].any(-1).sum()),
                            **row,
                        )
                    )
    return rows, coverage


def write_evaluation(recordings, config, destination, models=None, filters=None, strata=None):
    import pandas as pd

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rows, coverage = evaluate(recordings, config, models, filters, strata)
    if not rows:
        raise ValueError("no eligible evaluation tracks")
    tracks, recording, summary, subjects = summarize(rows)
    for name, table in (
        ("tracks", tracks),
        ("recordings", recording),
        ("summary", summary),
        ("subjects", subjects),
        ("coverage", pd.DataFrame(coverage)),
    ):
        table.to_csv(destination / f"{name}.csv", index=False)
    counts = (
        pd.DataFrame(coverage)
        .groupby("method")[["gt_frames", "valid_outputs", "unsupported_frames"]]
        .sum()
    )
    counts["coverage_percent"] = (
        100 * counts["valid_outputs"] / counts["gt_frames"].replace(0, np.nan)
    )
    counts.to_csv(destination / "coverage_summary.csv")
    recording.groupby(["object", "method", "subset"]).mean(numeric_only=True).to_csv(
        destination / "objects.csv"
    )
    if strata is not None:
        (destination / "strata.json").write_text(json.dumps(strata, indent=2))
    occlusion_names = (
        "object_occluded",
        "other_hand_occluded",
        "externally_clear",
        "occlusion_unknown",
        "out_of_frame",
        "occluded_detected",
        "occluded_missing",
        "clear_detected",
        "clear_missing",
        "occlusion_mild",
        "occlusion_moderate",
        "occlusion_severe",
    )
    group_counts = (
        tracks[tracks.subset.isin(occlusion_names)]
        .groupby(["method", "subset"])
        .agg(
            eligible_hand_frames=("frames", "sum"),
            recordings_with_frames=(
                "recording",
                lambda x: x[tracks.loc[x.index, "frames"] > 0].nunique(),
            ),
        )
    )
    group_counts.to_csv(destination / "occlusion_counts.csv")
    summary[summary.subset.isin(occlusion_names)].to_csv(destination / "occlusion.csv", index=False)
    paired = paired_intervals(recording, "linear")
    paired.to_csv(destination / "paired.csv", index=False)
    paired_main = (
        paired[(paired["metric"] == "mpjpe20") & (paired["subset"] == "common")]
        if len(paired)
        else paired
    )
    report = (
        "\n\n".join(
            (
                (
                    "Wrist-relative evaluation (recording macro averages)\n"
                    "Position/bone: mm; PCK: %; velocity: mm/s; acceleration: mm/s².\n"
                    "Raw comparisons use detected frames; common and native support are reported separately."
                ),
                "All metrics and subsets\n" + summary.to_string(index=False),
                "Per-subject common-support metrics\n"
                + subjects[subjects.subset == "common"].to_string(index=False),
                "Coverage before track exclusions\n" + counts.to_string(),
                "Paired common MPJPE20 differences from linear (recording bootstrap 95% CI)\n"
                + paired_main.to_string(index=False),
            )
        )
        + "\n"
    )
    (destination / "summary.txt").write_text(report)
    return summary


def export(recording, model, config, path, checkpoint_path=None):
    n = len(recording.raw)
    refined = np.full_like(recording.raw, np.nan)
    initialized = np.zeros_like(recording.raw)
    raw_relative = np.full_like(recording.raw, np.nan)
    available = np.zeros((n, 2, 21), bool)
    valid_output = np.zeros((n, 2), bool)
    for side in range(2):
        data = prepare(recording, side, config)
        raw_relative[:, side], _ = relative(recording.raw[:, side])
        available[:, side] = data["available"]
        pose = predict(model, data["features"], config)
        if side == 0:
            pose[..., 0] *= -1
            data["initialized"][..., 0] *= -1
        supported = data["native"].all(-1)
        if data["available"].all(-1).sum() < config.min_detections:
            supported[:] = False
        pose[~supported] = np.nan
        refined[:, side], initialized[:, side], valid_output[:, side] = (
            pose,
            data["initialized"],
            supported,
        )
    wrist = recording.raw[:, :, 0].copy()
    display = np.full_like(wrist, np.nan)
    for side in range(2):
        anchors = np.flatnonzero(available[:, side, 0])
        if len(anchors):
            for axis in range(3):
                display[:, side, axis] = np.interp(
                    np.arange(n), anchors, wrist[anchors, side, axis]
                )
        display[~valid_output[:, side], side] = np.nan
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        joints_raw_camera=recording.raw,
        joints_raw_relative=raw_relative,
        joints_initialized_relative=initialized,
        joints_refined_relative=refined,
        wrist_raw_camera=wrist,
        wrist_display_camera=display,
        detection_confidence=recording.confidence,
        joint_availability=available,
        output_valid_mask=valid_output,
        reconstructed_mask=valid_output & ~available.all(-1),
        timestamps=recording.timestamps,
        frame_indices=recording.frame_indices,
        image_paths=recording.image_paths,
        intrinsics=recording.intrinsics,
        meta=json.dumps(
            {
                "coordinate_system": "wrist_relative_camera_aligned",
                "unit": "metre",
                "hand_order": list(SIDES),
                "source": recording.key,
                "context": "TCN receptive field; offline interpolation can use farther anchors",
                "config": asdict(config),
                "checkpoint": str(checkpoint_path) if checkpoint_path else None,
                "fps": 30,
                "joint_order": "openpose21",
                "original_handedness_restored": True,
                "global_wrist_refined": False,
            }
        ),
    )
    return path
