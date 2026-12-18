"""Populate selected report tables/figure from frozen caches and fold policies.

This helper does not train models or modify policy files. Outputs go under
work/report_additions/placeholders/ and docs/report_figures/.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from hand_motion._core.config import MotionConfig
from hand_motion._core.data import load_recording, supported
from hand_motion._core.data.visibility import occlusion_groups
from hand_motion._core.evaluation.metrics import root_orientation_error_deg
from hand_motion._core.refinement.motion import refine

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/report_additions/placeholders"


def dataset_coverage(files):
    totals = {
        side: {
            key: 0
            for key in (
                "gt_frames",
                "detected_frames",
                "supported_frames",
                "gap_runs",
                "eligible_tracks",
                "clear_detected",
                "occluded_detected",
                "unknown_detected",
            )
        }
        for side in (0, 1)
    }
    track_count = {0: 0, 1: 0}
    for path in tqdm(files, desc="Dataset coverage", unit="recording"):
        record = load_recording(path)
        for side in (0, 1):
            value = totals[side]
            track_count[side] += 1
            gt = np.isfinite(record.gt[:, side]).all(axis=(1, 2))
            detected = np.isfinite(record.raw[:, side]).all(axis=(1, 2)) & (
                record.raw[:, side, 0, 2] > 0
            )
            detected_gt = detected & gt
            supported_gt = supported(detected_gt, 10) & gt
            bridged = supported_gt & ~detected_gt
            edges = np.diff(np.r_[False, bridged, False].astype(np.int8))
            value["gt_frames"] += int(gt.sum())
            value["detected_frames"] += int(detected_gt.sum())
            value["supported_frames"] += int(supported_gt.sum())
            value["gap_runs"] += int(np.sum(edges == 1))
            value["eligible_tracks"] += int(detected_gt.sum() >= 50)

            groups = occlusion_groups(record, side)
            clear = groups.get("clear_detected")
            occluded = groups.get("occluded_detected")
            if clear is None or occluded is None:
                value["unknown_detected"] += int(detected_gt.sum())
                continue
            clear_frame = clear[:, 0] & detected_gt
            occluded_frame = occluded[:, 0] & detected_gt
            unknown_frame = detected_gt & ~clear_frame & ~occluded_frame
            value["clear_detected"] += int(clear_frame.sum())
            value["occluded_detected"] += int(occluded_frame.sum())
            value["unknown_detected"] += int(unknown_frame.sum())

    rows = []
    for side, label in ((0, "Left"), (1, "Right")):
        row = {"side": label, **totals[side], "tracks": track_count[side]}
        row["detection_percent"] = 100 * row["detected_frames"] / row["gt_frames"]
        row["support_percent"] = 100 * row["supported_frames"] / row["gt_frames"]
        denominator = max(row["detected_frames"], 1)
        for name in ("clear", "occluded", "unknown"):
            row[f"{name}_percent"] = 100 * row[f"{name}_detected"] / denominator
        rows.append(row)

    combined = {}
    for key in totals[0]:
        combined[key] = totals[0][key] + totals[1][key]
    combined["tracks"] = track_count[0] + track_count[1]
    combined["side"] = "Combined"
    combined["detection_percent"] = 100 * combined["detected_frames"] / combined["gt_frames"]
    combined["support_percent"] = 100 * combined["supported_frames"] / combined["gt_frames"]
    for name in ("clear", "occluded", "unknown"):
        combined[f"{name}_percent"] = (
            100 * combined[f"{name}_detected"] / max(combined["detected_frames"], 1)
        )
    rows.append(combined)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "dataset_coverage.csv", index=False)
    return result


def seed42_root_angles():
    cached = [OUT / f"seed42_fold_{fold}_recordings.csv" for fold in (1, 2, 3)]
    if all(path.is_file() for path in cached):
        fold_subject_rows = []
        fold_rows = []
        for fold, path in enumerate(cached, start=1):
            frame = pd.read_csv(path)
            frame = frame[
                (frame.subset == "detected") & frame.method.isin(("structured_init", "refined"))
            ]
            subjects = frame.groupby(["subject", "method"], as_index=False)[
                "root_orientation_deg"
            ].mean()
            subjects["subset"] = "detected"
            subjects["fold"] = fold
            subjects.to_csv(OUT / f"seed42_fold_{fold}_subjects.csv", index=False)
            fold_subject_rows.extend(subjects.to_dict("records"))
            for method, values in subjects.groupby("method").root_orientation_deg:
                fold_rows.append(
                    {
                        "fold": fold,
                        "method": method,
                        "subjects": int(values.notna().sum()),
                        "root_orientation_deg": float(values.mean()),
                    }
                )
        subjects = pd.DataFrame(fold_subject_rows)
        subjects.to_csv(OUT / "seed42_fold_subjects.csv", index=False)
        pd.DataFrame(fold_rows).to_csv(OUT / "seed42_root_angle_folds.csv", index=False)
        by_method = subjects.groupby("method").root_orientation_deg.mean()
        initializer, refined = float(by_method["structured_init"]), float(by_method["refined"])
        pd.DataFrame(
            [
                {"method": "structured_init", "root_orientation_deg": initializer},
                {"method": "refined", "root_orientation_deg": refined},
            ]
        ).to_csv(OUT / "root_angle_macro.csv", index=False)
        return initializer, refined, refined - initializer

    files = {f"{p.parent.name}/{p.stem}": p for p in (ROOT / "work/seqs").glob("s*/*.npz")}
    fold_subject_rows = []
    fold_rows = []
    for fold in (1, 2, 3):
        folder = ROOT / f"work/cross_subject/fold_{fold}"
        roles = json.loads((folder / "splits.json").read_text())
        params_path = folder / "tuning/parameters.json"
        params = json.loads(params_path.read_text())
        motion_values = params.get("structured_init", params.get("stabilized", {}))
        motion = MotionConfig(**motion_values)
        methods = ("structured_init", "refined")
        policy = folder / "models/policy.json"
        subject_values = {}
        test_keys = [key for key, role in roles.items() if role == "test"]
        print(f"Evaluating seed-42 fold {fold}: {len(test_keys)} recordings", flush=True)
        for key in tqdm(test_keys, desc=f"Seed-42 fold {fold}", unit="recording"):
            record = load_recording(files[key])
            per_record = {method: [] for method in methods}
            for side in (0, 1):
                gt_root = record.rotations @ record.gt_root_rotations[:, side]
                if side == 0:
                    mirror = np.diag([-1.0, 1.0, 1.0])
                    gt_root = mirror @ gt_root @ mirror
                available = np.isfinite(record.raw[:, side]).all((1, 2)) & (
                    record.raw[:, side, 0, 2] > 0
                )
                gt_valid = np.isfinite(record.gt[:, side]).all((1, 2))
                side_outputs = {
                    method: refine(
                        record,
                        side,
                        motion,
                        method,
                        policy if method == "refined" else None,
                    )
                    for method in methods
                }
                for method, output in side_outputs.items():
                    if output.get("rotations") is None:
                        raise RuntimeError(f"{key}: {method} did not return root rotations")
                common = np.logical_and.reduce(
                    [output["valid"] for output in side_outputs.values()]
                )
                for method, output in side_outputs.items():
                    angle = root_orientation_error_deg(
                        output["rotations"][:, 0],
                        gt_root,
                        available & gt_valid & common,
                    )
                    per_record[method].append(angle)
            for method, values in per_record.items():
                finite = np.asarray(values, dtype=float)
                finite = finite[np.isfinite(finite)]
                if finite.size:
                    subject_values.setdefault((record.subject, method), []).append(
                        float(finite.mean())
                    )
            del record
        detected_rows = []
        for method in methods:
            values = []
            for (subject, candidate), recordings_for_subject in subject_values.items():
                if candidate != method:
                    continue
                score = float(np.mean(recordings_for_subject))
                values.append(score)
                detected_rows.append(
                    {
                        "subject": subject,
                        "method": method,
                        "subset": "detected",
                        "root_orientation_deg": score,
                        "fold": fold,
                    }
                )
            fold_rows.append(
                {
                    "fold": fold,
                    "method": method,
                    "subjects": len(values),
                    "root_orientation_deg": float(np.mean(values)),
                }
            )
        pd.DataFrame(detected_rows).to_csv(OUT / f"seed42_fold_{fold}_subjects.csv", index=False)
        fold_subject_rows.extend(detected_rows)

    subjects = pd.DataFrame(fold_subject_rows)
    subjects.to_csv(OUT / "seed42_fold_subjects.csv", index=False)
    by_method = subjects.groupby("method").root_orientation_deg.mean()
    refined = float(by_method["refined"])
    initializer = float(by_method["structured_init"])
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(OUT / "seed42_root_angle_folds.csv", index=False)
    return initializer, refined, refined - initializer


def structural_frame_scores(record, width, height):
    """Score frames with visible, in-frame, detected hands and a grasp-like pose."""
    n = len(record.raw)
    detected = np.isfinite(record.raw).all(axis=(2, 3)) & (record.raw[:, :, 0, 2] > 0)
    gt_valid = np.isfinite(record.gt).all(axis=(2, 3)) & (record.gt[:, :, 0, 2] > 0)
    clear = []
    projected = []
    for side in (0, 1):
        groups = occlusion_groups(record, side)
        clear.append(groups.get("clear_detected", np.zeros((n, 21), dtype=bool))[:, 0])
        joints = record.gt[:, side]
        image = (record.intrinsics @ joints.transpose(0, 2, 1)).transpose(0, 2, 1)
        projected.append(
            image[:, :, :2] / np.where(joints[:, :, 2:3] > 1e-6, joints[:, :, 2:3], np.nan)
        )

    eligible = detected.all(axis=1) & gt_valid.all(axis=1) & np.logical_and.reduce(clear)
    scores = np.full(n, -np.inf, dtype=float)
    for frame in np.flatnonzero(eligible):
        centers, margins, grasp_ratios = [], [], []
        for side in (0, 1):
            uv = projected[side][frame]
            in_frame = (
                np.isfinite(uv).all(axis=1)
                & (uv[:, 0] >= 12)
                & (uv[:, 0] < width - 12)
                & (uv[:, 1] >= 12)
                & (uv[:, 1] < height - 12)
            )
            if in_frame.sum() < 18:
                break
            points = uv[in_frame]
            low, high = points.min(axis=0), points.max(axis=0)
            palm_width = np.linalg.norm(uv[0] - uv[9])
            if palm_width < 15 or (high - low).max() < 55:
                break
            centers.append((low + high) / 2)
            margins.append(min(low[0], low[1], width - high[0], height - high[1]))
            grasp_ratios.append(np.linalg.norm(uv[4] - uv[8]) / palm_width)
        else:
            separation = np.linalg.norm(centers[0] - centers[1]) / width
            if min(grasp_ratios) > 0.8 or separation > 0.75:
                continue
            center_score = 1 - np.linalg.norm(
                (np.mean(centers, axis=0) - [width / 2, height / 2]) / [width, height]
            )
            margin_score = min(margins) / min(width, height)
            grasp_score = max(0, 1 - abs(min(grasp_ratios) - 0.45) / 0.45)
            scores[frame] = (
                0.35 * center_score
                + 0.35 * min(margin_score, 0.3) / 0.3
                + 0.2 * grasp_score
                + 0.1 * (1 - separation)
            )
    return scores


def select_qualitative_example(files):
    """Find an s06 frame with clear hands and consistent raw-to-refined gains."""
    from hand_motion._core.config import Config

    params = json.loads((ROOT / "work/study/tuning/parameters.json").read_text())
    motion = MotionConfig(**params.get("structured_init", params.get("stabilized", {})))
    ranked = []
    for path in files:
        if path.parent.name != "s06":
            continue
        record = load_recording(path, Config())
        with Image.open(record.image_paths[0]) as image:
            width, height = image.size
        scores = structural_frame_scores(record, width, height)
        candidates = np.flatnonzero(np.isfinite(scores) & (scores >= 0.7))
        if len(np.flatnonzero(np.isfinite(scores))) < 30 or not len(candidates):
            continue
        outputs = {
            method: [
                refine(
                    record,
                    side,
                    motion,
                    method,
                    ROOT / "work/study/models/policy.json" if method == "refined" else None,
                )["joints"]
                for side in (0, 1)
            ]
            for method in ("raw", "refined")
        }

        def errors(method):
            absolute, wrist_relative, projected = [], [], []
            for side in (0, 1):
                prediction = outputs[method][side]
                target = record.gt[:, side]
                absolute.append(np.linalg.norm(prediction - target, axis=-1).mean(axis=1))
                relative_prediction = prediction[:, 1:] - prediction[:, :1]
                relative_target = target[:, 1:] - target[:, :1]
                wrist_relative.append(
                    np.linalg.norm(relative_prediction - relative_target, axis=-1).mean(axis=1)
                )
                prediction = prediction[:, 1:]
                target = target[:, 1:]
                prediction_uv = (record.intrinsics @ prediction.transpose(0, 2, 1)).transpose(0, 2, 1)
                target_uv = (record.intrinsics @ target.transpose(0, 2, 1)).transpose(0, 2, 1)
                prediction_uv = prediction_uv[:, :, :2] / prediction[:, :, 2:3]
                target_uv = target_uv[:, :, :2] / target[:, :, 2:3]
                projected.append(np.linalg.norm(prediction_uv - target_uv, axis=-1).mean(axis=1))
            return tuple(np.mean(values, axis=0) for values in (absolute, wrist_relative, projected))

        raw = errors("raw")
        refined = errors("refined")
        gains = tuple(before - after for before, after in zip(raw, refined))
        for frame in candidates:
            if all(gain[frame] > 0 for gain in gains):
                ranked.append(
                    (
                        float(gains[0][frame]),
                        float(scores[frame]),
                        float(gains[1][frame]),
                        float(gains[2][frame]),
                        path,
                        int(frame),
                    )
                )
    if not ranked:
        raise RuntimeError("no s06 frame meets the structural and improvement criteria")
    best = max(ranked, key=lambda row: row[:4])
    return best[4], best[5]


def qualitative_figure(record, destination, frame_index=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as path_effects

    methods = ("raw", "structured_init", "refined")
    params = json.loads((ROOT / "work/study/tuning/parameters.json").read_text())
    motion = MotionConfig(**params.get("structured_init", params.get("stabilized", {})))
    outputs = {
        method: [
            refine(
                record,
                side,
                motion,
                method,
                ROOT / "work/study/models/policy.json" if method == "refined" else None,
            )
            for side in (0, 1)
        ]
        for method in methods
    }
    image_path = Path(record.image_paths[0])
    with Image.open(image_path) as image:
        width, height = image.size
    structural_scores = structural_frame_scores(record, width, height)
    candidates = np.flatnonzero(np.isfinite(structural_scores))
    if len(candidates) < 30:
        raise RuntimeError(f"{record.key}: too few structurally qualified frames")

    def projected_error(method, side):
        joints = outputs[method][side]["joints"][:, 1:]
        target = record.gt[:, side, 1:]
        prediction_uv = (record.intrinsics @ joints.transpose(0, 2, 1)).transpose(0, 2, 1)
        target_uv = (record.intrinsics @ target.transpose(0, 2, 1)).transpose(0, 2, 1)
        prediction_uv = prediction_uv[:, :, :2] / joints[:, :, 2:3]
        target_uv = target_uv[:, :, :2] / target[:, :, 2:3]
        return np.linalg.norm(prediction_uv - target_uv, axis=-1).mean(axis=1)

    if frame_index is None:
        pixel_gain = np.mean(
            [
                projected_error("raw", side) - projected_error("refined", side)
                for side in (0, 1)
            ],
            axis=0,
        )
        frame = int(candidates[np.argmax(pixel_gain[candidates])])
    else:
        frame = int(frame_index)
        if frame not in candidates:
            raise ValueError(f"{record.key}: requested frame does not pass structural screening")
    raw_pixel_error = float(
        np.mean([projected_error("raw", side)[frame] for side in (0, 1)])
    )
    refined_pixel_error = float(
        np.mean([projected_error("refined", side)[frame] for side in (0, 1)])
    )
    raw_camera_error = float(
        np.mean(
            [
                np.linalg.norm(outputs["raw"][side]["joints"][frame] - record.gt[frame, side], axis=-1).mean()
                for side in (0, 1)
            ]
        )
        * 1000
    )
    refined_camera_error = float(
        np.mean(
            [
                np.linalg.norm(outputs["refined"][side]["joints"][frame] - record.gt[frame, side], axis=-1).mean()
                for side in (0, 1)
            ]
        )
        * 1000
    )

    image_path = Path(record.image_paths[frame])
    image = np.asarray(Image.open(image_path).convert("RGB"))
    K = record.intrinsics
    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (0, 5),
        (5, 6),
        (6, 7),
        (7, 8),
        (0, 9),
        (9, 10),
        (10, 11),
        (11, 12),
        (0, 13),
        (13, 14),
        (14, 15),
        (15, 16),
        (0, 17),
        (17, 18),
        (18, 19),
        (19, 20),
    )
    panel_methods = ("raw", "structured_init", "refined", "ground_truth")
    colors = ("#f28e2b", "#4e79a7")
    figure_data = {}
    for method in panel_methods:
        figure_data[method] = [
            record.gt[frame, side]
            if method == "ground_truth"
            else record.raw[frame, side]
            if method == "raw"
            else outputs[method][side]["joints"][frame]
            for side in (0, 1)
        ]
    all_points = np.concatenate(
        [j[np.isfinite(j).all(-1)] for hands in figure_data.values() for j in hands]
    )
    projected_truth = []
    for side in (0, 1):
        joints = record.gt[frame, side]
        uv = (K @ joints.T).T
        uv = uv[:, :2] / joints[:, 2:3]
        projected_truth.append(uv[np.isfinite(uv).all(axis=1)])
    projected_truth = np.concatenate(projected_truth)
    crop_margin = 0.07 * min(width, height)
    crop_low = np.maximum(projected_truth.min(axis=0) - crop_margin, [0, 0])
    crop_high = np.minimum(projected_truth.max(axis=0) + crop_margin, [width, height])
    center = (all_points.min(axis=0) + all_points.max(axis=0)) / 2
    radius = max(float((all_points.max(axis=0) - all_points.min(axis=0)).max()) / 2, 0.08)
    fig = plt.figure(figsize=(18, 8), constrained_layout=True)
    for col, method in enumerate(panel_methods):
        ax_image = fig.add_subplot(2, 4, col + 1)
        ax_3d = fig.add_subplot(2, 4, 4 + col + 1, projection="3d")
        ax_image.imshow(image)
        title = {
            "raw": f"Raw WiLoR\n2D: {raw_pixel_error:.1f} px | 3D: {raw_camera_error:.1f} mm",
            "structured_init": "Structured MANO initializer",
            "refined": f"Complete refinement\n2D: {refined_pixel_error:.1f} px | 3D: {refined_camera_error:.1f} mm",
            "ground_truth": "ARCTIC ground truth",
        }[method]
        ax_image.set_title(title)
        for side in (0, 1):
            color = colors[side]
            joints = figure_data[method][side]
            target = record.gt[frame, side]
            z = joints[:, 2]
            uv = (K @ joints.T).T
            uv = uv[:, :2] / np.where(z[:, None] > 1e-6, z[:, None], np.nan)
            tz = target[:, 2]
            target_uv = (K @ target.T).T
            target_uv = target_uv[:, :2] / np.where(tz[:, None] > 1e-6, tz[:, None], np.nan)
            for a, b in edges:
                if np.isfinite(uv[[a, b]]).all():
                    ax_image.plot(uv[[a, b], 0], uv[[a, b], 1], color=color, lw=1.5)
                if method != "ground_truth" and np.isfinite(target_uv[[a, b]]).all():
                    ax_image.plot(
                        target_uv[[a, b], 0],
                        target_uv[[a, b], 1],
                        color="white",
                        lw=1.1,
                        ls=":",
                        alpha=0.95,
                        path_effects=[
                            path_effects.Stroke(linewidth=2.4, foreground="black"),
                            path_effects.Normal(),
                        ],
                    )
            ax_image.scatter(uv[:, 0], uv[:, 1], s=8, color=color)
            if method != "ground_truth":
                ax_image.scatter(
                    target_uv[:, 0],
                    target_uv[:, 1],
                    s=12,
                    facecolors="white",
                    edgecolors="black",
                    linewidths=0.45,
                    zorder=5,
                )
            ax_3d.plot(joints[:, 0], joints[:, 1], joints[:, 2], ".", color=color)
            for a, b in edges:
                ax_3d.plot(joints[[a, b], 0], joints[[a, b], 1], joints[[a, b], 2], color=color)
                if method != "ground_truth":
                    ax_3d.plot(
                        target[[a, b], 0],
                        target[[a, b], 1],
                        target[[a, b], 2],
                        color="0.45",
                        lw=0.8,
                        ls=":",
                    )
            if method in ("raw", "refined"):
                for joint in range(21):
                    ax_3d.plot(
                        [joints[joint, 0], target[joint, 0]],
                        [joints[joint, 1], target[joint, 1]],
                        [joints[joint, 2], target[joint, 2]],
                        color="#d62728",
                        lw=0.7,
                        alpha=0.55,
                    )
        ax_image.axis("off")
        ax_image.set_xlim(crop_low[0], crop_high[0])
        ax_image.set_ylim(crop_high[1], crop_low[1])
        ticks = np.linspace(center - radius, center + radius, 2)
        ax_3d.set_xticks(ticks[:, 0], labels=[f"{value:.2f}" for value in ticks[:, 0]])
        ax_3d.set_yticks([center[1]], labels=[f"{center[1]:.2f}"])
        ax_3d.set_zticks(ticks[:, 2], labels=[f"{value:.2f}" for value in ticks[:, 2]])
        ax_3d.tick_params(axis="both", which="major", labelsize=6, pad=1)
        ax_3d.set_xlabel("x (m)", labelpad=1, fontsize=8)
        ax_3d.set_ylabel("y (m)", labelpad=1, fontsize=8)
        ax_3d.set_zlabel("z (m)", labelpad=1, fontsize=8)
        ax_3d.view_init(elev=12, azim=-80)
        ax_3d.set_xlim(center[0] - radius, center[0] + radius)
        ax_3d.set_ylim(center[1] - radius, center[1] + radius)
        ax_3d.set_zlim(center[2] - radius, center[2] + radius)
        ax_3d.set_box_aspect((1, 1, 1))
    fig.suptitle(
        f"{record.key}, frame {int(record.frame_indices[frame])}"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "work/seqs").glob("s*/*.npz"))
    if len(files) != 301:
        raise RuntimeError(f"expected 301 cached recordings, found {len(files)}")
    coverage = dataset_coverage(files)
    init_angle, refined_angle, delta = seed42_root_angles()
    from hand_motion._core.config import Config

    record_path, frame_index = select_qualitative_example(files)
    record = load_recording(record_path, Config())
    frame = qualitative_figure(
        record,
        ROOT / "docs/report_figures/qualitative_comparison.png",
        frame_index,
    )
    root_summary = pd.DataFrame(
        [
            {"method": "structured_init", "root_orientation_deg": init_angle},
            {"method": "refined", "root_orientation_deg": refined_angle},
        ]
    )
    root_summary.to_csv(OUT / "root_angle_macro.csv", index=False)
    print("Dataset coverage:")
    print(coverage.to_string(index=False))
    print(
        f"Seed-42 root angle: initializer={init_angle:.6f}, refined={refined_angle:.6f}, delta={delta:.6f}"
    )
    print(
        f"Qualitative figure: {record.key}, frame {int(record.frame_indices[frame])} -> "
        "docs/report_figures/qualitative_comparison.png"
    )


if __name__ == "__main__":
    main()
