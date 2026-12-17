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
from scipy.spatial.transform import Rotation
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


def qualitative_figure(record, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
    raw_roots = []
    gt_roots = []
    for side in (0, 1):
        mirror = np.diag([-1.0, 1.0, 1.0]) if side == 0 else np.eye(3)
        local = Rotation.from_rotvec(record.pose[:, side, 0]).as_matrix()
        raw_roots.append(
            mirror @ (record.crop_rotations[:, side] @ mirror @ local @ mirror) @ mirror
        )
        gt = record.rotations @ record.gt_root_rotations[:, side]
        gt_roots.append(mirror @ gt @ mirror)
    raw_roots = np.stack(raw_roots, axis=1)
    gt_roots = np.stack(gt_roots, axis=1)
    valid = np.isfinite(record.raw).all(axis=(2, 3)) & (record.raw[:, :, 0, 2] > 0)
    valid &= np.isfinite(record.gt).all(axis=(2, 3))
    valid &= np.isfinite(gt_roots).all(axis=(2, 3))

    def angle_error(a, b):
        relative = np.swapaxes(b, -1, -2) @ a
        cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
        return np.degrees(np.arccos(cosine))

    refined_roots = np.stack([outputs["refined"][s]["rotations"][:, 0] for s in (0, 1)], axis=1)
    raw_error = angle_error(raw_roots, gt_roots)
    refined_error = angle_error(refined_roots, gt_roots)
    score = (raw_error - refined_error).mean(axis=1)
    frame = int(np.argmax(np.where(valid.all(axis=1), score, -np.inf)))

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
    center = (all_points.min(axis=0) + all_points.max(axis=0)) / 2
    radius = max(float((all_points.max(axis=0) - all_points.min(axis=0)).max()) / 2, 0.08)
    fig = plt.figure(figsize=(16, 8), constrained_layout=True)
    for col, method in enumerate(panel_methods):
        ax_image = fig.add_subplot(2, 4, col + 1)
        ax_3d = fig.add_subplot(2, 4, 4 + col + 1, projection="3d")
        ax_image.imshow(image)
        ax_image.set_title(
            {
                "raw": "Raw WiLoR",
                "structured_init": "Structured MANO initializer",
                "refined": "Complete refinement",
                "ground_truth": "ARCTIC ground truth",
            }[method]
        )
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
                        lw=0.8,
                        ls=":",
                        alpha=0.8,
                    )
            ax_image.scatter(uv[:, 0], uv[:, 1], s=8, color=color)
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
        ax_image.axis("off")
        ax_3d.set_xlabel("x (m)")
        ax_3d.set_ylabel("y (m)")
        ax_3d.set_zlabel("z (m)")
        ax_3d.view_init(elev=12, azim=-80)
        ax_3d.set_xlim(center[0] - radius, center[0] + radius)
        ax_3d.set_ylim(center[1] - radius, center[1] + radius)
        ax_3d.set_zlim(center[2] - radius, center[2] + radius)
        ax_3d.set_box_aspect((1, 1, 1))
    fig.suptitle(
        f"{record.key}, frame {int(record.frame_indices[frame])} — solid: method, dotted white/grey: ground truth; "
        "left orange, right blue"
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

    record = load_recording(ROOT / "work/seqs/s06/espressomachine_use_01.npz", Config())
    frame = qualitative_figure(record, ROOT / "docs/report_figures/qualitative_comparison.png")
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
        f"Qualitative figure: frame {int(record.frame_indices[frame])} -> docs/report_figures/qualitative_comparison.png"
    )


if __name__ == "__main__":
    main()
