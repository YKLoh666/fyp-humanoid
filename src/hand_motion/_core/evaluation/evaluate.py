"""Ground-truth comparisons and evaluation tables."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from hand_motion._core.constants import SIDES
from hand_motion._core.data.visibility import occlusion_groups
from hand_motion._core.evaluation.metrics import motion_metrics, paired_intervals, summarize
from hand_motion._core.evaluation.report import format_summary
from hand_motion._core.refinement.motion import METHODS, refine


def evaluate(recordings, configs, methods=METHODS, checkpoints=None):
    rows = []
    coverage = []
    for recording in recordings:
        if not np.isfinite(recording.gt).any():
            raise ValueError(f"{recording.key}: evaluation requires GT; refinement does not")
        for side, label in enumerate(SIDES):
            outputs = {
                m: refine(recording, side, configs[m], m, (checkpoints or {}).get(m))
                for m in methods
            }
            available = np.isfinite(recording.raw[:, side]).all((1, 2)) & (
                recording.raw[:, side, 0, 2] > 0
            )
            gt_valid = np.isfinite(recording.gt[:, side]).all((1, 2))
            common = (
                np.logical_and.reduce([o["valid"] for m, o in outputs.items() if m != "raw"])
                if any(m != "raw" for m in outputs)
                else available
            )
            for name, output in outputs.items():
                track_ok = available.sum() >= configs[name].min_detections
                valid = output["valid"]
                coverage.append(
                    {
                        "recording": recording.key,
                        "side": label,
                        "method": name,
                        "gt_frames": int(gt_valid.sum()),
                        "valid_outputs": int((valid & gt_valid).sum()),
                        "track_included": bool(track_ok),
                    }
                )
                if not track_ok:
                    continue
                subsets = {
                    "detected": available & common,
                    "gaps": common & ~available,
                    "common": common,
                }
                for group, mask in occlusion_groups(recording, side).items():
                    if group in (
                        "occluded_detected",
                        "clear_detected",
                        "occluded_missing",
                        "clear_missing",
                    ):
                        subsets[group] = common & mask[:, 1:].any(-1)
                for subset, mask in subsets.items():
                    if name == "raw" and subset not in (
                        "detected",
                        "occluded_detected",
                        "clear_detected",
                    ):
                        continue
                    mask = mask & gt_valid & valid
                    gt_root = None
                    if recording.gt_root_rotations is not None and recording.rotations is not None:
                        gt_root = recording.rotations @ recording.gt_root_rotations[:, side]
                        if side == 0:
                            mirror = np.diag([-1.0, 1.0, 1.0])
                            gt_root = mirror @ gt_root @ mirror
                    predicted_root = (
                        output["rotations"][:, 0]
                        if output.get("rotations") is not None
                        else None
                    )
                    row = motion_metrics(
                        output["joints"], recording.gt[:, side], mask, recording.rotations,
                        predicted_root, gt_root,
                    )
                    rows.append(
                        dict(
                            recording=recording.key,
                            subject=recording.subject,
                            object=recording.name.split("_")[0],
                            side=label,
                            method=name,
                            subset=subset,
                            frames=int(mask.sum()),
                            **row,
                        )
                    )
    return rows, coverage


def summarize_outputs(recordings, configs, destination, methods=METHODS, checkpoints=None):
    recordings = list(recordings)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rows, coverage = evaluate(
        tqdm(recordings, desc="Evaluate", unit="recording"), configs, methods, checkpoints
    )
    if not rows:
        raise ValueError("no eligible tracks")
    tracks, records, summary, subjects = summarize(rows)
    counts = pd.DataFrame(coverage)
    total = counts.groupby("method")[["gt_frames", "valid_outputs"]].sum()
    total["coverage_percent"] = 100 * total.valid_outputs / total.gt_frames.replace(0, np.nan)
    for name, table in [
        ("tracks", tracks),
        ("recordings", records),
        ("summary", summary),
        ("subjects", subjects),
        ("coverage", counts),
        ("coverage_summary", total),
    ]:
        table.to_csv(destination / f"{name}.csv", index=name == "coverage_summary")
    paired_intervals(records, "structured_init" if "structured_init" in methods else methods[0]).to_csv(
        destination / "paired.csv", index=False
    )
    (destination / "evaluation.json").write_text(
        json.dumps(
            {
                "split": sorted({r.split for r in recordings}),
                "recordings": [r.key for r in recordings],
                "configs": {m: asdict(configs[m]) for m in methods},
                "checkpoints": {
                    m: str(checkpoints[m]) for m in methods if m in (checkpoints or {})
                },
                "scope": "motion stabilization; wrist depth bias is measured, not assumed corrected",
                "test_exposure": "s06 informed exploratory development; subject-separated evaluation",
                "geometry": "direction/aperture are hand-geometry proxies, not direct pose accuracy",
            },
            indent=2,
        )
    )
    report = format_summary(summary, total, checkpoints)
    (destination / "summary.txt").write_text(report, encoding="utf-8")
    print(report)
    return summary
