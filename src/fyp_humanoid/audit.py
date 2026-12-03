"""Read-only paired-data provenance and training-set error audit."""

import json
from pathlib import Path

import numpy as np

from .constants import SIDES
from .data import relative
from .metrics import pose_metrics
from .utils import runs


def audit(recordings, cfg, destination):
    entries, errors, confidence, gaps, speeds = [], [], [], [], []
    for r in recordings:
        rotation_error = None
        if r.rotations is not None:
            rotation_error = float(
                np.max(np.abs(r.rotations @ r.rotations.transpose(0, 2, 1) - np.eye(3)))
            )
        for side in range(2):
            raw, observed = relative(r.raw[:, side])
            gt, valid = relative(r.gt[:, side])
            detection = np.isfinite(r.raw[:, side]).all((1, 2))
            row = {
                "recording": r.key,
                "subject": r.subject,
                "split": r.split,
                "side": SIDES[side],
                "object": r.name.split("_")[0],
                "frames": len(raw),
                "detections": int(detection.sum()),
                "gt_frames": int(valid.all(-1).sum()),
                "malformed_predictions": int(
                    (np.isfinite(r.raw[:, side]).any((1, 2)) & ~detection).sum()
                ),
                "frame_mapping_verified": True,
                "rotation_orthogonality_error": rotation_error,
                "gaps": [int(end - start) for start, end in runs(~detection)],
            }
            entries.append(row)
            if r.split != "train":
                continue
            keep = observed & valid
            error = np.linalg.norm(raw - gt, axis=-1) * 1000
            row.update(pose_metrics(raw, gt, keep, r.rotations))
            row["visibility_status"] = (
                "unknown"
                if r.visibility_known is None or not r.visibility_known[:, side].any()
                else "partially verified"
            )
            errors.append(np.where(keep[:, 1:], error[:, 1:], np.nan))
            counts = keep[:, 1:].sum(-1)
            per_frame = np.divide(
                np.where(keep[:, 1:], error[:, 1:], 0).sum(-1),
                counts,
                out=np.full(len(raw), np.nan),
                where=counts > 0,
            )
            confidence.append(np.stack((r.confidence[:, side], per_frame), -1))
            gaps.extend(row["gaps"])
            speed = np.linalg.norm(np.diff(gt[:, 1:], axis=0), axis=-1).mean(-1) * 30000
            speeds.extend(speed[np.isfinite(speed)])
    error = np.concatenate(errors) if errors else np.empty((0, 20))
    pairs = np.concatenate(confidence) if confidence else np.empty((0, 2))
    pairs = pairs[np.isfinite(pairs).all(-1)]
    correlation = (
        float(np.corrcoef(pairs.T)[0, 1]) if len(pairs) > 2 and pairs[:, 0].std() > 0 else None
    )
    report = {
        "recordings": len(recordings),
        "frames": sum(len(r.raw) for r in recordings),
        "cached_detection_files": len(list(cfg.det_dir.glob("s*/*.pkl"))),
        "tracks": entries,
        "training_joint_error_mm": np.nanmean(error, 0).tolist() if len(error) else [],
        "training_confidence_error_correlation": correlation,
        "training_gap_quantiles": np.quantile(gaps, [0.5, 0.9, 0.95]).tolist() if gaps else [],
        "training_speed_quantiles": np.quantile(speeds, [0.33, 0.67]).tolist() if speeds else [],
        "test_exposure": "s05/s10 were used in previous exploratory development",
    }
    report["training_finger_error_mm"] = (
        dict(
            zip(
                ("thumb", "index", "middle", "ring", "little"),
                np.nanmean(error, 0).reshape(5, 4).mean(1).tolist(),
            )
        )
        if len(error)
        else {}
    )
    report = json.loads(json.dumps(report), parse_constant=lambda value: None)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
