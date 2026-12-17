"""Supplemental report experiments, isolated from the frozen primary study.

All outputs are isolated in work/report_additions/ and do not replace the frozen
primary study. Examples:
  .venv/bin/python scripts/analysis/supplemental_analyses.py --mode seeds --seeds 43 44
  .venv/bin/python scripts/analysis/supplemental_analyses.py --mode strict-guard
  .venv/bin/python scripts/analysis/supplemental_analyses.py --mode depth-control
  .venv/bin/python scripts/analysis/supplemental_analyses.py --mode runtime
"""

import argparse
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from hand_motion._core.config import Config, MotionConfig, NeuralConfig
from hand_motion._core.data import load_recordings
from hand_motion._core.evaluation.evaluate import summarize_outputs
from hand_motion._core.evaluation.metrics import motion_metrics
from hand_motion._core.refinement.motion import refine
from hand_motion._core.refinement.neural import device as neural_device
from hand_motion._core.refinement.neural import train

ROOT = Path("work/report_additions")


def read(path):
    return json.loads(Path(path).read_text())


def fold_groups(records, folder):
    roles = read(folder / "splits.json")
    return {
        role: [replace(r, split=role) for r in records if roles.get(r.key) == role]
        for role in ("train", "val", "test")
    }


def configs_for(path):
    params = read(path)
    motion = MotionConfig(**params.get("structured_init", params.get("stabilized", {})))
    return motion


def compatible_training(saved, expected):
    actual = saved["neural_config"]
    desired = expected.__dict__
    if actual == desired:
        return True
    # Earlier extension runs used the same stopping rule with a 100-epoch cap.
    return {k: v for k, v in actual.items() if k != "epochs"} == {
        k: v for k, v in desired.items() if k != "epochs"
    } and actual.get("epochs") == 100


def eval_run(records, motion, root, methods, checkpoint):
    root.mkdir(parents=True, exist_ok=True)
    configs = {name: motion for name in methods}
    checkpoints = {name: checkpoint for name in methods if name != "structured_init"}
    summarize_outputs(records, configs, root / "eval", methods, checkpoints)
    return pd.read_csv(root / "eval/subjects.csv")


def train_seeds(records, seeds):
    outputs = []
    for fold_id in range(1, 4):
        folder = Path(f"work/cross_subject/fold_{fold_id}")
        groups = fold_groups(records, folder)
        motion = configs_for(folder / "tuning/parameters.json")
        for seed in seeds:
            root = ROOT / "seeds" / f"fold_{fold_id}" / f"seed_{seed}"
            root.mkdir(parents=True, exist_ok=True)
            for objective in ("orientation", "wrist"):
                base = read(folder / f"models/{objective}/selection.json")
                network = replace(
                    NeuralConfig(**base["neural_config"]),
                    seed=seed,
                )
                stage = root / objective
                if (stage / "selection.json").exists():
                    selected = read(stage / "selection.json")
                    if not compatible_training(selected, network):
                        raise ValueError(
                            f"existing supplemental fit has different settings: {stage}"
                        )
                else:
                    train(groups["train"], groups["val"], motion, network, stage)
            policy = root / "policy.json"
            policy.write_text(json.dumps({"supplemental": True, "seed": seed}) + "\n")
            metrics = eval_run(
                groups["test"],
                motion,
                root,
                ("structured_init", "orientation_refined", "refined"),
                policy,
            )
            metrics = metrics[metrics.subset == "detected"].copy()
            metrics["fold"] = fold_id
            metrics["seed"] = seed
            selections = {
                stage: {
                    "epoch": read(root / f"{stage}/selection.json")["epoch"],
                    "initialization_selected": read(root / f"{stage}/selection.json")[
                        "initialization_selected"
                    ],
                }
                for stage in ("orientation", "wrist")
            }
            (root / "metadata.json").write_text(
                json.dumps(
                    {
                        "fold": fold_id,
                        "seed": seed,
                        "train_subjects": sorted({r.subject for r in groups["train"]}),
                        "validation_subjects": sorted({r.subject for r in groups["val"]}),
                        "test_subjects": sorted({r.subject for r in groups["test"]}),
                        "selection": selections,
                    },
                    indent=2,
                )
                + "\n"
            )
            outputs.append(metrics)
            pd.concat(outputs, ignore_index=True).to_csv(ROOT / "seeds/summary.csv", index=False)
            print(f"Saved fold {fold_id}, seed {seed}", flush=True)


def strict_guard(records):
    outputs = []
    for fold_id in range(1, 4):
        folder = Path(f"work/cross_subject/fold_{fold_id}")
        groups = fold_groups(records, folder)
        motion = configs_for(folder / "tuning/parameters.json")
        root = ROOT / "strict_guard" / f"fold_{fold_id}"
        root.mkdir(parents=True, exist_ok=True)
        (root / "orientation").mkdir(exist_ok=True)
        shutil.copy2(folder / "models/orientation/best.pt", root / "orientation/best.pt")
        old = read(folder / "models/orientation/selection.json")
        (root / "orientation/selection.json").write_text(json.dumps(old, indent=2) + "\n")
        base = read(folder / "models/wrist/selection.json")
        network = replace(
            NeuralConfig(**base["neural_config"]),
            objective="wrist",
            wrist_speed_tolerance=0.02,
        )
        stage = root / "wrist"
        if (stage / "selection.json").exists():
            selected = read(stage / "selection.json")
            if not compatible_training(selected, network):
                raise ValueError(f"existing supplemental fit has different settings: {stage}")
        else:
            train(groups["train"], groups["val"], motion, network, stage)
        policy = root / "policy.json"
        policy.write_text(json.dumps({"supplemental": True, "wrist_speed_tolerance": 0.02}) + "\n")
        metrics = eval_run(
            groups["test"],
            motion,
            root,
            ("structured_init", "wrist_refined", "refined"),
            policy,
        )
        metrics = metrics[metrics.subset == "detected"].copy()
        metrics["fold"] = fold_id
        selected = read(stage / "selection.json")
        metrics["selected_epoch"] = selected["epoch"]
        metrics["initialization_selected"] = selected["initialization_selected"]
        outputs.append(metrics)
        pd.concat(outputs, ignore_index=True).to_csv(ROOT / "strict_guard/summary.csv", index=False)
        print(f"Saved strict-guard fold {fold_id}", flush=True)


def depth_control(records):
    """Fit per-side median log-depth offsets on train subjects and score on s06."""
    import numpy as np

    params = read("work/study/tuning/parameters.json")
    motion = MotionConfig(**params.get("structured_init", params.get("stabilized", {})))
    training_subjects = ("s01", "s02", "s04", "s07", "s08", "s09", "s10")
    log_ratios, counts = [[], []], [0, 0]
    for record in records:
        if record.subject not in training_subjects:
            continue
        for side in range(2):
            base = refine(record, side, motion, "structured_init")
            predicted, truth = base["joints"][:, 0, 2], record.gt[:, side, 0, 2]
            keep = base["available"] & base["valid"] & np.isfinite(truth)
            keep &= (predicted > 0) & (truth > 0)
            if keep.any():
                log_ratios[side].append(float(np.median(np.log(truth[keep] / predicted[keep]))))
                counts[side] += 1
    offsets = np.asarray([np.median(values) for values in log_ratios])
    scales = np.exp(offsets)
    rows = []
    policy = Path("work/study/models/policy.json")
    for record in records:
        if record.subject != "s06":
            continue
        for side, label in enumerate(("left", "right")):
            base = refine(record, side, motion, "structured_init")
            learned = refine(record, side, motion, "wrist_refined", policy)
            target = record.gt[:, side]
            mask = base["available"] & base["valid"] & np.isfinite(target).all((1, 2))
            joints = base["joints"].copy()
            wrist = joints[:, 0].copy()
            z = wrist[:, 2]
            z_new = z * scales[side]
            wrist_new = np.column_stack((wrist[:, :2] / z[:, None] * z_new[:, None], z_new))
            corrected = joints - joints[:, :1] + wrist_new[:, None]
            for name, prediction in (
                ("structured_init", base["joints"]),
                ("depth_offset", corrected),
                ("wrist_refined", learned["joints"]),
            ):
                row = motion_metrics(prediction, target, mask, record.rotations)
                rows.append({"recording": record.key, "side": label, "method": name, **row})
    frame = pd.DataFrame(rows)
    columns = [
        "wrist_mm",
        "depth_mm",
        "depth_bias_mm",
        "wrist_velocity",
        "wrist_acceleration",
        "wrist_speed_ratio",
        "wrist_lag_frames",
    ]
    summary = frame.groupby("method")[columns].mean().reset_index()
    output = ROOT / "depth_offset"
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "summary.csv", index=False)
    frame.to_csv(output / "recordings.csv", index=False)
    (output / "fit.json").write_text(
        json.dumps(
            {
                "log_depth_offset_per_side": offsets.tolist(),
                "scale_per_side": scales.tolist(),
                "training_recording_counts_per_side": counts,
                "training_subjects": training_subjects,
                "test_subject": "s06",
                "fit": "median of per-recording median log(GT depth / structured initializer depth), per side",
                "application": "ray-preserving multiplicative shift of wrist translation",
            },
            indent=2,
        )
        + "\n"
    )
    print(summary.to_string(index=False), flush=True)


def runtime(records):
    params = read("work/study/tuning/parameters.json")
    motion = MotionConfig(**params.get("structured_init", params.get("stabilized", {})))
    record = next(r for r in records if r.key == "s06/espressomachine_use_01")
    methods = ("structured_init", "orientation_refined", "wrist_refined", "refined")
    policy = Path("work/study/models/policy.json")
    result = {}
    for method in methods:
        checkpoint = None if method == "structured_init" else policy
        active_device = torch.device("cpu") if method == "structured_init" else neural_device()

        def sync(active_device=active_device):
            if active_device.type == "cuda":
                torch.cuda.synchronize(active_device)

        refine(record, 0, motion, method, checkpoint)
        refine(record, 1, motion, method, checkpoint)
        sync()
        timings = []
        for _ in range(3):
            sync()
            start = time.perf_counter()
            for side in (0, 1):
                refine(record, side, motion, method, checkpoint)
            sync()  # CUDA work is asynchronous; include it in elapsed time.
            timings.append(time.perf_counter() - start)
        median = sorted(timings)[1]
        duration = float(record.timestamps[-1] - record.timestamps[0] + 1 / 30)
        result[method] = {
            "device": (
                f"{active_device} ({torch.cuda.get_device_name(active_device)})"
                if active_device.type == "cuda"
                else "cpu"
            ),
            "median_seconds": median,
            "video_seconds": duration,
            "seconds_per_video_second": median / duration,
            "realtime_fps": len(record.timestamps) / median,
        }
    output = ROOT / "refinement_runtime.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "device_selection": "CPU for structured baseline; automatic PyTorch device for learned stages",
                "cuda_available": torch.cuda.is_available(),
                "recording": record.key,
                "frames": len(record.timestamps),
                "hands": 2,
                "repeat_count": 3,
                "timing": result,
                "scope": "refinement only; WiLoR inference, decoding and video I/O excluded",
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("seeds", "strict-guard", "depth-control", "runtime"), required=True
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[43, 44])
    args = parser.parse_args()
    records = load_recordings("work/seqs", cfg=Config())
    if args.mode == "seeds":
        train_seeds(records, args.seeds)
    elif args.mode == "strict-guard":
        strict_guard(records)
    elif args.mode == "depth-control":
        depth_control(records)
    else:
        runtime(records)


if __name__ == "__main__":
    main()
