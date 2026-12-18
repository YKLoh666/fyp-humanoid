"""Regenerate the representative s06 wrist-speed trace used in Figure 4.7."""

from pathlib import Path
import json

import matplotlib
import numpy as np
import pandas as pd

from hand_motion._core.config import Config, MotionConfig
from hand_motion._core.data import load_recording
from hand_motion._core.refinement.motion import refine

ROOT = Path(__file__).resolve().parents[2]


def select_representative_recording():
    """Select the s06 recording whose bilateral ratios best match s06 means."""
    tracks = pd.read_csv(ROOT / "work/study/eval_test/tracks.csv")
    tracks = tracks[
        (tracks["subject"] == "s06")
        & (tracks["subset"] == "common")
        & tracks["method"].isin(("stabilized", "refined"))
    ]
    ratios = tracks.pivot(
        index=("recording", "side"), columns="method", values="wrist_speed_ratio"
    ).reset_index()
    candidates = []
    for recording, group in ratios.groupby("recording"):
        if len(group) != 2 or not np.isfinite(group[["stabilized", "refined"]]).all().all():
            continue
        initializer_ratio = float(group["stabilized"].mean())
        refined_ratios = group["refined"].to_numpy(dtype=float)
        refined_ratio = float(refined_ratios.mean())
        score = (
            abs(initializer_ratio - 0.940)
            + abs(refined_ratio - 0.882)
            + float(np.mean(np.abs(refined_ratios - 0.882)))
        )
        candidates.append((score, recording, initializer_ratio, refined_ratio))
    if not candidates:
        raise RuntimeError("no s06 recording has paired common-frame wrist-speed ratios")
    _, recording, initializer_ratio, refined_ratio = min(candidates)
    return ROOT / "work/seqs" / f"{recording}.npz", initializer_ratio, refined_ratio


def _mean_speed(joints, timestamps):
    speeds = []
    valid_sides = []
    intervals = np.diff(timestamps)
    times = (timestamps[1:] + timestamps[:-1]) / 2
    for side in (0, 1):
        wrist = joints[side][:, 0]
        valid = (
            np.isfinite(wrist[:-1]).all(axis=-1)
            & np.isfinite(wrist[1:]).all(axis=-1)
            & np.isfinite(intervals)
            & (intervals > 0)
        )
        speed = np.full(len(intervals), np.nan)
        speed[valid] = np.linalg.norm(np.diff(wrist, axis=0)[valid], axis=-1) / intervals[valid]
        speeds.append(speed)
        valid_sides.append(valid)
    return times, np.stack(speeds), np.stack(valid_sides)


def _mean_on_common_support(speed_by_side, common_support):
    values = np.where(common_support, speed_by_side, np.nan)
    counts = np.isfinite(values).sum(axis=0)
    mean_speed = np.nansum(values, axis=0) / np.maximum(counts, 1)
    mean_speed[counts == 0] = np.nan
    return mean_speed


def make_figure(destination=ROOT / "docs/report_figures/wrist_speed.png"):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path, initializer_ratio, refined_ratio = select_representative_recording()
    params = json.loads((ROOT / "work/study/tuning/parameters.json").read_text())
    motion = MotionConfig(**params.get("structured_init", params.get("stabilized", {})))
    record = load_recording(path, Config())
    outputs = {}
    for method in ("structured_init", "refined"):
        outputs[method] = [
            refine(
                record,
                side,
                motion,
                method,
                ROOT / "work/study/models/policy.json" if method == "refined" else None,
            )["joints"]
            for side in (0, 1)
        ]

    times, truth_speeds, truth_valid = _mean_speed(
        [record.gt[:, side] for side in (0, 1)], record.timestamps
    )
    _, initializer_speeds, initializer_valid = _mean_speed(
        outputs["structured_init"], record.timestamps
    )
    _, refined_speeds, refined_valid = _mean_speed(outputs["refined"], record.timestamps)
    common_support = truth_valid & initializer_valid & refined_valid
    truth_speed = _mean_on_common_support(truth_speeds, common_support)
    initializer_speed = _mean_on_common_support(initializer_speeds, common_support)
    refined_speed = _mean_on_common_support(refined_speeds, common_support)
    def speed_ratio(speed):
        valid = np.isfinite(truth_speed) & np.isfinite(speed) & (truth_speed >= 0.02)
        ratio = np.full_like(truth_speed, np.nan)
        ratio[valid] = speed[valid] / truth_speed[valid]
        return pd.Series(ratio).rolling(window=9, center=True, min_periods=5).median().to_numpy()

    initializer_ratio_trace = speed_ratio(initializer_speed)
    refined_ratio_trace = speed_ratio(refined_speed)

    fig, (ax_speed, ax_ratio) = plt.subplots(
        2,
        1,
        figsize=(12, 6.5),
        sharex=True,
        gridspec_kw={"height_ratios": (1.25, 1)},
        constrained_layout=True,
    )
    ax_speed.plot(times, truth_speed * 1000, color="0.2", lw=1.2, label="Ground truth")
    ax_speed.plot(
        times,
        initializer_speed * 1000,
        color="#4e79a7",
        lw=1.0,
        label="Structured initializer",
    )
    ax_speed.plot(
        times,
        refined_speed * 1000,
        color="#009e9a",
        lw=1.1,
        label="Complete refinement",
    )
    ax_speed.set_ylabel("Mean wrist speed (mm/s)")
    ax_speed.set_title("s06: Capsule-machine grasp")
    ax_speed.grid(axis="y", color="0.88")
    ax_speed.legend(frameon=False, ncol=3, loc="upper right")
    ax_ratio.plot(
        times,
        initializer_ratio_trace,
        color="#4e79a7",
        lw=1.1,
        label="Initializer / ground truth",
    )
    ax_ratio.plot(
        times,
        refined_ratio_trace,
        color="#009e9a",
        lw=1.4,
        label="Complete refinement / ground truth",
    )
    ax_ratio.axhline(1, color="0.2", lw=1, ls="--", label="Ground-truth match")
    ax_ratio.set_ylabel("Wrist speed / GT\n(9-frame median)")
    ax_ratio.set_xlabel("Time (s)")
    ax_ratio.set_ylim(0.4, 1.5)
    ax_ratio.grid(axis="y", color="0.88")
    ax_ratio.legend(frameon=False, loc="upper right")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180)
    plt.close(fig)
    print(
        f"{record.key}: initializer ratio {initializer_ratio:.3f}, "
        f"refined ratio {refined_ratio:.3f} -> {destination.relative_to(ROOT)}"
    )


if __name__ == "__main__":
    make_figure()
