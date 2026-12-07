"""Compare ARCTIC camera motion with optional phone tracker JSON files."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from hand_motion._core.demo.camera_track import load_camera_track
from hand_motion._core.evaluation.world_frame import camera_motion_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequences", type=Path, default=Path("work/seqs"))
    parser.add_argument("--tracker", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=Path("work/world_frame"))
    args = parser.parse_args()
    rows = []
    for path in sorted(args.sequences.glob("s*/*.npz")):
        with np.load(path, allow_pickle=False) as pair:
            if "cam_R" not in pair or "cam_T" not in pair:
                continue
            stats = camera_motion_stats(pair["cam_R"], pair["cam_T"], pair.get("timestamps"))
        rows.append({"source": "ARCTIC", "subject": path.parent.name,
                     "recording": path.stem, **stats})
    for path in args.tracker:
        track = load_camera_track(path)
        rotations = Rotation.from_quat(track.quat_xyzw).as_matrix() @ np.diag([1., -1., -1.])
        stats = camera_motion_stats(rotations, track.position, track.times, extrinsics=False)
        rows.append({"source": "phone tracker", "subject": track.device,
                     "recording": path.stem, **stats})
    args.output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    if table.empty:
        raise SystemExit("No paired cam_R/cam_T files found")
    table.to_csv(args.output / "camera_motion_stats.csv", index=False)
    summary = table.groupby("source").agg({c: ["median", "max"] for c in table.columns if c.endswith(("deg_s", "m_s"))})
    summary.to_csv(args.output / "camera_motion_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for source, group in table.groupby("source"):
        axes[0].hist(group["rotation_rate_p95_deg_s"], alpha=.6, label=source)
        axes[1].hist(group["translation_speed_p95_m_s"], alpha=.6, label=source)
    axes[0].set(xlabel="Rotation rate p95 (deg/s)", ylabel="Recordings")
    axes[1].set(xlabel="Translation speed p95 (m/s)", ylabel="Recordings")
    for axis in axes:
        axis.legend()
    fig.tight_layout()
    fig.savefig(args.output / "camera_motion_histogram.png", dpi=180)


if __name__ == "__main__":
    main()
