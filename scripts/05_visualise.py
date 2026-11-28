"""3D viewer (HTML) and 2D overlay video (H.264) comparing GT with chosen methods for one sequence.
  python scripts/05_visualise.py --seq s09/box_use_01 --methods raw kalman_rts --models work/models/transformer_*.pt
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from fyp_humanoid.config import Config
from fyp_humanoid.constants import SIDES
from fyp_humanoid.data import load_sequence, make_sample
from fyp_humanoid.ladder import load_baseline_params, make_methods
from fyp_humanoid.train import load_checkpoint
from fyp_humanoid.viz import export_overlay_video, visualize


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True, help="subject/sequence, e.g. s09/box_use_01")
    ap.add_argument("--methods", nargs="*", default=["raw", "kalman_rts"]); ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--no-video", action="store_true"); ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--work-dir", type=Path); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    cfg = Config(**({"work_dir": a.work_dir} if a.work_dir else {}))
    subj, seq = a.seq.split("/")
    d = load_sequence(cfg.seq_dir / subj / f"{seq}.npz")
    n = len(d["left_valid"])

    models = {Path(p).stem: load_checkpoint(p, a.device)[:2] for p in a.models}
    methods = make_methods(load_baseline_params(cfg.work_dir / "baselines.json"), models, a.device)
    wanted = [m for m in a.methods if m in methods] + list(models)
    sources = {"GT": {s: d[f"{s}_gt_cam"] for s in SIDES}}
    for name in wanted:
        sources[name] = {}
        for s in SIDES:
            sample = make_sample(d, s)
            sources[name][s] = (methods[name](sample).reshape(n, 21, 3) if sample is not None
                                else np.full((n, 21, 3), np.nan))

    out = cfg.result_dir / "viz"
    out.mkdir(parents=True, exist_ok=True)
    visualize(sources, "camera", stride=a.stride, title=a.seq).write_html(out / f"{subj}_{seq}.html")
    print(f"wrote {out / f'{subj}_{seq}.html'}")
    if not a.no_video:
        frames = sorted((cfg.data_root / "cropped_images" / subj / seq / "0").glob("*.jpg"))[:n]
        print("wrote", export_overlay_video(frames, sources, d["K"], out / f"{subj}_{seq}.mp4"))


if __name__ == "__main__":
    main()
