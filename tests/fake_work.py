"""Writes a tiny fake work/ directory in the exact format scripts/01 produces, so the downstream scripts
(02 tune, 03 train, 04 evaluate, 05 visualise) can be smoke-tested without ARCTIC, WiLoR or a GPU."""
import json
from pathlib import Path

import numpy as np

from conftest import synthetic_sample

K = np.array([[724.4, 0, 399.4], [0, 724.3, 294.9], [0, 0, 1.0]])
LAYOUT = {"s01": "train", "s02": "train", "s09": "val", "s05": "test"}


def write_fake_work(work_dir, seqs_per_subject=3, T=260):
    work_dir = Path(work_dir)
    splits = {}
    for si, (subj, split) in enumerate(LAYOUT.items()):
        for k in range(seqs_per_subject):
            name = f"task{k}_use_01"
            arrays = {"K": K, "cam_R": np.tile(np.eye(3), (T, 1, 1)), "cam_T": np.zeros((T, 3))}
            for hi, side in enumerate(("left", "right")):
                s = synthetic_sample(T=T, seed=100 * si + 10 * k + hi, subject=subj, seq=name, side=side,
                                     outliers=((60 + 5 * k, 64 + 5 * k),), gaps=((120, 128),), far_gap=(200, 240))
                P3, G3 = s.P.reshape(T, 21, 3), s.G.reshape(T, 21, 3)
                box = np.tile([300.0, 200.0, 380.0, 280.0], (T, 1))
                box[~s.valid] = np.nan
                arrays.update({
                    f"{side}_pred_cam": P3, f"{side}_gt_cam": G3, f"{side}_valid": s.valid, f"{side}_box": box,
                    f"{side}_conf": np.where(s.valid, 0.9, np.nan), f"{side}_crop_angle": np.where(s.valid, 6.0, np.nan),
                    f"{side}_n_cands": s.valid.astype(float)})
            meta = dict(subject=subj, seq=name, split=split, n=T, pipeline_hash="fake", warnings=[])
            p = work_dir / "seqs" / subj / f"{name}.npz"
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, meta=json.dumps(meta), **arrays)
            splits[f"{subj}/{name}"] = split
    (work_dir / "splits.json").write_text(json.dumps(splits))
    return work_dir
