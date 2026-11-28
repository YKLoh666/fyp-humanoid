"""Dataset builder: for every selected ARCTIC ego sequence, run WiLoR (cached), build camera/world-frame
trajectories and GT, and write one .npz (see README for the keys). Resumable and shardable."""
import json
import time

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .arctic.discovery import discover_sequences, freeze_splits, select_sequences
from .arctic.gt import build_mano_layers, gt_world_joints
from .constants import SIDES
from .diagnostics import side_stats
from .extract import extract_arrays
from .geometry import cam_to_world, scaled_intrinsics, world_to_cam
from .utils import atomic_write_text, cached
from .wilor_infer import LazyPipe, get_device, infer_frame, iter_frames, run_wilor_seq


# ------------------------------------------------------------------ paths / status
def out_path(cfg, seq):
    return cfg.seq_dir / seq.subject / f"{seq.name}.npz"


def det_cache_path(cfg, seq):
    return cfg.det_dir / seq.subject / f"{seq.name}_conf{cfg.hand_conf}_{cfg.wilor_dtype}.pkl"


def det_meta(cfg, seq, n):
    return dict(img_dir=str(seq.img_dir), n=n, hand_conf=cfg.hand_conf, dtype=cfg.wilor_dtype)


def is_done(cfg, seq):
    p = out_path(cfg, seq)
    if not p.exists():
        return False
    try:
        with np.load(p, allow_pickle=False) as z:
            return json.loads(str(z["meta"]))["pipeline_hash"] == cfg.pipeline_hash()
    except Exception:
        return False


# ------------------------------------------------------------------ one sequence
def process_sequence(cfg, seq, lazy_pipe, layers, means, pbar=None):
    t = {"start": time.perf_counter()}
    ego = np.load(seq.ego_p, allow_pickle=True).item()
    gt = np.load(seq.mano_p, allow_pickle=True).item()
    K = scaled_intrinsics(ego, cfg.ego_scale)
    n_gt, n_ego = len(gt["right"]["rot"]), len(ego["R_k_cam_np"])
    n = min(seq.n_img, n_gt, n_ego)
    warn = [] if len({seq.n_img, n_gt, n_ego}) == 1 else [f"length mismatch img={seq.n_img} gt={n_gt} ego={n_ego}"]

    paths = sorted(seq.img_dir.glob("*.jpg"))[:n]
    dets = cached(det_cache_path(cfg, seq),
                  lambda: run_wilor_seq(lazy_pipe.get(), paths, cfg.hand_conf, cfg.prefetch, pbar),
                  det_meta(cfg, seq, n))
    t["infer"] = time.perf_counter()

    R = np.asarray(ego["R_k_cam_np"][:n], np.float64).reshape(n, 3, 3)
    T = np.asarray(ego["T_k_cam_np"][:n], np.float64).reshape(n, 3)
    pred = extract_arrays(dets, K, cfg.wilor_rescale, cfg.crop_alpha)
    t["extract"] = time.perf_counter()

    arrays, rows = {}, []
    for s in SIDES:
        gw = gt_world_joints(layers[s], gt[s], n)
        gc = world_to_cam(gw, R, T, cfg.extrinsics_mode)
        gc[~np.isfinite(gc).all(axis=(1, 2))] = np.nan
        arrays[f"{s}_gt_cam"] = gc
        arrays[f"{s}_gt_world"] = gw
        arrays[f"{s}_gt_pose_abs"] = (np.asarray(gt[s]["pose"])[:n].reshape(n, 45) + means[s]).reshape(n, 15, 3)
        arrays[f"{s}_gt_betas"] = np.asarray(gt[s]["shape"])
        arrays[f"{s}_pred_world"] = cam_to_world(pred[s]["joints_cam"], R, T, cfg.extrinsics_mode)
        arrays[f"{s}_valid"] = np.isfinite(pred[s]["joints_cam"][:, 0, 0])
        for k, v in pred[s].items():
            arrays[f"{s}_{'pred_cam' if k == 'joints_cam' else k}"] = v
        rows.append(dict(subject=seq.subject, seq=seq.name, split=seq.split, side=s,
                         **side_stats(pred[s]["joints_cam"], gc)))
    arrays.update(cam_R=R, cam_T=T, K=K)
    t["gt"] = time.perf_counter()

    meta = dict(subject=seq.subject, seq=seq.name, split=seq.split, n=n, pipeline_hash=cfg.pipeline_hash(),
                config={k: str(v) for k, v in cfg.__dict__.items()}, warnings=warn)
    p = out_path(cfg, seq)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), **arrays)
    tmp.replace(p)
    t["save"] = time.perf_counter()
    ks = list(t)
    tqdm.write(f"[time] {seq.key} {n} fr: " + " ".join(f"{b}={t[b] - t[a]:.0f}s" for a, b in zip(ks, ks[1:])))
    return rows, warn


# ------------------------------------------------------------------ time estimate + full run
def benchmark_fps(lazy_pipe, seq, cfg, warmup=5):
    """Frames/s of detector + ViT (+ disk), timed on the middle of a sequence where hands are normally visible."""
    paths = sorted(seq.img_dir.glob("*.jpg"))
    a = len(paths) // 3
    paths = paths[a: a + cfg.bench_frames + warmup]
    pipe, t0, k = lazy_pipe.get(), None, 0
    sync = torch.cuda.synchronize if get_device().type == "cuda" else (lambda: None)
    for i, frame in enumerate(iter_frames(paths, cfg.prefetch)):
        if i == warmup:
            sync()
            t0 = time.perf_counter()
        infer_frame(pipe, frame, cfg.hand_conf)
        k += i >= warmup
    sync()
    return k / (time.perf_counter() - t0)


def run_all(cfg):
    seqs, problems = discover_sequences(cfg)
    for key, why in problems:
        print(f"[skip] {key}: {why}")
    if not seqs:
        print("No sequences found; check cfg.data_root and the subject lists.")
        return [], []
    freeze_splits(cfg, seqs)                       # freeze on everything discovered, before any cap or limit

    n_found = len(seqs)
    seqs = select_sequences(cfg, seqs)
    todo = [q for q in seqs if not is_done(cfg, q)]
    need_infer = [q for q in todo if not det_cache_path(cfg, q).exists()]
    frames_todo = sum(q.n_img for q in need_infer)

    summary = (pd.DataFrame([dict(split=q.split, subject=q.subject, frames=q.n_img) for q in seqs])
               .groupby(["split", "subject"]).agg(seqs=("frames", "size"), frames=("frames", "sum")))
    i, m = cfg.shard
    print(f"{n_found} sequences found locally -> {len(seqs)} selected "
          f"(cap {cfg.cap_per_subject}, max_seqs {cfg.max_seqs}, shard {i + 1}/{m}), "
          f"{sum(q.n_img for q in seqs):,} frames\n{summary}")
    print(f"to process: {len(todo)} sequences; WiLoR inference needed for {len(need_infer)} ({frames_todo:,} frames)")
    if not todo:
        print("Nothing to do.")
        return [], []

    lazy = LazyPipe(cfg.wilor_dtype)
    if need_infer:
        fps = benchmark_fps(lazy, need_infer[0], cfg)
        print(f"measured {fps:.1f} frames/s on {get_device()} -> estimated inference time {frames_todo / fps / 3600:.2f} h "
              f"(MANO GT and file writing add some on top)")

    layers, means = build_mano_layers(cfg.mano_dir)
    all_rows, failures = [], []
    try:
        with tqdm(total=frames_todo, desc="WiLoR frames", unit="fr", smoothing=0) as pbar:
            for seq in todo:
                pbar.set_postfix_str(f"{seq.key} ({len(failures)} failed)")
                try:
                    rows, warn = process_sequence(cfg, seq, lazy, layers, means, pbar)
                    all_rows += rows
                    for w in warn:
                        tqdm.write(f"[warn] {seq.key}: {w}")
                except Exception as e:                     # keep going; report at the end
                    failures.append((seq.key, repr(e)))
                    tqdm.write(f"[FAIL] {seq.key}: {e!r}")
    except KeyboardInterrupt:
        print("Interrupted. Finished sequences are saved; re-run to resume.")
    if failures:
        print(f"{len(failures)} failures:")
        for k, e in failures:
            print(f"  {k}: {e}")
    return all_rows, failures
