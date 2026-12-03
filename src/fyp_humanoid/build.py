"""Dataset builder: paired frozen-WiLoR predictions and ARCTIC egocentric GT.

For every sequence we write ONE .npz that contains (see _SCHEMA):
  • Clean GT joints (world + cam), GT wrist 6-DoF pose, MANO params
  • WiLoR tracker predictions (world + cam), pred wrist 6-DoF pose
  • Mined visibility masks M_t ∈ {0,1}^{21} and their source decomposition
  • Camera (K, R, T), image size, FPS, view type
  • Canonical MANO bone lengths and the kinematic-edge table

Refinement trains on the stored camera-space predictions. Optional synthetic
corruption is applied to those predictions at training time. GT-derived visibility
is retained for evaluation and never becomes a refinement input.

Schema (per array, `s` ∈ {left,right}):
  {s}_gt_world               [T,21,3]  f64  GT joints in ARCTIC world
  {s}_gt_cam                 [T,21,3]  f64  GT joints in ego-cam frame
  {s}_gt_wrist_p_world       [T,3]     f64
  {s}_gt_wrist_R_world       [T,3,3]   f64
  {s}_gt_wrist_r6_world      [T,6]     f32  Zhou-6D representation
  {s}_gt_pose_abs            [T,15,3]  f32  MANO axis-angle (mean added)
  {s}_gt_betas               [T,10]    f32  MANO shape
  {s}_pred_world             [T,21,3]  f32  tracker joints in world
  {s}_pred_cam               [T,21,3]  f32  tracker joints in cam
  {s}_pred_wrist_p_cam       [T,3]     f32
  {s}_pred_wrist_R_cam       [T,3,3]   f32
  {s}_pred_wrist_r6_cam      [T,6]     f32
  {s}_valid                  [T]       bool  tracker detected hand
  {s}_vis_mask               [T,21]    i8    1=visible, 0=missing   <-- M_t
  {s}_vis_out_of_frame       [T,21]    bool
  {s}_vis_occluded_obj       [T,21]    bool
  {s}_vis_occluded_hand      [T,21]    bool
  cam_R, cam_T               [T,3,3], [T,3]
  K                          [3,3]
  img_wh                     [2]       i64
  fps                        scalar    i64
  canon_bone_lengths         [20]      f32
  mano_edges                 [20,2]    i64
  fingertip_idx              [5]       i64
  meta                       JSON string
"""
import json
import time

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

import traceback

from .arctic.discovery import discover_sequences, freeze_splits, select_sequences
from .arctic.gt import build_mano_layers, canonical_bone_lengths, gt_world_joints
from .arctic.objects import load_object_sequence
from .constants import SIDES, MANO_EDGES, FINGERTIP_INDICES
from .diagnostics import side_stats
from .extract import extract_arrays
from .geometry import (
    cam_to_world, scaled_intrinsics, world_to_cam,
    rotation_matrix_to_6d, axis_angle_to_matrix,
    estimate_wrist_rotation_from_joints,
)
from .utils import cached
from .visibility import mine_visibility_masks, visibility_arrays
from .wilor_infer import LazyPipe, get_device, infer_frame, iter_frames, run_wilor_seq


# ------------------------------------------------------------------ paths
def out_path(cfg, seq):
    return cfg.seq_dir / seq.subject / f"{seq.name}.npz"


def det_cache_path(cfg, seq):
    return cfg.det_dir / seq.subject / f"{seq.name}_conf{cfg.hand_conf}_{cfg.wilor_dtype}.pkl"


def det_meta(cfg, seq, n):
    return dict(img_dir=str(seq.img_dir), n=n,
                hand_conf=cfg.hand_conf, dtype=cfg.wilor_dtype)


def is_done(cfg, seq):
    p = out_path(cfg, seq)
    if not p.exists():
        return False
    try:
        with np.load(p, allow_pickle=False) as z:
            m = json.loads(str(z["meta"]))
            return m["pipeline_hash"] == cfg.pipeline_hash() and m.get("schema_version") == SCHEMA_VERSION
    except Exception:
        return False


SCHEMA_VERSION = 5


# ------------------------------------------------------------------ wrist helpers
def _gt_wrist_pose(gt_side, n):
    """GT wrist (joint 0) rotation from MANO global_orient.

    `gt["rot"]` is the axis-angle global_orient that ARCTIC's
    gt_world_joints feeds to smplx.MANO(global_orient=...). Using
    `pose[:, 0]` here (as a previous version did) silently picks up the
    thumb-base rotation instead — same shape, wrong semantics.
    """
    rot = np.asarray(gt_side["rot"])[:n].reshape(n, 3)   # (n,3) axis-angle
    return axis_angle_to_matrix(rot)                     # (n,3,3)


def _pred_wrist_pose(pred_side, n):
    """Prefer tracker's MANO global_orient; else estimate from joints."""
    for key in ("global_orient", "pred_global_orient", "root_orient"):
        if key in pred_side:
            go = np.asarray(pred_side[key])[:n]
            return axis_angle_to_matrix(go) if go.shape[-1] == 3 else go
    return estimate_wrist_rotation_from_joints(pred_side["joints_cam"][:n])


def _peek_image_size(img_dir):
    """Read one full-resolution image for its exact W×H (including odd dimensions)."""
    import cv2
    first = sorted(img_dir.glob("*.jpg"))[0]

    img = cv2.imread(str(first))
    if img is None:
        raise RuntimeError(f"could not read any frame under {img_dir}")
    h, w = img.shape[:2]
    return int(w), int(h)


def _contralateral_verts(layers, gt, R, T, n, cfg, chunk=256):
    """Per-frame vertices of the OTHER hand in cam frame, for occlusion raycast (§5).

    Uses the same smplx.MANO call pattern as arctic/gt.py::gt_world_joints:
    global_orient=rot, hand_pose=pose, betas=shape, transl=trans.
    """
    out = {}
    for s in SIDES:
        other = "left" if s == "right" else "right"
        layer = layers[other]
        g = gt[other]

        rot   = torch.as_tensor(np.asarray(g["rot"])[:n],   dtype=torch.float32)
        pose  = torch.as_tensor(np.asarray(g["pose"])[:n],  dtype=torch.float32)
        trans = torch.as_tensor(np.asarray(g["trans"])[:n], dtype=torch.float32)
        betas = torch.as_tensor(np.asarray(g["shape"]),     dtype=torch.float32)

        verts_w = []
        with torch.no_grad():
            for a in range(0, n, chunk):
                b = min(a + chunk, n)
                o = layer(global_orient=rot[a:b], hand_pose=pose[a:b],
                          betas=betas.expand(b - a, -1), transl=trans[a:b])
                verts_w.append(o.vertices.cpu().numpy())
        verts_w = np.concatenate(verts_w, axis=0)                # (n, 778, 3) metres
        out[s]  = world_to_cam(verts_w, R, T, cfg.extrinsics_mode)
    return out


# ------------------------------------------------------------------ one sequence
def process_sequence(cfg, seq, lazy_pipe, layers, means, pbar=None):
    t = {"start": time.perf_counter()}
    ego = np.load(seq.ego_p, allow_pickle=True).item()
    gt  = np.load(seq.mano_p, allow_pickle=True).item()
    K   = scaled_intrinsics(ego, cfg.ego_scale)
    W, H = _peek_image_size(seq.img_dir)

    n_gt, n_ego = len(gt["right"]["rot"]), len(ego["R_k_cam_np"])
    all_paths = sorted(seq.img_dir.glob("*.jpg"))
    frame_ids = np.asarray([int(path.stem) for path in all_paths], dtype=np.int64)
    misc = json.loads((cfg.data_root / "meta" / "misc.json").read_text())
    offset = int(misc[seq.subject]["ioi_offset"])
    indices = frame_ids - offset
    keep = (indices >= 0) & (indices < min(n_gt, n_ego))
    paths = [path for path, valid in zip(all_paths, keep) if valid]
    frame_ids, indices = frame_ids[keep], indices[keep]
    n = len(paths)
    if not n or len(set(frame_ids)) != n:
        raise ValueError(f"{seq.key}: no aligned frames or duplicate frame indices")
    # Cache detections retain their image ordering; annotation offsets never alter images.
    warn = [] if keep.all() else [f"excluded {int((~keep).sum())} images outside annotation range"]
    for side in SIDES:
        gt[side] = dict(gt[side])
        for key in ("rot", "pose", "trans"):
            gt[side][key] = np.asarray(gt[side][key])[indices]
    dets = cached(det_cache_path(cfg, seq),
                  lambda: run_wilor_seq(lazy_pipe.get(), paths,
                                        cfg.hand_conf, cfg.prefetch, pbar),
                  det_meta(cfg, seq, n))
    t["infer"] = time.perf_counter()

    R = np.asarray(ego["R_k_cam_np"], np.float64)[indices].reshape(n, 3, 3)
    T = np.asarray(ego["T_k_cam_np"], np.float64)[indices].reshape(n, 3)
    pred = extract_arrays(dets, K, cfg.wilor_rescale, cfg.crop_alpha)
    t["extract"] = time.perf_counter()

    # object mesh (may be None)
    try:
        obj_seq = load_object_sequence(seq, n, R, T, cfg, indices=indices)
    except Exception as e:
        obj_seq = None
        warn.append(f"object mesh unavailable: {e!r}")
    if obj_seq is None:
        warn.append("object mesh missing → object occlusion disabled")

    # contralateral hand verts for hand-occlusion raycast
    try:
        contra = _contralateral_verts(layers, gt, R, T, n, cfg) 
    except Exception as e:
        contra = {s: None for s in SIDES}
        warn.append(f"contralateral verts unavailable: {e!r}")

    # canonical template bone lengths (identical for every sequence)
    canon_bl = canonical_bone_lengths(layers["right"])

    arrays, rows = {}, []
    for s in SIDES:
        gw = gt_world_joints(layers[s], gt[s], n)                     # world
        gc = world_to_cam(gw, R, T, cfg.extrinsics_mode)              # cam
        gc[~np.isfinite(gc).all(axis=(1, 2))] = np.nan

        # ---- GT wrist pose
        gt_R_w = _gt_wrist_pose(gt[s], n)
        gt_R_w = gt_R_w / np.clip(np.linalg.norm(gt_R_w, axis=-1, keepdims=True), 1e-9, None)
        gt_p_w = gw[:, 0]

        # ---- Pred wrist pose
        pred_R_c = _pred_wrist_pose(pred[s], n)
        pred_p_c = pred[s]["joints_cam"][:, 0]

        # ---- Mine M_t
        M, src = mine_visibility_masks(
            gc, K, W, H,
            obj_seq=obj_seq,
            contralateral_verts_cam=contra.get(s),
            mine_mesh_occlusion=cfg.mine_mesh_occlusion,
            mano_dir=cfg.mano_dir,
        )

        # ---- arrays
        arrays[f"{s}_gt_world"]         = gw
        arrays[f"{s}_gt_cam"]           = gc
        arrays[f"{s}_gt_wrist_p_world"] = gt_p_w
        arrays[f"{s}_gt_wrist_R_world"] = gt_R_w
        arrays[f"{s}_gt_wrist_r6_world"] = rotation_matrix_to_6d(gt_R_w).astype(np.float32)
        arrays[f"{s}_gt_pose_abs"]      = (np.asarray(gt[s]["pose"])[:n].reshape(n, 45)
                                            + means[s]).reshape(n, 15, 3).astype(np.float32)
        arrays[f"{s}_gt_betas"]         = np.asarray(gt[s]["shape"]).astype(np.float32)
        arrays[f"{s}_pred_world"]       = cam_to_world(pred[s]["joints_cam"], R, T,
                                                       cfg.extrinsics_mode)
        arrays[f"{s}_pred_cam"]         = pred[s]["joints_cam"].astype(np.float32)
        arrays[f"{s}_pred_wrist_p_cam"] = pred_p_c.astype(np.float32)
        arrays[f"{s}_pred_wrist_R_cam"] = pred_R_c.astype(np.float32)
        arrays[f"{s}_pred_wrist_r6_cam"] = rotation_matrix_to_6d(pred_R_c).astype(np.float32)
        arrays[f"{s}_valid"]            = np.isfinite(pred[s]["joints_cam"]).all(axis=(1, 2))
        arrays.update(visibility_arrays(s, M, src))

        # preserve the rest of the raw pred dict (head, hand pose, ...)
        for k, v in pred[s].items():
            if k != "joints_cam":
                arrays[f"{s}_pred_{k}"] = v

        rows.append(dict(
            subject=seq.subject, seq=seq.name, split=seq.split, side=s,
            mask_rate=float(1.0 - M.mean()),
            **side_stats(pred[s]["joints_cam"], gc),
        ))
    t["gt"] = time.perf_counter()

    # ---- shared
    arrays.update(
        cam_R=R, cam_T=T, K=K,
        frame_indices=frame_ids, annotation_indices=indices,
        timestamps=(frame_ids - frame_ids[0]) / cfg.fps,
        img_wh=np.array([W, H], np.int64),
        fps=np.int64(cfg.fps),
        canon_bone_lengths=canon_bl,
        mano_edges=np.asarray(MANO_EDGES, np.int64),
        fingertip_idx=np.asarray(FINGERTIP_INDICES, np.int64),
    )

    meta = dict(
        subject=seq.subject, seq=seq.name, split=seq.split, n=n,
        schema_version=SCHEMA_VERSION, coordinate_system="camera", unit="metre",
        joint_order="openpose21",
        pipeline_hash=cfg.pipeline_hash(),
        config={k: str(v) for k, v in cfg.__dict__.items()},
        view_type=cfg.view_type, ioi_offset=offset, alignment="filename minus ioi_offset",
        has_object=obj_seq is not None,
        warnings=warn,
    )
    p = out_path(cfg, seq)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, meta=json.dumps(meta), **arrays)
    tmp.replace(p)
    t["save"] = time.perf_counter()

    ks = list(t)
    tqdm.write(f"[time] {seq.key} {n} fr: "
               + " ".join(f"{b}={t[b] - t[a]:.0f}s" for a, b in zip(ks, ks[1:])))
    return rows, warn

# ------------------------------------------------------------------ time estimate + full run
def benchmark_fps(lazy_pipe, seq, cfg, warmup=5):
    """Frames/s of detector + ViT (+ disk), timed on the middle of a sequence."""
    paths = sorted(seq.img_dir.glob("*.jpg"))
    a = len(paths) // 3
    paths = paths[a: a + cfg.bench_frames + warmup]
    pipe, t0, k = lazy_pipe.get(), None, 0
    sync = torch.cuda.synchronize if get_device().type == "cuda" else (lambda: None)
    for i, frame in enumerate(iter_frames(paths, cfg.prefetch)):
        if i == warmup:
            sync(); t0 = time.perf_counter()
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
    freeze_splits(cfg, seqs)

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
    print(f"to process: {len(todo)} sequences; "
          f"WiLoR inference needed for {len(need_infer)} ({frames_todo:,} frames)")
    if not todo:
        print("Nothing to do.")
        return [], []

    lazy = LazyPipe(cfg.wilor_dtype)
    if need_infer:
        fps = benchmark_fps(lazy, need_infer[0], cfg)
        print(f"measured {fps:.1f} frames/s on {get_device()} -> "
              f"estimated inference time {frames_todo / fps / 3600:.2f} h "
              f"(MANO GT and file writing add some on top)")

    layers, means = build_mano_layers(cfg.mano_dir)
    all_rows, failures = [], []
    try:
        with tqdm(total=len(todo), desc="sequences", unit="seq", smoothing=0) as pbar:
            for seq in todo:
                pbar.set_postfix_str(f"{seq.key} ({len(failures)} failed)")
                t0 = time.perf_counter()
                try:
                    rows, warn = process_sequence(cfg, seq, lazy, layers, means, None)
                    all_rows += rows
                    for w in warn:
                        tqdm.write(f"[warn] {seq.key}: {w}")
                except Exception as e:
                    failures.append((seq.key, repr(e)))
                    # Print the stack too
                    tqdm.write(f"[FAIL] {seq.key}: {e!r}\n{traceback.format_exc()}")
                pbar.update(1)
                tqdm.write(f"[seq] {seq.key} {time.perf_counter() - t0:.1f}s")
    except KeyboardInterrupt:
        print("Interrupted. Finished sequences are saved; re-run to resume.")
    if failures:
        print(f"{len(failures)} failures:")
        for k, e in failures:
            print(f"  {k}: {e}")
    return all_rows, failures