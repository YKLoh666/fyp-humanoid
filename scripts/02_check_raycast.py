import time
from pathlib import Path
import numpy as np
from fyp_humanoid.config import Config
from fyp_humanoid.arctic.discovery import discover_sequences
from fyp_humanoid.arctic.gt import build_mano_layers
from fyp_humanoid.arctic.objects import load_object_sequence
from fyp_humanoid.build import process_sequence, _contralateral_verts
from fyp_humanoid.constants import mano_hand_faces
from fyp_humanoid.visibility import raycast_occlusion

TIPS = [4, 8, 12, 16, 20]

def mt_occluded(J, V, F, eps=1e-3):
    """Independent Moller-Trumbore check: camera at the origin; True if a triangle is hit strictly before the joint."""
    tri = np.asarray(V, np.float64)[F]; v0 = tri[:, 0]; e1 = tri[:, 1] - v0; e2 = tri[:, 2] - v0
    dist = np.linalg.norm(J, axis=1); D = J / np.clip(dist[:, None], 1e-9, None)
    out = np.zeros(len(J), bool)
    for j in range(len(J)):
        P = np.cross(D[j], e2); det = (e1 * P).sum(1); ok = np.abs(det) > 1e-12
        inv = 1.0 / np.where(ok, det, 1.0)
        u = ((-v0) * P).sum(1) * inv
        Q = np.cross(-v0, e1)
        v = (D[j] * Q).sum(1) * inv; t = (e2 * Q).sum(1) * inv
        out[j] = (ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < dist[j] - eps)).any()
    return out

# ---- 0. unit test of raycast_occlusion itself: a triangle at z=0.5 covers the optical axis
tri = np.array([[[-1, -1, .5], [1, -1, .5], [0, 1, .5]]], float); F = np.array([[0, 1, 2]])
J = np.zeros((1, 2, 3)); J[0, 0] = [0, 0, 1.0]; J[0, 1] = [0, 0, 0.3]
r = raycast_occlusion(J, tri, F)
print("unit test  (expect [[ True False]]):", r, "| matches independent MT:", np.array_equal(r[0], mt_occluded(J[0], tri[0], F)))

# ---- 1. rebuild the sequences into a temp work dir (cached WiLoR detections are reused, nothing is overwritten)
cfg0 = Config(); tmp = Path("/tmp/raycheck"); tmp.mkdir(exist_ok=True)
if not (tmp / "dets").exists():
    (tmp / "dets").symlink_to((cfg0.work_dir / "dets").resolve())
cfg = cfg0.replace(work_dir=tmp)
seqs, _ = discover_sequences(cfg)
layers, means = build_mano_layers(cfg.mano_dir)
hand_faces = mano_hand_faces(cfg.mano_dir)
rng = np.random.default_rng(0)

for name in ("box_use_01", "laptop_use_01"):
    cands = [q for q in seqs if q.name == name]
    if not cands:
        print(name, "not found"); continue
    seq = sorted(cands, key=lambda q: q.subject != "s07")[0]          # prefer s07
    t0 = time.perf_counter()
    _, warn = process_sequence(cfg, seq, None, layers, means, None)   # None: fails loudly if a detection cache is missing
    z = np.load(cfg.seq_dir / seq.subject / f"{seq.name}.npz", allow_pickle=False)
    print(f"\n=== {seq.key}  built in {time.perf_counter() - t0:.0f}s  warnings={warn}")

    ego = np.load(seq.ego_p, allow_pickle=True).item(); gt = np.load(seq.mano_p, allow_pickle=True).item()
    n = z["right_gt_cam"].shape[0]
    R = np.asarray(ego["R_k_cam_np"][:n], np.float64).reshape(n, 3, 3); T = np.asarray(ego["T_k_cam_np"][:n], np.float64).reshape(n, 3)
    obj = load_object_sequence(seq, n, R, T, cfg)
    contra = _contralateral_verts(layers, gt, R, T, n, cfg)

    for s in ("left", "right"):
        oof, occo, occh = (z[f"{s}_vis_{k}"] for k in ("out_of_frame", "occluded_obj", "occluded_hand"))
        anyo, anyh = occo.any(1), occh.any(1)
        print(f"[{s:5s}] out-of-frame {oof.mean():.3f} | object-occluded {occo.mean():.3f} (frames with >=1 joint: {anyo.mean():.2f}, "
              f"tips {occo[:, TIPS].mean():.3f}) | hand-occluded {occh.mean():.3f} (frames: {anyh.mean():.2f}, tips {occh[:, TIPS].mean():.3f})")
        # ---- 2. independent re-computation on 25 random + 25 'occluded' frames per source
        gc = z[f"{s}_gt_cam"].astype(np.float64)
        for label, mask, V, Fc in (("object", occo, obj["verts"] if obj else None, obj["faces"] if obj else None),
                                   ("hand  ", occh, contra[s], hand_faces)):
            if V is None:
                print(f"        {label}: no mesh"); continue
            pool = np.flatnonzero(np.isfinite(gc[:, 0, 0]) & np.isfinite(V[:, 0, 0]))
            hot = np.flatnonzero(mask.any(1))
            test = np.unique(np.concatenate([rng.choice(pool, min(25, len(pool)), replace=False),
                                             rng.choice(hot, min(25, len(hot)), replace=False) if len(hot) else []]).astype(int))
            agree = tot = pos = 0
            for t in test:
                m = mt_occluded(gc[t], V[t], Fc); agree += int((m == mask[t]).sum()); tot += 21; pos += int(m.sum())
            print(f"        {label}: independent check on {len(test)} frames -> agreement {agree / tot:.3f}, joints occluded by MT {pos}")