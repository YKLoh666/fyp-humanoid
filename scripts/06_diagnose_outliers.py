"""Why is the 'out' MPJPE > 1 m, and why do SHORT gaps (1-5 frames) have the largest gap error?
Pure numpy/pandas (no torch, no GPU). Reads work/seqs/*.npz made by scripts/01.

  python scripts/06_diagnose_outliers.py --split val
  python scripts/06_diagnose_outliers.py --split dev --top 40

Prints: error distribution of the outlier frames (is the mean dominated by a heavy tail?), a failure-type breakdown
(depth blow-up / wrong hand / lateral), in-view vs out-of-view, run lengths, per-sequence concentration, and whether
short gaps are contaminated by outlier neighbours. Writes work/results/outlier_frames.csv (worst frames first) so
you can open the worst ones with scripts/05_visualise.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from fyp_humanoid.config import Config
from fyp_humanoid.constants import SIDES, WRIST
from fyp_humanoid.data import load_sequence, make_sample
from fyp_humanoid.constants import IMG_H, IMG_W
from fyp_humanoid.utils import interp_linear, runs


def _uv(w, K):
    z = np.where(w[:, 2] > 1e-6, w[:, 2], np.nan)
    return (w @ K.T)[:, :2] / z[:, None]


def _outside_frac(uv):
    """How far the point is outside the image, as a fraction of the image size (0 = inside)."""
    dx = np.maximum(np.maximum(-uv[:, 0], uv[:, 0] - IMG_W), 0) / IMG_W
    dy = np.maximum(np.maximum(-uv[:, 1], uv[:, 1] - IMG_H), 0) / IMG_H
    return np.maximum(dx, dy)


def collect(seq_dir, splits, thr):
    frames, gaps, allf = [], [], []
    for p in sorted(seq_dir.glob("s*/*.npz")):
        d = load_sequence(p)
        split = d["meta"]["split"]
        if "all" not in splits and split not in splits:
            continue
        K = d["K"]
        for side in SIDES:
            s = make_sample(d, side, max_depth=np.inf)     # raw detections: the depth gate is NOT applied here
            if s is None:
                continue
            other = "right" if side == "left" else "left"
            T = len(s)
            P, G = s.P.reshape(T, 21, 3), s.G.reshape(T, 21, 3)
            Go = d[f"{other}_gt_cam"][:, WRIST]
            gfin = np.isfinite(G[:, 0, 0])
            werr = np.linalg.norm(P[:, WRIST] - G[:, WRIST], axis=-1)
            mpjpe = np.linalg.norm(P - G, axis=-1).mean(-1)
            with np.errstate(invalid="ignore"):
                is_out = s.valid & gfin & (werr > thr)
            uvp, uvg = _uv(P[:, WRIST], K), _uv(G[:, WRIST], K)
            outside = _outside_frac(uvg)
            run_len = np.zeros(T, int)
            for a, b in runs(is_out):
                run_len[a:b] = b - a
            near_gap = np.zeros(T, bool)
            for a, b in runs(~s.valid):
                near_gap[max(0, a - 2):b + 2] = True
            vm = s.valid & gfin
            dist = distance_transform_edt(s.valid) if (~s.valid).any() else np.full(T, np.inf)   # to nearest undetected frame
            allf.append(pd.DataFrame(dict(conf=s.aux[vm, 1], z=P[vm, WRIST, 2], wrist_cm=werr[vm] * 100,
                                          in_view=outside[vm] == 0, scored=s.loss_ok[vm], gap_dist=dist[vm])))
            for t in np.flatnonzero(is_out):
                dz = P[t, WRIST, 2] - G[t, WRIST, 2]
                d_other = np.linalg.norm(P[t, WRIST] - Go[t]) if np.isfinite(Go[t, 0]) else np.nan
                lat = np.linalg.norm((P[t, WRIST] - G[t, WRIST])[:2])
                if np.isfinite(d_other) and d_other < 0.5 * werr[t] and d_other < 0.15:
                    kind = "wrong_hand"
                elif abs(dz) > 0.7 * werr[t]:
                    kind = "depth"
                else:
                    kind = "lateral"
                frames.append(dict(
                    seq_id=s.seq_id, side=side, frame=int(t), split=split, kind=kind,
                    mpjpe_cm=mpjpe[t] * 100, wrist_cm=werr[t] * 100, dz_cm=dz * 100, lateral_cm=lat * 100,
                    z_pred=P[t, WRIST, 2], z_gt=G[t, WRIST, 2],
                    px_err=float(np.linalg.norm(uvp[t] - uvg[t])) if np.isfinite(uvp[t, 0]) and np.isfinite(uvg[t, 0]) else np.nan,
                    dist_other_gt_cm=d_other * 100, outside_frac=outside[t], in_view=bool(outside[t] == 0),
                    run_len=int(run_len[t]), near_gap=bool(near_gap[t]), conf=float(s.aux[t, 1])))
            # short gaps: are the bounding observed frames outliers?
            base = interp_linear(np.nan_to_num(s.P), s.valid) if s.valid.any() else None
            for a, b in runs(~s.valid):
                L = b - a
                if a == 0 or b >= T or not s.loss_ok[a:b].any():
                    continue
                m = s.loss_ok[a:b] & gfin[a:b]
                if not m.any():
                    continue
                e = np.linalg.norm(base[a:b].reshape(L, 21, 3) - G[a:b], axis=-1).mean(-1)[m].mean() * 100
                edge_out = bool(is_out[a - 1] or is_out[b])
                gaps.append(dict(seq_id=s.seq_id, side=side, start=a, length=L, interp_mpjpe_cm=e, edge_is_outlier=edge_out,
                                 edge_wrist_cm=float(np.nanmax([werr[a - 1], werr[b]]) * 100)))
    return pd.DataFrame(frames), pd.DataFrame(gaps), (pd.concat(allf) if allf else pd.DataFrame())


def depth_census(seq_dir):
    """Label-free: how many WiLoR detections have an implausibly far wrist, per subject. Uses no ground truth, so it is safe to
    run on every split including test (it looks at the detector's output only)."""
    rows = []
    for p in sorted(seq_dir.glob("s*/*.npz")):
        d = load_sequence(p)
        for side in SIDES:
            z = d[f"{side}_pred_cam"][:, WRIST, 2]
            z = z[np.isfinite(z)]
            rows.append(dict(subject=p.parent.name, split=d["meta"]["split"], seq=p.stem, n=len(z), z_gt1=int((z > 1.0).sum()),
                             z_gt1_5=int((z > 1.5).sum()), z_gt2=int((z > 2.0).sum()), z_max=float(z.max()) if len(z) else np.nan))
    df = pd.DataFrame(rows)
    g = df.groupby(["subject", "split"]).agg(detections=("n", "sum"), z_gt1=("z_gt1", "sum"), z_gt1_5=("z_gt1_5", "sum"),
                                              z_gt2=("z_gt2", "sum"), z_max=("z_max", "max"),
                                              hand_seqs_with_gt1_5=("z_gt1_5", lambda x: int((x > 0).sum())), hand_seqs=("n", "size"))
    g["pct_gt1_5"] = 100 * g.z_gt1_5 / g.detections
    return g.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["train", "val", "test", "dev", "all"])
    ap.add_argument("--thr", type=float, default=0.08, help="outlier threshold on raw wrist error (m); matches evaluate.py")
    ap.add_argument("--top", type=int, default=25); ap.add_argument("--work-dir", type=Path)
    ap.add_argument("--depth-census", action="store_true",
                    help="label-free: per subject, how many detections have the wrist farther than 1 / 1.5 / 2 m from the camera; then exit")
    a = ap.parse_args()
    cfg = Config(**({"work_dir": a.work_dir} if a.work_dir else {}))
    if a.depth_census:
        pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)
        print("== wrist depth of raw detections (no ground truth used; z in metres) ==")
        print(depth_census(cfg.seq_dir).round(3).to_string(index=False))
        return
    if a.split == "test":
        print("NOTE: looking at the test split for diagnosis is peeking; prefer --split val or dev.")
    splits = ("train", "val") if a.split == "dev" else (a.split,)
    fr, gp, allf = collect(cfg.seq_dir, splits, a.thr)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)
    if fr.empty:
        print("no outlier frames found")
        return
    tot = fr.mpjpe_cm.sum()
    print(f"\n== {len(fr)} outlier frames (raw wrist error > {a.thr * 100:.0f} cm) in {fr.seq_id.nunique()} sequences ==")
    print("MPJPE of raw outlier frames, cm: mean {:.1f} | median {:.1f} | p90 {:.1f} | p99 {:.1f} | max {:.1f}".format(
        fr.mpjpe_cm.mean(), fr.mpjpe_cm.median(), *fr.mpjpe_cm.quantile([.9, .99]), fr.mpjpe_cm.max()))
    srt = np.sort(fr.mpjpe_cm.to_numpy())[::-1]
    k = max(1, len(srt) // 20)
    print(f"top 5% of outlier frames ({k}) hold {srt[:k].sum() / tot:.0%} of the error mass -> "
          f"{'a heavy tail drives the mean' if srt[:k].sum() / tot > 0.4 else 'error is spread fairly evenly'}")

    bins = [0, 15, 30, 60, 100, 200, 1e9]
    fr["bin"] = pd.cut(fr.wrist_cm, bins, labels=["8-15", "15-30", "30-60", "60-100", "100-200", "200+"][:len(bins) - 1], right=False)
    b = fr.groupby("bin", observed=False).agg(n=("mpjpe_cm", "size"), mean_mpjpe=("mpjpe_cm", "mean"), mass=("mpjpe_cm", "sum"))
    b["mass_share"] = b.mass / tot
    print("\nby raw wrist error (cm):"); print(b.drop(columns="mass").round(2).to_string())

    for col, title in (("kind", "failure type (depth: error mostly along z | wrong_hand: pred wrist sits on the OTHER hand's GT | lateral: rest)"),
                       ("in_view", "GT wrist inside the image? (False = hand out of view but a detection exists)"),
                       ("near_gap", "within 2 frames of an undetected frame?")):
        t = fr.groupby(col).agg(n=("mpjpe_cm", "size"), mean_mpjpe=("mpjpe_cm", "mean"), median_mpjpe=("mpjpe_cm", "median"),
                                mass=("mpjpe_cm", "sum"), median_px=("px_err", "median"))
        t["frame_share"], t["mass_share"] = t.n / len(fr), t.mass / tot
        print(f"\n{title}:"); print(t.drop(columns="mass").round(2).to_string())

    rl = fr.groupby(pd.cut(fr.run_len, [0, 1, 5, 15, 1e9], labels=["1", "2-5", "6-15", "16+"]), observed=True).agg(
        n=("mpjpe_cm", "size"), mean_mpjpe=("mpjpe_cm", "mean"))
    print("\noutlier run length (frames; long runs are invisible to a Hampel window):"); print(rl.round(2).to_string())

    ps = fr.groupby("seq_id").agg(n=("mpjpe_cm", "size"), mean_mpjpe=("mpjpe_cm", "mean"), mass=("mpjpe_cm", "sum"))
    ps["mass_share"] = ps.mass / tot
    print("\nsequences with most outlier error mass:"); print(ps.sort_values("mass", ascending=False).head(8).drop(columns="mass").round(2).to_string())


    if len(allf):
        sc = allf[allf.scored]
        print(f"\n== raw wrist error vs distance (frames) to the nearest undetected frame (scored detections only) ==")
        gd = sc.groupby(pd.cut(sc.gap_dist, [0, 1, 2, 3, 5, 10, 30, np.inf], labels=["1", "2", "3", "4-5", "6-10", "11-30", ">30"]), observed=True).agg(
            n=("wrist_cm", "size"), median_cm=("wrist_cm", "median"), mean_cm=("wrist_cm", "mean"),
            over8=("wrist_cm", lambda x: (x > 8).mean()), over30=("wrist_cm", lambda x: (x > 30).mean()))
        print(gd.round(3).to_string())
        allf = sc                                   # a gate only matters for frames that are scored
        cata = allf.wrist_cm > 30
        good = allf.wrist_cm <= 8
        print(f"\n== rule-based detection gate (SCORED frames only): reject a detection if conf < c or wrist depth z > zmax ==\n"
              f"{int(cata.sum())} catastrophic detections (wrist error > 30 cm) vs {int(good.sum())} good ones (<= 8 cm)")
        print("conf  : catastrophic median {:.2f} (p90 {:.2f}) | good median {:.2f} (p10 {:.2f})".format(
            allf.conf[cata].median(), allf.conf[cata].quantile(.9), allf.conf[good].median(), allf.conf[good].quantile(.1)))
        print("z (m) : catastrophic median {:.2f} (p10 {:.2f}) | good median {:.2f} (p99 {:.2f})".format(
            allf.z[cata].median(), allf.z[cata].quantile(.1), allf.z[good].median(), allf.z[good].quantile(.99)))
        rows = []
        for c in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
            for zmax in (np.inf, 2.0, 1.5, 1.2):
                rej = (allf.conf < c) | (allf.z > zmax)
                rows.append(dict(conf_min=c, z_max=zmax, catastrophic_rejected=rej[cata].mean(), good_lost=rej[good].mean()))
        gt = pd.DataFrame(rows)
        print(gt.round(3).to_string(index=False))
        print("(pick a gate with catastrophic_rejected near 1 and good_lost near 0; the current pipeline threshold is conf 0.15)")

    if not gp.empty:
        print("\n== gaps: linear interpolation of RAW detections vs GT ==")
        gp["len_bin"] = pd.cut(gp.length, [0, 5, 15, 30, 1e9], labels=["1-5", "6-15", "16-30", "31+"])
        g = gp.groupby(["len_bin", "edge_is_outlier"], observed=True).agg(
            n_gaps=("interp_mpjpe_cm", "size"), mean_mpjpe=("interp_mpjpe_cm", "mean"), median_mpjpe=("interp_mpjpe_cm", "median"))
        print("(edge_is_outlier: the observed frame just before or after the gap is itself an outlier)")
        print(g.round(2).to_string())

    out = cfg.result_dir / "outlier_frames.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fr.sort_values("mpjpe_cm", ascending=False).drop(columns="bin").to_csv(out, index=False)
    print(f"\n== worst {a.top} outlier frames (full list: {out}) ==")
    cols = ["seq_id", "side", "frame", "kind", "mpjpe_cm", "dz_cm", "lateral_cm", "z_pred", "z_gt", "outside_frac", "run_len", "conf"]
    print(fr.sort_values("mpjpe_cm", ascending=False).head(a.top)[cols].round(2).to_string(index=False))
    w = fr.sort_values("mpjpe_cm", ascending=False).iloc[0]
    print(f"\nlook at the worst one:  python scripts/05_visualise.py --seq {w.seq_id} --methods raw   "
          f"(go to frame {w.frame}, {w.side} hand; the 2D overlay shows pred vs GT on the image)")


if __name__ == "__main__":
    main()