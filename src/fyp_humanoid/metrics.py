"""§6 evaluation contract: the metrics of Methodology §6, group 1 (direct sequence fidelity), computed per window.

All distances in mm (inputs are metres), accelerations in mm/frame^2. Every metric is stored per window as a (sum, n) pair, so a
metric is aggregated as sum/n over frames (or events) and the confidence intervals resample WHOLE SEQUENCES (frames and windows
of one clip are far from independent). A window is described by:

    pred, gt  (T, 63)   method output and clean GT, same (wrist-centred) frame
    ok        (T,)      frame is scored (GT in/near view, inside the observed span, not padding)
    obs       (T,)      frame was observed by the method (not a gap); `x[..., 63]` of a batch

  masked_mpjpe    MPJPE over scored frames that were NOT observed (occluded / out-of-view gaps)        §6.1 "masked"
  unmasked_mpjpe  MPJPE over scored frames that were observed                                          §6.1 "unmasked"
  masked_wrist    wrist position error on the same masked frames (global arm; the part a hand model cannot fix)
  pinch_transition  mean |thumb-tip -> fingertip distance error| over the 4 other fingertips, on masked frames of gaps in which the
                  GT thumb-index aperture changes by >= `pinch_thr` mm (a grasp opening/closing under occlusion)   §6.1 "pinch"
  pinch_gap       the same over ALL masked frames (so the transition subset can be put in context)
  boundary_jump   mean over joints of || a(t+) - a(t-) || across each gap entry/exit, a(t) = x[t+1] - 2 x[t] + x[t-1],
                  a(t-) the last all-observed stencil, a(t+) the first all-gap (entry) / the first all-observed (exit) stencil;
                  gaps shorter than 3 frames and boundaries at the window edge are skipped                  §6.1 "boundary jump"
  bone_viol       mean | bone length - canonical template length | over the 20 bones, scored frames        §6.1 "bone-length violation"
"""
import numpy as np
import pandas as pd

from .constants import BONE_PARENTS, FINGERTIP_INDICES, INDEX_TIP, THUMB_TIP, WRIST
from .utils import runs

MM = 1000.0
OTHER_TIPS = [t for t in FINGERTIP_INDICES if t != THUMB_TIP]
METRICS = ("masked_mpjpe", "unmasked_mpjpe", "masked_wrist", "pinch_transition", "pinch_gap", "boundary_jump", "bone_viol")
UNITS = dict(boundary_jump="mm/frame^2")           # everything else: mm


def _j(a):
    a = np.asarray(a, float)
    return a.reshape(*a.shape[:-1], 21, 3)


def bone_lengths(J):
    """J (..., 21, 3) -> (..., 21): length of the bone from each joint to its parent (entry 0 = 0)."""
    out = np.zeros(J.shape[:-1])
    for j in range(1, 21):
        out[..., j] = np.linalg.norm(J[..., j, :] - J[..., BONE_PARENTS[j], :], axis=-1)
    return out


def window_metrics(pred, gt, ok, obs, template, pinch_thr=15.0, ctx=3):
    """One window -> {metric_sum, metric_n}. `template`: (21,) canonical bone lengths in metres (entry 0 unused)."""
    P, G = _j(pred), _j(gt)
    if not np.isfinite(P).all():
        raise ValueError("method output contains NaN/inf")
    T = len(G)
    ok, obs = np.asarray(ok) > 0.5, np.asarray(obs) > 0.5
    gap, seen = ok & ~obs, ok & obs
    err = np.linalg.norm(P - G, axis=-1) * MM                                   # (T, 21) per-joint error
    mj, wr = err.mean(1), err[:, WRIST]
    out = {}

    def acc(name, vals, mask):
        out[f"{name}_sum"], out[f"{name}_n"] = float(vals[mask].sum()), int(mask.sum())

    acc("masked_mpjpe", mj, gap)
    acc("unmasked_mpjpe", mj, seen)
    acc("masked_wrist", wr, gap)

    # pinch-closure: error of the thumb-tip -> fingertip distances
    dP = np.stack([np.linalg.norm(P[:, THUMB_TIP] - P[:, t], axis=-1) for t in OTHER_TIPS], 1)
    dG = np.stack([np.linalg.norm(G[:, THUMB_TIP] - G[:, t], axis=-1) for t in OTHER_TIPS], 1)
    perr = np.abs(dP - dG).mean(1) * MM
    ape = np.linalg.norm(G[:, THUMB_TIP] - G[:, INDEX_TIP], axis=-1) * MM
    trans = np.zeros(T, bool)
    for a, b in runs(~obs):
        lo, hi = max(0, a - ctx), min(T, b + ctx)
        if ape[lo:hi].max() - ape[lo:hi].min() >= pinch_thr:
            trans[a:b] = True
    acc("pinch_gap", perr, gap)
    acc("pinch_transition", perr, gap & trans)

    # boundary acceleration jump
    A = P[2:] - 2 * P[1:-1] + P[:-2]                                            # A[k]: stencil frames k..k+2
    jsum, jn = 0.0, 0
    for a, b in runs(~obs):
        if b - a < 3:
            continue
        if a >= 3 and obs[a - 3:a].all() and ok[a - 1] and ok[a]:               # entry: observed stencil -> in-gap stencil
            jsum += float(np.linalg.norm(A[a] - A[a - 3], axis=-1).mean()) * MM; jn += 1
        if b + 3 <= T and obs[b:b + 3].all() and ok[b - 1] and ok[b]:           # exit: in-gap stencil -> observed stencil
            jsum += float(np.linalg.norm(A[b] - A[b - 3], axis=-1).mean()) * MM; jn += 1
    out["boundary_jump_sum"], out["boundary_jump_n"] = jsum, jn

    # bone-length violation against the canonical skeleton
    viol = np.abs(bone_lengths(P)[:, 1:] - np.asarray(template)[1:]).mean(1) * MM
    acc("bone_viol", viol, ok)
    return out


def score_windows(pred, batch, template, sid_to_seq, pinch_thr=15.0):
    """pred (N, T, 63) for the N windows of `batch` (needs "gt", "ok", "x" and "sid" from make_val_set(with_meta=True)).
    -> DataFrame, one row per window: seq_id + the (sum, n) pairs. sid_to_seq: list mapping sample index -> (seq_id, subject, side)."""
    rows = []
    obs = np.asarray(batch["x"])[..., 63]
    for i in range(len(pred)):
        seq_id, subject, side = sid_to_seq[int(batch["sid"][i])]
        rows.append(dict(seq_id=seq_id, subject=subject, side=side, t0=int(batch["t0"][i]),
                         **window_metrics(pred[i], batch["gt"][i], batch["ok"][i], obs[i], template, pinch_thr)))
    return pd.DataFrame(rows)


def pool_seeds(dfs):
    """Average the per-window sums of several trained seeds (same windows, same n) -> one DataFrame."""
    out = dfs[0].copy()
    for c in out.columns:
        if c.endswith("_sum"):
            out[c] = np.mean([d[c].to_numpy() for d in dfs], axis=0)
    return out


# ------------------------------------------------------------------ aggregation with sequence-level bootstrap
def _per_seq(df, m):
    g = df.groupby("seq_id")[[f"{m}_sum", f"{m}_n"]].sum()
    return g[g[f"{m}_n"] > 0]


def metric_ci(df, m, n_boot=2000, seed=0, alpha=0.05):
    """sum/n over all frames (events), CI from resampling whole sequences. -> (mean, lo, hi, n_seq, n_items)"""
    g = _per_seq(df, m)
    if len(g) == 0:
        return np.nan, np.nan, np.nan, 0, 0
    s, n = g[f"{m}_sum"].to_numpy(), g[f"{m}_n"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    est = s[idx].sum(1) / n[idx].sum(1)
    return (float(s.sum() / n.sum()), *map(float, np.quantile(est, [alpha / 2, 1 - alpha / 2])), len(g), int(n.sum()))


def paired_diff_ci(df_a, df_b, m, n_boot=2000, seed=0, alpha=0.05):
    """mean(a) - mean(b) on the sequences where both have items, resampled together. Negative = a is better. -> (diff, lo, hi)"""
    ga, gb = _per_seq(df_a, m), _per_seq(df_b, m)
    ids = ga.index.intersection(gb.index)
    if len(ids) == 0:
        return np.nan, np.nan, np.nan
    sa, na = ga.loc[ids, f"{m}_sum"].to_numpy(), ga.loc[ids, f"{m}_n"].to_numpy()
    sb, nb = gb.loc[ids, f"{m}_sum"].to_numpy(), gb.loc[ids, f"{m}_n"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    est = sa[idx].sum(1) / na[idx].sum(1) - sb[idx].sum(1) / nb[idx].sum(1)
    return (float(sa.sum() / na.sum() - sb.sum() / nb.sum()), *map(float, np.quantile(est, [alpha / 2, 1 - alpha / 2])))


def summary_table(results, metrics=METRICS, ref=None, n_boot=2000):
    """results {method: per-window DataFrame} -> long DataFrame (mean, CI, n_seq, n_items, paired difference to `ref`)."""
    rows = []
    for name, df in results.items():
        for m in metrics:
            mean, lo, hi, ns, ni = metric_ci(df, m, n_boot)
            r = dict(method=name, metric=m, mean=mean, lo=lo, hi=hi, n_seq=ns, n_items=ni)
            if ref and name != ref:
                r["diff"], r["diff_lo"], r["diff_hi"] = paired_diff_ci(df, results[ref], m, n_boot)
            rows.append(r)
    return pd.DataFrame(rows)


def format_table(long, metrics=METRICS):
    """Wide printable table: 'mean [lo, hi]' with the paired difference to the reference ('d=') when present."""
    def cell(r):
        if not np.isfinite(r["mean"]):
            return "n/a"
        s = f"{r['mean']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"
        if "diff" in r and pd.notna(r["diff"]):
            s += f"  d={r['diff']:+.2f} [{r['diff_lo']:+.2f}, {r['diff_hi']:+.2f}]"
        return s
    long = long.copy()
    long["cell"] = long.apply(cell, axis=1)
    return (long.pivot(index="method", columns="metric", values="cell")
            .reindex(index=list(dict.fromkeys(long["method"])), columns=list(metrics)))


def by_subject(results, metrics=("masked_mpjpe", "unmasked_mpjpe")):
    """Mean per method x subject (no CI): shows how much of a number is one subject's depth bias."""
    rows = []
    for name, df in results.items():
        for subj, d in df.groupby("subject"):
            rows.append(dict(method=name, subject=subj,
                             **{m: (d[f"{m}_sum"].sum() / d[f"{m}_n"].sum() if d[f"{m}_n"].sum() else np.nan) for m in metrics}))
    return pd.DataFrame(rows)