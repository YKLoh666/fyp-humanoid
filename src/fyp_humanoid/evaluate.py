"""Scoring for the baseline ladder. One function scores any method's output; metrics are split into groups so the
source of a gain is visible:

  obs   observed frames whose raw wrist error is <= outlier_thr  -> smoothing gain
  out   observed frames whose raw wrist error  > outlier_thr     -> outlier correction
  (obs/out only count frames whose GT wrist is in/near view: a detection while the hand is out of view is not scored)
  gap   undetected frames where GT is in/near view (split by gap length) -> gap filling
        (frames with the hand far out of view are never scored)

Outlier membership uses GT on the RAW prediction, so it is the same for every method.
Lengths in cm; jitter in cm/frame^2. Aggregation: per-sequence-side values, bootstrap over sequences."""
import numpy as np
import pandas as pd

from .constants import FINGERTIP_INDICES as FINGERTIPS_INDICES, INDEX_TIP, THUMB_TIP, WRIST
from .utils import runs

GAP_BINS = ((1, 5), (6, 15), (16, 30), (31, 10 ** 9))


def _label(lo, hi):
    return f"gap{lo}+" if hi >= 10 ** 9 else f"gap{lo}-{hi}"


def _triples(m):
    """Frames t where t, t+1, t+2 are all True: aligned with second differences (length T-2)."""
    return m[:-2] & m[1:-1] & m[2:]


def _acc(w):
    return w[2:] - 2 * w[1:-1] + w[:-2]


def _nanmean(x):
    return float(np.mean(x)) if len(x) else np.nan


def _aperture(J):
    return np.linalg.norm(J[:, THUMB_TIP] - J[:, INDEX_TIP], axis=-1)


def _tipdist(J):
    """Distances from the thumb tip to the other four fingertips_INDICES: (T,4)."""
    others = [t for t in FINGERTIPS_INDICES if t != THUMB_TIP]
    return np.stack([np.linalg.norm(J[:, THUMB_TIP] - J[:, t], axis=-1) for t in others], 1)


def scored_mpjpe(s, Y):
    """Mean MPJPE (cm) over frames that are both scored (loss_ok) and present in the output."""
    G, Yj = s.G.reshape(len(s), 21, 3), np.asarray(Y).reshape(len(s), 21, 3)
    m = s.loss_ok & np.isfinite(Yj[:, 0, 0]) & np.isfinite(G[:, 0, 0])
    return float(np.linalg.norm(Yj[m] - G[m], axis=-1).mean() * 100) if m.any() else np.nan


def score_sample(s, Y, outlier_thr=0.08, bins=GAP_BINS):
    """Y: (T,63) method output (NaN where it produced nothing). Returns a flat dict of scalars."""
    T = len(s)
    G, Yj, P = s.G.reshape(T, 21, 3), np.asarray(Y, float).reshape(T, 21, 3), s.P.reshape(T, 21, 3)
    gfin, yfin = np.isfinite(G[:, 0, 0]), np.isfinite(Yj[:, 0, 0])
    jerr = np.linalg.norm(Yj - G, axis=-1).mean(-1) * 100            # (T,) cm, NaN where either side is missing
    werr = np.linalg.norm(Yj[:, WRIST] - G[:, WRIST], axis=-1) * 100
    raw_werr = np.linalg.norm(P[:, WRIST] - G[:, WRIST], axis=-1)    # NaN where undetected
    with np.errstate(invalid="ignore"):
        outlier = s.valid & gfin & s.loss_ok & (raw_werr > outlier_thr)
    obs = s.valid & gfin & s.loss_ok & ~outlier
    gap = ~s.valid & s.loss_ok & gfin
    gap_len = np.zeros(T, int)
    for a, b in runs(~s.valid):
        gap_len[a:b] = b - a

    row = {}
    ape_g, ape_y = _aperture(G), _aperture(Yj)
    td_g, td_y = _tipdist(G), _tipdist(Yj)

    def group(name, mask, extra=False):
        m = mask & yfin
        row[f"n_{name}"] = int(m.sum())
        row[f"{name}_mpjpe"] = _nanmean(jerr[m])
        row[f"{name}_wrist"] = _nanmean(werr[m])
        if extra:
            row[f"{name}_aperture"] = _nanmean(np.abs(ape_y[m] - ape_g[m]) * 100)
            row[f"{name}_tipdist"] = _nanmean(np.abs(td_y[m] - td_g[m]).mean(1) * 100) if m.any() else np.nan

    group("obs", obs, extra=True)
    group("out", outlier)
    group("gap", gap, extra=True)
    for lo, hi in bins:
        group(_label(lo, hi), gap & (gap_len >= lo) & (gap_len <= hi))

    # temporal quality of the wrist trajectory (cm/frame^2)
    wY, wG = Yj[:, WRIST], G[:, WRIST]
    t_obs = _triples(s.valid & yfin)
    row["jitter_obs"] = _nanmean(np.linalg.norm(_acc(wY), axis=1)[t_obs] * 100)
    t_fill = _triples(yfin)
    row["jitter_filled"] = _nanmean(np.linalg.norm(_acc(wY), axis=1)[t_fill] * 100)
    t_gt = _triples(s.valid & yfin & gfin)
    row["accel_err"] = _nanmean(np.linalg.norm(_acc(wY) - _acc(wG), axis=1)[t_gt] * 100)
    return row


def evaluate_method(samples, outputs):
    """outputs: {sample.key: (T,63)}. -> DataFrame with one row per hand-sequence."""
    rows = []
    for s in samples:
        rows.append(dict(seq_id=s.seq_id, subject=s.subject, seq=s.seq, side=s.side, **score_sample(s, outputs[s.key])))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ aggregation with sequence-level bootstrap
def _per_seq(df, col):
    return df.dropna(subset=[col]).groupby("seq_id")[col].agg(["sum", "count"])


def bootstrap_ci(df, col, n_boot=2000, seed=0, alpha=0.05):
    """Mean over hand-sequences with a percentile CI from resampling whole sequences (frames within a sequence are
    far from independent). -> (mean, lo, hi)."""
    g = _per_seq(df, col)
    if len(g) == 0:
        return np.nan, np.nan, np.nan
    sums, cnts = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    est = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(sums.sum() / cnts.sum()), *map(float, np.quantile(est, [alpha / 2, 1 - alpha / 2]))


def paired_diff_ci(df_a, df_b, col, n_boot=2000, seed=0, alpha=0.05):
    """mean(a) - mean(b) over the sequences both methods have, resampled together. -> (diff, lo, hi)."""
    ga, gb = _per_seq(df_a, col), _per_seq(df_b, col)
    ids = ga.index.intersection(gb.index)
    if len(ids) == 0:
        return np.nan, np.nan, np.nan
    sa, ca = ga.loc[ids, "sum"].to_numpy(), ga.loc[ids, "count"].to_numpy()
    sb, cb = gb.loc[ids, "sum"].to_numpy(), gb.loc[ids, "count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    est = sa[idx].sum(1) / ca[idx].sum(1) - sb[idx].sum(1) / cb[idx].sum(1)
    return float(sa.sum() / ca.sum() - sb.sum() / cb.sum()), *map(float, np.quantile(est, [alpha / 2, 1 - alpha / 2]))


def summary_table(results, cols, ref=None, n_boot=2000):
    """results: {method: DataFrame from evaluate_method}. Long table: mean/CI per method and metric, plus the paired
    difference to `ref` (negative = better for error metrics)."""
    rows = []
    for name, df in results.items():
        for c in cols:
            m, lo, hi = bootstrap_ci(df, c, n_boot)
            row = dict(method=name, metric=c, mean=m, lo=lo, hi=hi,
                       n_seq=int(df.dropna(subset=[c]).seq_id.nunique()))
            if ref and name != ref:
                row["diff"], row["diff_lo"], row["diff_hi"] = paired_diff_ci(df, results[ref], c, n_boot)
            rows.append(row)
    return pd.DataFrame(rows)


def format_table(long, cols, ci=True):
    """Wide, printable table in ladder order. ci=True: 'mean [lo, hi]  d=diff [lo, hi]'; ci=False: 'mean (diff)'."""
    def cell(r):
        if ci:
            s = f"{r['mean']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"
            if pd.notna(r.get("diff")):
                s += f"  d={r['diff']:+.2f} [{r['diff_lo']:+.2f}, {r['diff_hi']:+.2f}]"
        else:
            s = f"{r['mean']:.2f}"
            if pd.notna(r.get("diff")):
                s += f" ({r['diff']:+.2f})"
        return s
    long = long.copy()
    long["cell"] = long.apply(cell, axis=1)
    return (long.pivot(index="method", columns="metric", values="cell")
            .reindex(index=list(dict.fromkeys(long["method"])), columns=list(cols)))


DEFAULT_COLS = ["obs_mpjpe", "obs_wrist", "jitter_obs", "out_mpjpe", "gap_mpjpe", "gap_wrist"] + \
               [_label(lo, hi) + "_mpjpe" for lo, hi in GAP_BINS] + ["obs_aperture", "obs_tipdist", "jitter_filled", "accel_err"]