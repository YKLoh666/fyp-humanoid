import numpy as np
import pandas as pd

from fyp_humanoid.baselines import m_hampel_linear, m_raw
from fyp_humanoid.evaluate import (GAP_BINS, bootstrap_ci, evaluate_method, format_table, paired_diff_ci,
                                 score_sample, summary_table)
from conftest import synthetic_sample


def test_perfect_output_has_zero_error(sample):
    r = score_sample(sample, np.nan_to_num(sample.G))
    for k in ("obs_mpjpe", "obs_wrist", "out_mpjpe", "gap_mpjpe", "obs_aperture", "obs_tipdist", "accel_err"):
        assert np.isclose(r[k], 0, atol=1e-6), k


def test_groups_partition_the_scored_frames(sample):
    r = score_sample(sample, m_hampel_linear(sample))
    assert r["n_out"] == 4                                                   # the injected 4-frame outlier run
    assert r["n_gap"] == 10                                                  # gap 150-160; far gap (250-290) is not scored
    assert r["n_obs"] + r["n_out"] == sample.valid.sum()
    bins = {lo: r[f"n_gap{lo}+" if hi >= 10 ** 9 else f"n_gap{lo}-{hi}"] for lo, hi in GAP_BINS}
    assert sum(bins.values()) == r["n_gap"] and bins[6] == 10                # gap of length 10 falls in 6-15


def test_raw_has_no_gap_metrics_but_has_obs(sample):
    r = score_sample(sample, m_raw(sample))
    assert r["n_gap"] == 0 and np.isnan(r["gap_mpjpe"]) and r["n_obs"] > 0 and np.isfinite(r["obs_mpjpe"])


def test_outlier_group_is_method_independent(sample):
    a, b = score_sample(sample, m_raw(sample)), score_sample(sample, m_hampel_linear(sample))
    assert a["n_out"] == b["n_out"] and a["n_obs"] == b["n_obs"]
    assert b["out_mpjpe"] < a["out_mpjpe"]                                   # gating fixes the outlier frames


def test_far_gap_is_never_scored():
    s = synthetic_sample(far_gap=(100, 280), gaps=(), outliers=())
    r = score_sample(s, np.nan_to_num(s.G))
    assert r["n_gap"] == 0


def test_jitter_drops_when_smoothed(sample):
    from fyp_humanoid.baselines import m_hampel_linear_savgol
    a = score_sample(sample, m_hampel_linear(sample))
    b = score_sample(sample, m_hampel_linear_savgol(sample, sg_window=15))
    assert b["jitter_obs"] < a["jitter_obs"]


def test_bootstrap_ci_contains_mean_and_paired_diff_sign(samples):
    outs_a = {s.key: m_raw(s) for s in samples}
    outs_b = {s.key: m_hampel_linear(s) for s in samples}
    da, db = evaluate_method(samples, outs_a), evaluate_method(samples, outs_b)
    m, lo, hi = bootstrap_ci(da, "obs_mpjpe")
    assert lo <= m <= hi
    d, dlo, dhi = paired_diff_ci(db, da, "out_mpjpe")
    assert d < 0 and dhi < 0                                                 # method b clearly better on outlier frames
    long = summary_table({"raw": da, "hampel": db}, ["obs_mpjpe", "out_mpjpe"], ref="raw")
    assert set(long.method) == {"raw", "hampel"}
    assert format_table(long, ["obs_mpjpe", "out_mpjpe"]).shape == (2, 2)


def test_bootstrap_handles_empty_metric():
    df = pd.DataFrame({"seq_id": ["a", "b"], "x": [np.nan, np.nan]})
    assert np.isnan(bootstrap_ci(df, "x")[0])
