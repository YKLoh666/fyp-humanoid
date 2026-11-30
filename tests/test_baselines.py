import numpy as np

from fyp_humanoid.baselines import (GRIDS, METHODS, hampel_flags, kalman_rts, m_hampel_linear,
                                  m_hampel_linear_savgol, m_kalman_rts, m_raw, savgol_smooth, tune)
from fyp_humanoid.evaluate import scored_mpjpe
from fyp_humanoid.utils import interp_linear, runs
from conftest import synthetic_sample


def test_runs():
    assert runs([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]
    assert runs([1, 1]) == [(0, 2)]
    assert runs([0, 0]) == []


def test_interp_linear_fills_and_holds_edges():
    x = np.array([[np.nan], [1.0], [np.nan], [3.0], [np.nan]])
    out = interp_linear(np.nan_to_num(x), ~np.isnan(x[:, 0]))
    assert np.allclose(out[:, 0], [1, 1, 2, 3, 3])


def test_hampel_flags_outlier_run_and_not_clean_data():
    s = synthetic_sample(outliers=((100, 104),))
    flags = hampel_flags(s.P, s.valid)
    assert flags[100:104].all()
    assert flags[~((np.arange(len(flags)) >= 100) & (np.arange(len(flags)) < 104))].sum() <= 2
    clean = synthetic_sample(outliers=())
    assert hampel_flags(clean.P, clean.valid).sum() <= 2


def test_savgol_reduces_noise_and_handles_short():
    rng = np.random.default_rng(0)
    truth = np.stack([np.sin(np.arange(200) / 30)] * 3, 1)
    noisy = truth + rng.normal(scale=0.01, size=truth.shape)
    assert np.abs(savgol_smooth(noisy, 15, 2) - truth).mean() < np.abs(noisy - truth).mean()
    assert savgol_smooth(noisy[:4], 9, 2).shape == (4, 3)


def test_kalman_rts_denoises_fills_and_gates():
    rng = np.random.default_rng(0)
    T = 300
    t = np.arange(T)
    truth = np.stack([0.002 * t, 0.001 * t, 0.4 + 0 * t], 1)
    truth = np.tile(truth, 7)[:, :21]                                   # (T, 21) channels sharing the motion
    y = truth + rng.normal(scale=0.01, size=truth.shape)
    obs = np.ones(T, bool); obs[100:120] = False
    y[200:203] += 0.15
    out = kalman_rts(np.nan_to_num(y), obs, q=1e-7, r=1e-4, gate=4.0)
    assert out.shape == y.shape and np.isfinite(out).all()
    noise_in = np.abs(y[obs] - truth[obs]).mean()
    assert np.abs(out[obs] - truth[obs]).mean() < noise_in
    assert np.abs(out[100:120] - truth[100:120]).mean() < 0.01             # gap filled from both sides
    assert np.abs(out[200:203] - truth[200:203]).max() < 0.05              # outlier rejected by the gate


def test_methods_shapes_and_nan_policy(sample):
    T = len(sample)
    for name, fn in METHODS.items():
        Y = fn(sample)
        assert Y.shape == (T, 63)
        if name == "raw":
            assert np.isnan(Y[~sample.valid]).all()
        else:
            assert np.isfinite(Y).all()
    assert np.allclose(m_raw(sample)[sample.valid], sample.P[sample.valid])


def test_ladder_orders_on_synthetic_data(sample):
    """Outlier gate + interpolation beats nothing on scored frames; smoothing/Kalman improve on that."""
    raw = scored_mpjpe(sample, m_raw(sample))
    hl = scored_mpjpe(sample, m_hampel_linear(sample))
    sg = scored_mpjpe(sample, m_hampel_linear_savgol(sample, sg_window=15))
    kf = scored_mpjpe(sample, m_kalman_rts(sample, q=1e-7, r=1e-4))
    assert hl < raw           # raw is hurt by the 10 cm outlier run; hampel removes it
    assert sg < hl
    assert kf < raw


def test_tune_returns_best_of_grid(samples):
    params, results = tune(samples, "hampel_linear_savgol", grid=dict(win=[15], k=[3.0], floor=[0.02],
                                                                      sg_window=[3, 15], sg_poly=[2]), log=lambda *_: None)
    assert params["sg_window"] == 15                                      # more smoothing wins on white noise
    assert results[0][0] <= results[-1][0]
    assert set(GRIDS) == set(METHODS)


def test_tune_warns_when_optimum_is_on_grid_edge(samples):
    msgs = []
    tune(samples, "hampel_linear_savgol", grid=dict(win=[15], k=[3.0], floor=[0.02], sg_window=[3, 15], sg_poly=[2]),
         log=msgs.append)
    assert any("WARNING" in m and "sg_window" in m for m in msgs)


def _kalman_reference(y, obs, q=1e-5, r=1e-4, gate=4.0, max_rej=5):
    """The original (slower, matrix-form) implementation; the optimised version must match it."""
    T, C = y.shape
    F = np.array([[1.0, 1.0], [0.0, 1.0]]); Q = q * np.array([[0.25, 0.5], [0.5, 1.0]])
    first = int(np.flatnonzero(obs)[0])
    x = np.zeros((C, 2)); x[:, 0] = y[first]
    P = np.eye(2)
    xp, Pp, xf, Pf = [], [], [], []
    rej = 0
    for t in range(T):
        if t > 0:
            x, P = x @ F.T, F @ P @ F.T + Q
        xp.append(x.copy()); Pp.append(P.copy())
        if obs[t]:
            S = P[0, 0] + r
            nu = y[t] - x[:, 0]
            if gate and t > first and rej < max_rej and np.mean(nu[:3] ** 2) / S > gate ** 2:
                rej += 1
            else:
                rej = 0
                K = P[:, 0] / S
                x = x + nu[:, None] * K[None, :]
                P = P - np.outer(K, P[0, :])
        xf.append(x.copy()); Pf.append(P.copy())
    xs = [None] * T
    xs[-1] = xf[-1]
    for t in range(T - 2, -1, -1):
        Cg = Pf[t] @ F.T @ np.linalg.inv(Pp[t + 1])
        xs[t] = xf[t] + (xs[t + 1] - xp[t + 1]) @ Cg.T
    return np.stack([s[:, 0] for s in xs], 0)


import pytest


@pytest.mark.parametrize("params", [dict(), dict(q=1e-7, r=1e-3, gate=3.0), dict(q=1e-4, r=1e-5, gate=0), dict(gate=6.0, max_rej=2)])
def test_fast_kalman_matches_reference(params):
    rng = np.random.default_rng(3)
    T = 400
    y = np.cumsum(rng.normal(scale=0.002, size=(T, 63)), 0) + rng.normal(scale=0.01, size=(T, 63))
    y[120:123] += 0.2                                                      # outlier run (exercises the gate)
    y[300:310] += 0.3                                                      # long run (exercises re-acquisition)
    obs = np.ones(T, bool); obs[0:5] = False; obs[60:90] = False; obs[200:203] = False
    assert np.allclose(kalman_rts(y, obs, **params), _kalman_reference(y, obs, **params), atol=1e-9)

def test_filled_methods_never_extrapolate():
    """Frames before the first and after the last detection are NaN for every method; inside the span everything is filled."""
    import numpy as np
    from conftest import synthetic_sample
    from fyp_humanoid.baselines import m_hampel_linear, m_hampel_linear_savgol, m_kalman_rts, m_raw
    from fyp_humanoid.utils import interp_linear, observed_span
    s = synthetic_sample()
    s.valid[:25] = False; s.valid[270:] = False; s.P[~s.valid] = np.nan
    span = observed_span(s.valid)
    assert span.sum() < len(s) and not span[:25].any() and not span[270:].any()
    for fn in (m_hampel_linear, m_hampel_linear_savgol, m_kalman_rts):
        y = fn(s)
        assert np.isnan(y[~span]).all() and np.isfinite(y[span]).all(), fn.__name__
    ref = interp_linear(np.nan_to_num(s.P), s.valid)
    assert np.allclose(m_hampel_linear(s, floor=10.0)[span], ref[span])         # gate off: inside the span it is plain interpolation
    assert np.isnan(m_raw(s)[~s.valid]).all()