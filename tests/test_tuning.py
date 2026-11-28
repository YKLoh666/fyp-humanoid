import numpy as np
import pytest

pytest.importorskip("optuna")
from fyp_humanoid.baselines import METHODS
from fyp_humanoid.tuning import DEFAULTS, SPACES, _Scorer, _edge_warnings, subsample_samples, tune_search
from conftest import synthetic_sample


def _many(n=12):
    return [synthetic_sample(seed=i, subject=f"s0{1 + i % 4}", seq=f"q{i}", side=("left", "right")[i % 2]) for i in range(n)]


def test_subsample_is_stratified_deterministic_and_bounded():
    ss = _many(12)
    a, b = subsample_samples(ss, 8, seed=1), subsample_samples(ss, 8, seed=1)
    assert [s.key for s in a] == [s.key for s in b] and len(a) == 8
    assert {s.subject for s in a} == {"s01", "s02", "s03", "s04"}                # every subject represented
    assert len(subsample_samples(ss, None)) == 12 and len(subsample_samples(ss, 99)) == 12


def test_defaults_lie_inside_the_search_spaces_and_match_method_signatures():
    import inspect
    for name, d in DEFAULTS.items():
        assert set(d) == set(SPACES[name]) == set(inspect.signature(METHODS[name]).parameters) - {"s"}
        for k, (kind, lo, hi) in SPACES[name].items():
            assert lo <= d[k] <= hi, (name, k)


def test_parallel_scoring_matches_serial():
    ss = _many(8)
    p = dict(q=1e-6, r=1e-4, gate=4.0)
    s1, s2 = _Scorer(ss, 1), _Scorer(ss, 2)
    try:
        assert np.isclose(s1("kalman_rts", p), s2("kalman_rts", p))
    finally:
        s1.close(); s2.close()


def test_search_never_worse_than_defaults_and_respects_fixed():
    ss = _many(8)
    msgs = []
    best, trials, summ = tune_search(ss, "hampel_linear_savgol", n_trials=14, subsample=6, n_jobs=1, log=msgs.append,
                                     fixed=dict(win=15, k=3.0, floor=0.02))
    assert (best["win"], best["k"], best["floor"]) == (15, 3.0, 0.02)
    assert 5 <= best["sg_window"] <= 51 and best["sg_window"] % 2 == 1 and 2 <= best["sg_poly"] <= 4
    assert summ["subsample_best"] <= summ["full_dev_default"] + 1e-6 or summ["full_dev_best"] <= summ["full_dev_default"] + 1e-6
    assert trials.value.is_monotonic_increasing and len(trials) <= 14


def test_search_on_kalman_improves_on_default_with_two_workers():
    ss = _many(8)
    best, _, summ = tune_search(ss, "kalman_rts", n_trials=16, subsample=6, n_jobs=2, log=lambda *_: None)
    assert summ["full_dev_best"] <= summ["full_dev_default"] + 1e-9
    assert all(SPACES["kalman_rts"][k][1] <= best[k] <= SPACES["kalman_rts"][k][2] for k in best)


def test_edge_warning_flags_values_at_the_range_bounds():
    w = _edge_warnings(dict(q=1.0001e-9, r=1e-4, gate=6.0), SPACES["kalman_rts"], {})
    assert len(w) == 1 and "q=" in w[0]
    assert _edge_warnings(dict(q=1e-5, r=1e-4, gate=6.0), SPACES["kalman_rts"], {}) == []