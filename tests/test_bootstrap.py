import numpy as np

from fyp_humanoid.evaluation.bootstrap import bootstrap_ci, summarize


def test_bootstrap_ci_reports_mean_and_reproducible_interval():
    first = bootstrap_ci([1.0, 2.0, 3.0], n=100, seed=7)
    second = bootstrap_ci([1.0, 2.0, 3.0], n=100, seed=7)

    np.testing.assert_allclose(first, second)
    assert first[0] == 2.0
    assert first[1] <= first[0] <= first[2]


def test_summarize_ignores_missing_metric_values():
    summary = summarize(
        [{"all": {"mpjpe_root": 1.0}}, {"all": {"mpjpe_root": 3.0}}],
        n_boot=100,
    )

    assert summary["mpjpe_root"][0] == 2.0
