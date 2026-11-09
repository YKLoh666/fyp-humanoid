from __future__ import annotations

import numpy as np


def bootstrap_ci(values, n: int = 2000, alpha: float = 0.05, seed: int = 0):
    """(mean, lo, hi) of the mean over `values` (one entry per sequence), NaNs dropped."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))



def summarize(results: list[dict], side: str = "all", n_boot: int = 2000) -> dict[str, tuple[float, float, float]]:
    """Return mean and bootstrap 95% CI for each metric across sequences."""
    if not results:
        return {}
    keys = {key for result in results if side in result for key in result[side]}
    return {key: bootstrap_ci([result[side].get(key, np.nan) for result in results if side in result], n=n_boot) for key in keys}
