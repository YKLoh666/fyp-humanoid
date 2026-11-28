import numpy as np
import pytest

from fyp_humanoid.data import AUX_DIM, Sample


def synthetic_sample(T=300, seed=0, noise=0.005, outliers=((100, 104),), gaps=((150, 160),), far_gap=(250, 290),
                     subject="s01", seq="box_use_01", side="right"):
    """Smooth wrist trajectory + fixed hand shape. P = GT + noise, with outlier runs (10 cm) and gaps.
    The far gap is out of view: GT exists but loss_ok is False there."""
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    wrist = np.stack([0.05 * np.sin(t / 40), 0.03 * np.cos(t / 55), 0.45 + 0.04 * np.sin(t / 70)], 1)
    shape = np.random.default_rng(1).normal(scale=0.03, size=(21, 3))
    shape[0] = 0
    G3 = wrist[:, None] + shape[None] + 0.004 * np.sin(t / 9)[:, None, None]
    P3 = G3 + rng.normal(scale=noise, size=G3.shape)
    valid = np.ones(T, bool)
    for a, b in outliers:
        P3[a:b] += np.array([0.10, 0.0, 0.0])
    for a, b in (*gaps, far_gap):
        valid[a:b] = False
    P3[~valid] = np.nan
    loss_ok = np.ones(T, bool)
    loss_ok[far_gap[0]:far_gap[1]] = False
    aux = np.zeros((T, AUX_DIM)); aux[:, 0] = valid; aux[:, 1] = np.where(valid, 0.9, 0.0)
    return Sample(P=P3.reshape(T, 63), valid=valid, aux=aux, G=G3.reshape(T, 63), loss_ok=loss_ok,
                  subject=subject, seq=seq, side=side, split="train")


@pytest.fixture
def sample():
    return synthetic_sample()


@pytest.fixture
def samples():
    return [synthetic_sample(seed=i, subject=f"s0{1 + i % 3}", seq=f"seq_{i}", side=("left", "right")[i % 2])
            for i in range(6)]
