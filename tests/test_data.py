import numpy as np

from fyp_humanoid.data import AUX_DIM, MIN_VALID, make_sample, make_window, window_starts, sample_batch, make_val_set
from fyp_humanoid.config import TrainConfig
from conftest import synthetic_sample


def test_window_starts_cover_sequence():
    for n, T, stride in [(300, 64, 32), (64, 64, 32), (50, 64, 32), (65, 64, 32), (1000, 64, 32)]:
        starts = window_starts(n, T, stride)
        covered = np.zeros(n, bool)
        for a in starts:
            covered[a:a + T] = True
        assert covered.all() and starts[0] == 0


def test_window_is_centred_and_targets_are_clean(sample):
    w = make_window(sample, 40, 64)
    assert w["x"].shape == (64, 63 + AUX_DIM) and w["gt"].shape == (64, 63)
    assert np.allclose(w["base"][:, :3].mean(0), 0, atol=1e-6)
    assert np.allclose(w["gt"] + w["cen"], np.nan_to_num(sample.G[40:104]), atol=1e-5)


def test_inputs_do_not_depend_on_gt(sample):
    w1 = make_window(sample, 40, 64)
    s2 = synthetic_sample(); s2.G = s2.G + 5.0
    w2 = make_window(s2, 40, 64)
    assert np.array_equal(w1["x"], w2["x"])                               # GT never leaks into the input


def test_padding_masks_loss(sample):
    a = len(sample) - 20
    w = make_window(sample, a, 64)
    assert w["ok"][20:].sum() == 0 and np.isfinite(w["x"]).all()


def test_synthetic_corruption_only_touches_input(sample):
    rng = np.random.default_rng(0)
    clean = make_window(sample, 0, 64)
    cor = make_window(sample, 0, 64, rng, (5, 20), 3, outlier_p=1.0)
    assert np.allclose(clean["gt"] + clean["cen"], cor["gt"] + cor["cen"], atol=1e-5)   # absolute targets unchanged
    assert cor["valid"].sum() <= clean["valid"].sum()
    assert not np.array_equal(clean["x"], cor["x"])


def test_batches_and_val_set_shapes(samples):
    tc = TrainConfig(window=32)
    b = sample_batch(samples, 32, 4, np.random.default_rng(0), tc)
    assert b["x"].shape == (4, 32, 63 + AUX_DIM) and b["ok"].shape == (4, 32)
    v1, v2 = make_val_set(samples, 32, 16, tc), make_val_set(samples, 32, 16, tc)
    assert np.array_equal(v1["x"], v2["x"])                               # fixed validation corruption


def _fake_seq_dict(n=120, detected=100):
    P = np.full((n, 21, 3), np.nan); P[:detected] = np.random.default_rng(0).normal(size=(detected, 21, 3)) * 0.05 + [0, 0, 0.5]
    G = np.random.default_rng(1).normal(size=(n, 21, 3)) * 0.05 + [0, 0, 0.5]
    K = np.array([[724.4, 0, 399.4], [0, 724.3, 294.9], [0, 0, 1.0]])
    z = lambda *s: np.zeros(s)
    return {"left_pred_cam": P, "left_gt_cam": G, "left_box": z(n, 4) + [300, 200, 380, 280], "left_conf": z(n) + 0.9,
            "left_crop_angle": z(n) + 5, "left_n_cands": z(n) + 1, "K": K,
            "meta": {"subject": "s01", "seq": "x_01", "split": "train"}}


def test_make_sample_qa():
    assert make_sample(_fake_seq_dict(detected=100), "left") is not None
    assert make_sample(_fake_seq_dict(detected=MIN_VALID - 1), "left") is None
    s = make_sample(_fake_seq_dict(detected=100), "left")
    assert s.P.shape == (120, 63) and s.loss_ok[:100].all()
