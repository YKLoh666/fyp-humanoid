import numpy as np

from fyp_humanoid.utils import mask_outside_span, observed_span
from fyp_humanoid.config import TrainConfig
from fyp_humanoid.data import AUX_DIM, MIN_VALID, gt_pretrain_samples, make_sample, make_window, window_starts, sample_batch, make_val_set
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


def test_detection_with_hand_out_of_view_is_not_scored():
    """A detection while the GT wrist is far outside the image (e.g. a spurious far-away detection) must not be
    scored or trained on; in-view detected frames and in-view undetected frames still are."""
    d = _fake_seq_dict(detected=100)
    G = d["left_gt_cam"].copy()
    G[10:20, 0] = [3.0, 0.0, 0.1]          # wrist 3 m to the side at 10 cm depth: far outside the image
    d["left_gt_cam"] = G
    s = make_sample(d, "left")
    assert s.valid[10:20].all() and not s.loss_ok[10:20].any()
    assert s.loss_ok[:10].all() and s.loss_ok[20:100].all()


def test_depth_gate_drops_far_detections():
    """Opt-in gate: a detection with the wrist 3.5 m from the camera becomes a gap and does not count towards QA."""
    d = _fake_seq_dict(detected=100)
    P = d["left_pred_cam"].copy()
    P[30:33] += [0, 0, 3.0]                       # three spurious far detections
    d["left_pred_cam"] = P
    assert make_sample(d, "left").valid[30:33].all()                        # off by default: raw stays raw
    s = make_sample(d, "left", max_depth=1.5)
    assert not s.valid[30:33].any() and np.isnan(s.P[30:33]).all() and (s.aux[30:33] == 0).all()
    assert s.valid[:30].all() and s.valid[33:100].all()
    assert make_sample(d, "left", max_depth=np.inf).valid[30:33].all()      # the diagnostic can still see them
    assert make_sample(_fake_seq_dict(detected=MIN_VALID + 2), "left") is not None
    d2 = _fake_seq_dict(detected=MIN_VALID + 2); P2 = d2["left_pred_cam"].copy(); P2[:5] += [0, 0, 3.0]; d2["left_pred_cam"] = P2
    assert make_sample(d2, "left", max_depth=1.5) is None        # 52 detected - 5 rejected < MIN_VALID


def test_synthetic_gap_frames_carry_no_detection_features():
    """A synthetic gap must look like a real undetected frame (all aux zero). Before this check, the hidden frame's
    box/confidence stayed in the input, which told the network where the hand was inside the gap in training only."""
    s = synthetic_sample()
    s.aux[:, 1:] = 0.7 * s.valid[:, None]                                    # real detections have non-zero features
    rng = np.random.default_rng(0)
    for seed in range(20):
        w = make_window(s, 0, 64, np.random.default_rng(seed), gap_len=(10, 20), n_gaps=1)
        hidden = ~w["valid"] & s.valid[:64]                                   # frames hidden by the synthetic gap
        if hidden.any():
            assert (w["x"][hidden, 63] == 0).all() and (w["x"][hidden, 64:] == 0).all()
            seen = w["valid"]
            assert (w["x"][seen, 64:] == 0.7).all()                           # observed frames keep their features
            return
    raise AssertionError("no synthetic gap was drawn")


def test_gt_pretrain_samples_use_ground_truth_as_input():
    s = synthetic_sample()
    P0, valid0, aux0 = s.P.copy(), s.valid.copy(), s.aux.copy()
    (g,) = gt_pretrain_samples([s])
    assert np.array_equal(g.valid, s.loss_ok)                                 # detected = hand in/near view
    assert np.array_equal(g.P[g.valid], s.G[g.valid]) and np.isnan(g.P[~g.valid]).all()
    assert (g.aux[:, 1:] == 0).all() and np.array_equal(g.aux[:, 0], g.valid)  # no detector features for GT
    assert np.array_equal(g.G, s.G, equal_nan=True) and np.array_equal(g.loss_ok, s.loss_ok)   # targets unchanged
    assert np.array_equal(s.P, P0, equal_nan=True) and np.array_equal(s.valid, valid0) and np.array_equal(s.aux, aux0)  # original untouched
    w = make_window(g, 10, 64, np.random.default_rng(1), gap_len=(5, 10), n_gaps=1)
    assert np.isfinite(w["x"]).all()


def test_gt_pretrain_drops_hands_that_are_rarely_in_view():
    s = synthetic_sample()
    s.loss_ok[:] = False; s.loss_ok[:MIN_VALID - 1] = True
    assert gt_pretrain_samples([s]) == []


# ---------------------------------------------------------------- no extrapolation
def test_observed_span_and_mask_outside_span():
    v = np.array([0, 0, 1, 0, 1, 1, 0, 0], bool)
    assert observed_span(v).tolist() == [False, False, True, True, True, True, False, False]
    assert not observed_span(np.zeros(5, bool)).any()
    Y = np.arange(16.0).reshape(8, 2)
    out = mask_outside_span(Y, v)
    assert np.isnan(out[[0, 1, 6, 7]]).all() and (out[2:6] == Y[2:6]).all() and not np.isnan(Y).any()    # input untouched


def test_frames_before_the_first_and_after_the_last_detection_are_never_scored():
    d = _fake_seq_dict(n=200, detected=0)
    P = np.full((200, 21, 3), np.nan); P[30:150] = np.random.default_rng(0).normal(size=(120, 21, 3)) * 0.05 + [0, 0, 0.5]
    d["left_pred_cam"] = P
    s = make_sample(d, "left")
    assert not s.loss_ok[:30].any() and s.loss_ok[30:150].all() and not s.loss_ok[150:].any()   # GT is in view there, still excluded


def test_window_loss_is_restricted_to_the_windows_observed_span():
    s = synthetic_sample()
    s.valid[:10] = False; s.P[:10] = np.nan                                    # window leads with a gap
    s.valid[54:64] = False; s.P[54:64] = np.nan                                # ... and ends with one
    w = make_window(s, 0, 64)
    assert w["span"].tolist() == [False] * 10 + [True] * 44 + [False] * 10
    assert (w["ok"][:10] == 0).all() and (w["ok"][54:64] == 0).all() and (w["ok"][10:54] == 1).all()
    assert not make_window(synthetic_sample(), 100, 8, outlier_p=0.0)["ok"].sum() == 0    # an ordinary window still trains


def test_synthetic_gaps_never_touch_the_window_edges():
    s = synthetic_sample()
    assert s.valid[:64].all()
    for seed in range(300):
        w = make_window(s, 0, 64, np.random.default_rng(seed), gap_len=(1, 60), n_gaps=2)
        assert w["valid"][0] and w["valid"][63], seed                          # always an observed frame on each side


def test_training_and_validation_windows_are_real_unless_synthetic_is_switched_on():
    S = [synthetic_sample(seed=i, seq=f"q{i}") for i in range(3)]
    kw = dict(window=32, n_gaps=2, gap_len=(5, 10), outlier_p=0.5)
    real, syn = TrainConfig(synthetic=False, **kw), TrainConfig(synthetic=True, **kw)
    v = make_val_set(S, 32, 32, real)
    assert (v["x"][0, :, 63] == S[0].valid[:32]).all()                         # the flag is the real detection pattern, untouched
    assert (make_val_set(S, 32, 32, syn)["x"][:, :, 63] != v["x"][:, :, 63]).any()
    b = sample_batch(S, 32, 24, np.random.default_rng(0), real)
    b2 = sample_batch(S, 32, 24, np.random.default_rng(0), syn)
    assert b["x"].shape == b2["x"].shape and (b["x"] != b2["x"]).any()