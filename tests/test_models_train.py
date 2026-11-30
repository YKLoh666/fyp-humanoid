import numpy as np
import pytest
import torch

from fyp_humanoid.config import TrainConfig
from fyp_humanoid.baselines import m_hampel_linear
from fyp_humanoid.data import AUX_DIM
from fyp_humanoid.models import FCRefiner, TransformerRefiner, build_model, count_params
from fyp_humanoid.train import D_IN, load_checkpoint, masked_mpjpe, refine_sample, save_checkpoint, train_model, val_loss, val_metrics
from fyp_humanoid.data import make_val_set

TC = TrainConfig(window=32, stride=16, batch=16, steps=250, eval_every=50, patience=100, d_model=64, layers=2,
                 fc_hidden=128, warmup=20, lr=1e-3)


@pytest.mark.parametrize("name", ["fc", "transformer"])
def test_untrained_model_equals_baseline_and_shapes(name):
    m = build_model(name, TC, D_IN).eval()
    x, base = torch.randn(4, 32, D_IN), torch.randn(4, 32, 63)
    out = m(x, base)
    assert out.shape == (4, 32, 63) and torch.allclose(out, base)             # zero-initialised head
    assert count_params(m) > 0


def test_gradients_flow_after_first_step():
    m = TransformerRefiner(32, D_IN, 64, 2, 4)
    x, base, gt = torch.randn(2, 32, D_IN), torch.randn(2, 32, 63), torch.randn(2, 32, 63)
    masked_mpjpe(m(x, base), gt, torch.ones(2, 32)).backward()
    assert m.head[-1].weight.grad.abs().sum() > 0


def test_fc_rejects_wrong_window():
    with pytest.raises(AssertionError):
        FCRefiner(32, D_IN)(torch.zeros(1, 16, D_IN), torch.zeros(1, 16, 63))


def test_masked_loss_ignores_unscored_frames():
    pred, gt = torch.zeros(1, 4, 63), torch.zeros(1, 4, 63)
    pred[0, 2:] = 1.0
    ok = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    assert masked_mpjpe(pred, gt, ok).item() < 1e-5


@pytest.mark.parametrize("name", ["fc", "transformer"])
def test_training_beats_interpolation_on_synthetic_data(name, samples, tmp_path):
    """Batch matters: with the acceleration term on, the FC stayed at its starting point at batch 16-32 (its gradient is noisy
    and the FC cannot reduce it), and learns at 128. The transformer already learns at 64."""
    train, val = samples[:4], samples[4:]
    tc = TC.replace(batch={"fc": 128, "transformer": 64}[name])
    model, hist, base_val = train_model(name, train, val, tc, log=lambda *_: None)
    assert len(hist) >= 3
    assert hist[-1]["val"] < base_val                                          # learned correction improves on interpolation
    ck = tmp_path / "m.pt"
    save_checkpoint(model, name, tc, ck)
    model2, tc2, _ = load_checkpoint(ck)
    s = val[0]
    assert np.allclose(refine_sample(model, s, tc), refine_sample(model2, s, tc2), atol=1e-5, equal_nan=True)


def test_refine_sample_untrained_reproduces_observed_frames(sample):
    m = build_model("transformer", TC, D_IN).eval()
    out = refine_sample(m, sample, TC)
    assert out.shape == (len(sample), 63) and np.isfinite(out).all()
    assert np.allclose(out[sample.valid], sample.P[sample.valid], atol=1e-5)  # zero residual -> keeps detections


def test_refine_short_sequence():
    from conftest import synthetic_sample
    s = synthetic_sample(T=20, gaps=(), outliers=(), far_gap=(5, 8))
    out = refine_sample(build_model("fc", TC, D_IN).eval(), s, TC)
    assert out.shape == (20, 63) and np.isfinite(out).all()


# ---------------------------------------------------------------- gap_mode: interp vs mask_token
def _batch(valid_frac=0.7, B=2, T=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    x, base = torch.randn(B, T, D_IN, generator=g), torch.randn(B, T, 63, generator=g)
    x[..., 63] = (torch.rand(B, T, generator=g) < valid_frac).float()               # the observed flag
    return x, base


@pytest.mark.parametrize("name", ["fc", "transformer"])
def test_mask_token_untrained_model_returns_detections_on_observed_frames_and_zero_in_gaps(name):
    m = build_model(name, TC.replace(gap_mode="mask_token"), D_IN).eval()
    x, base = _batch()
    out, obs = m(x, base), x[..., 63:64] > 0.5
    assert torch.allclose(out, base * obs) and torch.allclose(m.anchor(x, base), base * obs)
    assert (out[~obs.squeeze(-1)] == 0).all() and obs.any() and (~obs).any()


def _randomise(m):
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05) if p.dim() > 1 else torch.nn.init.normal_(p, std=0.05)


@pytest.mark.parametrize("name", ["fc", "transformer"])
def test_mask_token_model_ignores_the_values_in_gap_frames(name):
    """In mask_token mode the interpolated numbers in gaps are replaced by the learned token, so they cannot influence
    the output; in interp mode they do (that is the point of that mode)."""
    x, base = _batch()
    x2 = x.clone()
    gap = x[..., 63] < 0.5
    x2[..., :63][gap] += 5.0
    for mode, same in (("mask_token", True), ("interp", False)):
        torch.manual_seed(0)
        m = build_model(name, TC.replace(gap_mode=mode), D_IN).eval()
        _randomise(m)
        assert torch.allclose(m(x, base), m(x2, base), atol=1e-5) == same, mode


def test_only_mask_token_models_have_the_token_so_old_checkpoints_still_load():
    a = build_model("transformer", TC, D_IN); b = build_model("transformer", TC.replace(gap_mode="mask_token"), D_IN)
    assert "tok" not in a.state_dict() and "tok" in b.state_dict()
    with pytest.raises(ValueError):
        build_model("fc", TC.replace(gap_mode="nonsense"), D_IN)


@pytest.mark.parametrize("name", ["fc", "transformer"])
def test_zero_aux_inputs_silences_detector_features_but_keeps_positions_and_flag(name):
    torch.manual_seed(0)
    m = build_model(name, TC, D_IN).eval()
    _randomise(m)
    m.zero_aux_inputs()
    x, base = _batch()
    for cols, changes in ((slice(64, 70), False), (slice(63, 64), True), (slice(0, 63), True)):   # (conf..ncands) / flag / positions
        x2 = x.clone(); x2[..., cols] += 1.0
        assert (not torch.allclose(m(x, base), m(x2, base), atol=1e-6)) == changes


@pytest.mark.parametrize("name", ["fc", "transformer"])
def test_mask_token_training_learns_to_fill_gaps_and_roundtrips(name, samples, tmp_path):
    tc = TC.replace(gap_mode="mask_token")
    model, hist, base_val = train_model(name, samples[:4], samples[4:], tc, log=lambda *_: None)
    assert hist[-1]["val_obj"] < hist[0]["val_obj"]                            # learning moved it away from the untrained start
    s = samples[4]
    out = refine_sample(model, s, tc)
    assert out.shape == (len(s), 63) and np.isfinite(out).all()
    ck = tmp_path / "m.pt"; save_checkpoint(model, name, tc, ck)
    model2, tc2, _ = load_checkpoint(ck)
    assert tc2.gap_mode == "mask_token" and np.allclose(out, refine_sample(model2, s, tc2), atol=1e-5)


# ---------------------------------------------------------------- loss weights and pretraining
def test_validation_objective_is_position_plus_weighted_acceleration(samples):
    val = make_val_set(samples[:2], TC.window, TC.window // 2, TC)
    m1, m2 = val_metrics(None, val, "cpu", 1.0), val_metrics(None, val, "cpu", 3.0)
    assert m1["obj"] == pytest.approx(m1["pos"] + m1["acc"]) and m2["obj"] == pytest.approx(m2["pos"] + 3 * m2["acc"])
    assert m1["pos"] == pytest.approx(val_loss(None, val, "cpu"))


def test_acceleration_weight_makes_the_trained_model_smoother(samples):
    """Same data, same seed; only the acceleration weight differs. The model trained with the term should have lower
    GT-relative acceleration error on validation windows than the one trained without, and clearly lower than raw
    interpolation. (Transformer: the FC cannot represent per-frame noise removal through its small hidden layer, see
    docs/MODELS.md.)"""
    val = make_val_set(samples[4:], TC.window, TC.window // 2, TC)
    interp_acc = val_metrics(None, val, "cpu", 0.0)["acc"]
    accs = {}
    for w in (0.0, 5.0):
        model, _, _ = train_model("transformer", samples[:4], samples[4:], TC.replace(acc_weight=w, steps=300, patience=100),
                                  log=lambda *_: None)
        accs[w] = val_metrics(model, val, "cpu", 0.0)["acc"]
    assert accs[5.0] < accs[0.0] and accs[5.0] < 0.9 * interp_acc


@pytest.mark.parametrize("name", ["fc", "transformer"])
def test_pretraining_on_masked_gt_then_finetuning(name, samples, tmp_path):
    tc = TC.replace(pretrain_steps=100, steps=100, eval_every=25, patience=100)
    logs = []
    model, hist, base_val = train_model(name, samples[:4], samples[4:], tc, log=logs.append)
    assert [h["phase"] for h in hist][:1] == ["pretrain"] and hist[-1]["phase"] == "finetune"
    assert sum(h["phase"] == "pretrain" for h in hist) == 4 and sum(h["phase"] == "finetune" for h in hist) == 4
    assert any("pretrain" in str(l) for l in logs)
    assert all("wilor_val_obj" in h for h in hist if h["phase"] == "pretrain")               # WiLoR validation is monitored ...
    assert not any("wilor_val_obj" in h for h in hist if h["phase"] == "finetune")           # ... only while pretraining
    val = make_val_set(samples[4:], tc.window, tc.window // 2, tc)
    best_seen = min(h["val_obj"] for h in hist if h["phase"] == "finetune") / 100
    assert val_metrics(model, val, "cpu", tc.acc_weight)["obj"] <= best_seen + 1e-6     # the best weights were restored
    out = refine_sample(model, samples[4], tc)
    assert np.isfinite(out).all()
    ck = tmp_path / "m.pt"; save_checkpoint(model, name, tc, ck)
    assert load_checkpoint(ck)[1].pretrain_steps == 100


def test_checkpoint_saved_before_the_refactor_still_loads(tmp_path):
    """Older checkpoints have no gap_mode / acc_weight / pretrain_steps in their config; they must load as plain 'interp' models."""
    import torch as _t
    m = build_model("transformer", TC, D_IN)
    ck = tmp_path / "old.pt"
    save_checkpoint(m, "transformer", TC, ck)
    d = _t.load(ck, weights_only=False)
    for k in ("gap_mode", "acc_weight", "pretrain_steps"):
        d["tc"].pop(k)
    _t.save(d, ck)
    m2, tc2, _ = load_checkpoint(ck)
    assert tc2.gap_mode == "interp" and tc2.pretrain_steps == 0
    x, base = _batch()
    assert torch.allclose(m2(x, base), base)


def test_pretraining_early_stops_on_masked_gt_of_the_validation_subject_and_restores_the_best(samples):
    import numpy as np
    from fyp_humanoid.data import gt_pretrain_samples
    from fyp_humanoid.train import _pretrain
    tc = TC.replace(pretrain_steps=400, eval_every=20, patience=2)
    torch.manual_seed(0)
    model = build_model("transformer", tc, D_IN)
    val = make_val_set(samples[4:], tc.window, tc.window // 2, tc)
    base = val_metrics(None, val, "cpu", tc.acc_weight)
    hist = _pretrain(model, samples[:4], samples[4:], val, base, tc, np.random.default_rng(0), "cpu", lambda *_: None)
    assert hist and all(h["phase"] == "pretrain" for h in hist)
    assert len(hist) < 400 // 20                                                    # patience 2 stopped it before the step cap
    pval = make_val_set(gt_pretrain_samples(samples[4:]), tc.window, tc.window // 2, tc.replace(synthetic=True, outlier_p=0.0))   # GT is always masked
    best = min(h["val_obj"] for h in hist) / 100
    assert val_metrics(model, pval, "cpu", tc.acc_weight)["obj"] <= best + 1e-6     # weights restored to the best masked-GT val
    assert hist[0]["baseline_obj"] == pytest.approx(val_metrics(None, pval, "cpu", tc.acc_weight)["obj"] * 100)  # judged against interpolation on masked GT, not on WiLoR


@pytest.mark.parametrize("name", ["fc", "transformer"])
def test_refine_sample_never_extrapolates_and_untrained_model_reproduces_interpolation_inside_the_span(name, sample):
    """Through the whole machinery (windows, per-window spans, overlap-add, fallback), an untrained interp-mode model must
    return exactly the linear interpolation between the first and last detection, and NaN outside it, even with a
    gap far longer than a window."""
    from fyp_humanoid.utils import interp_linear, observed_span
    s = sample
    s.valid[:25] = False; s.valid[270:] = False; s.valid[60:130] = False            # leading, trailing, and a 70-frame gap (window is 32)
    s.P[~s.valid] = np.nan
    span = observed_span(s.valid)
    out = refine_sample(build_model(name, TC, D_IN).eval(), s, TC)
    assert np.isnan(out[~span]).all() and np.isfinite(out[span]).all()
    assert np.allclose(out[span], interp_linear(np.nan_to_num(s.P), s.valid)[span], atol=1e-5)


def test_fc_checkpoint_saved_before_layernorm_was_added_still_loads(tmp_path):
    """An FC trained before the LayerNorm change has a different set of layers and no 'fc_norm' in its config."""
    import torch as _t
    legacy = build_model("fc", TC.replace(fc_norm=False), D_IN)
    ck = tmp_path / "old_fc.pt"
    save_checkpoint(legacy, "fc", TC.replace(fc_norm=False), ck)
    d = _t.load(ck, weights_only=False)
    for k in ("fc_norm", "gap_mode", "acc_weight", "pretrain_steps", "synthetic", "acc_ramp"):
        d["tc"].pop(k)
    _t.save(d, ck)
    m, tc2, _ = load_checkpoint(ck)
    assert tc2.fc_norm is False and not any(isinstance(l, _t.nn.LayerNorm) for l in m.net)
    x, base = _batch()
    assert _t.allclose(m(x, base), base)


def test_fc_checkpoint_from_before_layernorm_still_loads(tmp_path):
    """FC checkpoints trained before the FC got LayerNorm have no fc_norm key and no norm layers; they must load unchanged."""
    import torch as _t
    tc_old = TC.replace(fc_norm=False)
    m = build_model("fc", tc_old, D_IN)
    for p in m.parameters():
        _t.nn.init.normal_(p, std=0.05)
    ck = tmp_path / "old_fc.pt"
    save_checkpoint(m, "fc", tc_old, ck)
    d = _t.load(ck, weights_only=False); d["tc"].pop("fc_norm"); _t.save(d, ck)
    m2, tc2, _ = load_checkpoint(ck)
    x, base = _batch()
    assert tc2.fc_norm is False and _t.allclose(m.eval()(x, base), m2(x, base), atol=1e-6)