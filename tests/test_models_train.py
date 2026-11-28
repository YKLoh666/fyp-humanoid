import numpy as np
import pytest
import torch

from fyp_humanoid.config import TrainConfig
from fyp_humanoid.baselines import m_hampel_linear
from fyp_humanoid.data import AUX_DIM
from fyp_humanoid.models import FCRefiner, TransformerRefiner, build_model, count_params
from fyp_humanoid.train import D_IN, load_checkpoint, masked_mpjpe, refine_sample, save_checkpoint, train_model, val_loss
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
def test_training_beats_interpolation_on_synthetic_corruption(name, samples, tmp_path):
    train, val = samples[:4], samples[4:]
    model, hist, base_val = train_model(name, train, val, TC, log=lambda *_: None)
    assert len(hist) >= 3
    assert hist[-1]["val"] < base_val                                          # learned correction improves on interpolation
    ck = tmp_path / "m.pt"
    save_checkpoint(model, name, TC, ck)
    model2, tc2, _ = load_checkpoint(ck)
    s = val[0]
    assert np.allclose(refine_sample(model, s, TC), refine_sample(model2, s, tc2), atol=1e-5)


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
