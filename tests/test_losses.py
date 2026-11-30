import numpy as np
import pytest
import torch

from fyp_humanoid.losses import masked_accel_error, masked_mpjpe, refiner_loss


def _rand(B=3, T=20, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, 63, generator=g) * 0.02, torch.randn(B, T, 63, generator=g) * 0.02


def test_accel_error_is_zero_for_perfect_prediction():
    _, gt = _rand()
    assert masked_accel_error(gt.clone(), gt, torch.ones(3, 20)).item() < 1e-5


def test_accel_error_ignores_constant_offset_and_linear_drift_in_the_error():
    """Only JITTER in the error is penalised: a bias that is constant or drifts steadily has zero second difference."""
    _, gt = _rand()
    ok = torch.ones(3, 20)
    t = torch.arange(20.0).view(1, 20, 1)
    assert masked_accel_error(gt + 0.05, gt, ok).item() < 1e-5
    assert masked_accel_error(gt + 0.003 * t, gt, ok).item() < 1e-5
    assert masked_mpjpe(gt + 0.05, gt, ok).item() > 0.05           # ... even though MPJPE sees the bias


def test_accel_error_is_gt_relative_not_absolute():
    """Matching the GT's own acceleration costs nothing: a jittery GT does not push the prediction to be smoother."""
    jittery_gt = torch.randn(1, 20, 63) * 0.01
    ok = torch.ones(1, 20)
    assert masked_accel_error(jittery_gt.clone(), jittery_gt, ok).item() < 1e-5
    assert masked_accel_error(torch.zeros(1, 20, 63), jittery_gt, ok).item() > 1e-3     # over-smoothing IS penalised


def test_accel_error_matches_a_numpy_reference():
    pred, gt = _rand()
    ok = (torch.rand(3, 20) > 0.25).float()
    p, g, o = pred.numpy().reshape(3, 20, 21, 3), gt.numpy().reshape(3, 20, 21, 3), ok.numpy()
    a = (p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]) - (g[:, 2:] - 2 * g[:, 1:-1] + g[:, :-2])
    d = np.linalg.norm(a, axis=-1).mean(-1)
    m = o[:, 2:] * o[:, 1:-1] * o[:, :-2]
    assert masked_accel_error(pred, gt, ok).item() == pytest.approx((d * m).sum() / m.sum(), rel=1e-4)


def test_accel_error_only_uses_consecutive_scored_triples():
    pred, gt = torch.zeros(1, 6, 63), torch.zeros(1, 6, 63)
    pred[0, 3] = 1.0                                               # a spike at frame 3
    assert masked_accel_error(pred, gt, torch.ones(1, 6)).item() > 0
    ok = torch.tensor([[1.0, 1.0, 1.0, 0.0, 1.0, 1.0]])            # frame 3 unscored -> every triple containing it is skipped
    assert masked_accel_error(pred, gt, ok).item() < 1e-5


def test_accel_error_gradient_flows_and_short_windows_are_safe():
    pred, gt = _rand()
    pred.requires_grad_(True)
    masked_accel_error(pred, gt, torch.ones(3, 20)).backward()
    assert pred.grad.abs().sum() > 0
    assert masked_accel_error(torch.zeros(1, 2, 63), torch.zeros(1, 2, 63), torch.ones(1, 2)).item() == 0.0


def test_refiner_loss_combines_parts():
    pred, gt = _rand()
    ok = torch.ones(3, 20)
    total, parts = refiner_loss(pred, gt, ok, acc_weight=2.0)
    assert total.item() == pytest.approx(parts["pos"].item() + 2.0 * parts["acc"].item(), rel=1e-5)
    only_pos, _ = refiner_loss(pred, gt, ok, acc_weight=0.0)
    assert only_pos.item() == pytest.approx(masked_mpjpe(pred, gt, ok).item(), rel=1e-5)
    with_res, _ = refiner_loss(pred, gt, ok, 0.0, anchor=torch.zeros_like(pred), res_l2=1.0)
    assert with_res.item() > only_pos.item()                       # the optional residual penalty is only active when asked for