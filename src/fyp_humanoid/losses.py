"""Training losses for the refiners.

All trajectories are (B, T, 63) = 21 joints x 3 in metres; `ok` is (B, T) with 1 where the frame is scored
(GT finite, hand in/near view, not window padding).

    loss = masked_mpjpe + acc_weight * masked_accel_error        (+ optional res_l2 * mean(residual^2), off by default)

Why two terms. MPJPE alone does not reward smoothing: removing jitter barely changes the position error because the
error is dominated by a slowly varying bias (Savitzky-Golay lowers jitter ~4x at no MPJPE cost). The acceleration term
gives the network a direct reason to remove jitter, but it compares against the GROUND-TRUTH acceleration, not against
zero, so the network is not pushed to over-smooth real motion.
"""
import torch


def masked_mpjpe(pred, gt, ok):
    """Mean over scored frames of the per-frame mean joint distance (metres): the MPJPE the ladder reports.
    (Euclidean distance per joint, not squared; the 1e-12 keeps the gradient finite at zero error.)"""
    B, T, _ = pred.shape
    d = torch.sqrt(((pred - gt).view(B, T, 21, 3) ** 2).sum(-1) + 1e-12).mean(-1)
    return (d * ok).sum() / ok.sum().clamp(min=1)


def masked_accel_error(pred, gt, ok):
    """GT-relative acceleration error (metres / frame^2): mean ||a_pred - a_gt|| over joints and over the frames t
    whose neighbours t-1, t, t+1 are all scored.

    The second difference is linear, so a_pred - a_gt is simply the second difference of the position error
    e = pred - gt:  a_t = e[t+1] - 2 e[t] + e[t-1].  A constant offset or a steady drift in the error therefore costs
    nothing; only jitter in the error does."""
    B, T, _ = pred.shape
    if T < 3:
        return pred.sum() * 0.0
    e = (pred - gt).view(B, T, 21, 3)
    a = e[:, 2:] - 2 * e[:, 1:-1] + e[:, :-2]
    d = torch.sqrt((a ** 2).sum(-1) + 1e-12).mean(-1)               # (B, T-2)
    m = ok[:, 2:] * ok[:, 1:-1] * ok[:, :-2]
    return (d * m).sum() / m.sum().clamp(min=1)


def refiner_loss(pred, gt, ok, acc_weight=1.0, anchor=None, res_l2=0.0):
    """Total training loss and its detached parts {pos, acc} (metres)."""
    pos = masked_mpjpe(pred, gt, ok)
    acc = masked_accel_error(pred, gt, ok)
    total = pos + acc_weight * acc
    if res_l2 > 0 and anchor is not None:
        total = total + res_l2 * ((pred - anchor) ** 2).mean()
    return total, dict(pos=pos.detach(), acc=acc.detach())