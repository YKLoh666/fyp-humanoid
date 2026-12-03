"""NaN-safe losses on the supervised region in scaled, per-frame units."""

import torch

from .constants import MANO_EDGES


def masked_l1(prediction, target, valid):
    mask = valid & torch.isfinite(target).all(-1) & torch.isfinite(prediction).all(-1)
    p = torch.where(mask[..., None], prediction, torch.zeros_like(prediction))
    g = torch.where(mask[..., None], target, torch.zeros_like(target))
    return (p - g).abs().sum() / (mask.sum() * prediction.shape[-1]).clamp_min(1)


def objective(prediction, target, valid, config):
    valid = valid & torch.isfinite(target).all(-1)
    p = torch.where(valid[..., None], prediction, torch.zeros_like(prediction))
    g = torch.where(valid[..., None], target, torch.zeros_like(target))
    position = masked_l1(p[..., 1:, :], g[..., 1:, :], valid[..., 1:])
    velocity_valid = valid[:, 1:] & valid[:, :-1]
    acceleration_valid = velocity_valid[:, 1:] & velocity_valid[:, :-1]
    velocity = masked_l1(
        torch.diff(p[..., 1:, :], dim=1), torch.diff(g[..., 1:, :], dim=1), velocity_valid[..., 1:]
    )
    acceleration = masked_l1(
        torch.diff(p[..., 1:, :], n=2, dim=1),
        torch.diff(g[..., 1:, :], n=2, dim=1),
        acceleration_valid[..., 1:],
    )
    parent, child = zip(*MANO_EDGES)
    bone_valid = valid[..., list(parent)] & valid[..., list(child)]
    pred_bone = (p[..., list(parent), :] - p[..., list(child), :]).norm(dim=-1)
    gt_bone = (g[..., list(parent), :] - g[..., list(child), :]).norm(dim=-1)
    bone = masked_l1(pred_bone[..., None], gt_bone[..., None], bone_valid)
    parts = {"position": position, "velocity": velocity, "acceleration": acceleration, "bone": bone}
    total = (
        position
        + config.velocity_weight * velocity
        + config.acceleration_weight * acceleration
        + config.bone_weight * bone
    )
    return total, parts
