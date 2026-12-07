"""ResidualSAC (SAC for a residual on top of a baseline) and the residual policy initialisation.

The OakInk residual-grasp training command that also lived here (``python -m rl.train_sac``) was split
out on 2026-12-07 into ``rl/train_oakink_residual.py``, now in ``recycle_bin/`` with that experiment.
"""

from __future__ import annotations

from typing import Any

import torch
from stable_baselines3 import SAC


class ResidualSAC(SAC):
    """SAC with two options for learning a residual on top of a fragile baseline.

    ``warmup_actions="policy"``: Stable-Baselines3 fills the first
    ``learning_starts`` steps with actions drawn uniformly from the action
    space. The reference grasp drops the bottle under such noise, so those
    episodes would all fail; acting with the current (zero-initialised,
    low-noise) policy fills the replay buffer from near-baseline episodes
    instead. Gradient updates still wait for ``learning_starts`` steps.

    ``actor_learning_starts``: the actor's learning rate is held at zero until
    this many timesteps, so only the critic (and the entropy coefficient) is
    trained on near-baseline data at first. Without it, Adam moves the
    zero-initialised output layer by about one learning rate per step in the
    direction of an untrained critic's gradient, and the residual saturates
    within a few hundred updates. This is the critic burn-in of Johannink et
    al., "Residual Reinforcement Learning for Robot Control" (ICRA 2019).

    ``actor_learning_rate_scale``: multiplies the actor's learning rate (the
    critic and entropy coefficient keep the full rate). A burn-in alone is not
    enough: the critic has only seen small exploration around zero residual,
    its action gradient is weak and noisy, and Adam turns even a weak
    gradient into full-size steps, so the residual still saturated within
    about 2,000 actor updates. A slower actor drifts slowly enough for the
    critic to learn what each change does before the next one.

    ``entropy_learning_rate_scale``: multiplies the entropy coefficient's
    learning rate; 0 keeps it where it starts. For a warm start (fine-tuning a
    trained policy, ``sac.init_from``): with the actor held still by
    ``actor_learning_starts``, nothing balances the automatic tuning, and Adam
    walked the coefficient from 0.0135 to 0.0001 in 20k steps (bottle chain v2,
    2026-12-05). The released actor then dropped its exploration and collapsed
    (success 60% -> 12%), and the coefficient overshot to 0.035.

    With the defaults all options are inactive. Saved models load with plain
    ``SAC.load``.
    """

    def __init__(
        self,
        *args: Any,
        warmup_actions: str = "uniform",
        actor_learning_starts: int = 0,
        actor_learning_rate_scale: float = 1.0,
        entropy_learning_rate_scale: float = 1.0,
        **kwargs: Any,
    ) -> None:
        if warmup_actions not in {"uniform", "policy"}:
            raise ValueError("warmup_actions must be 'uniform' or 'policy'")
        if actor_learning_starts < 0:
            raise ValueError("actor_learning_starts must be nonnegative")
        if not 0.0 < actor_learning_rate_scale <= 1.0:
            raise ValueError("actor_learning_rate_scale must be in (0, 1]")
        if not 0.0 <= entropy_learning_rate_scale <= 1.0:
            raise ValueError("entropy_learning_rate_scale must be in [0, 1]")
        self.entropy_learning_rate_scale = float(entropy_learning_rate_scale)
        self.warmup_actions = warmup_actions
        self.actor_learning_starts = int(actor_learning_starts)
        self.actor_learning_rate_scale = float(actor_learning_rate_scale)
        super().__init__(*args, **kwargs)

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if self.warmup_actions == "policy":
            learning_starts = 0
        return super()._sample_action(learning_starts, action_noise, n_envs)

    def _update_learning_rate(self, optimizers) -> None:
        super()._update_learning_rate(optimizers)
        if self.num_timesteps < self.actor_learning_starts:
            scale = 0.0
        else:
            scale = self.actor_learning_rate_scale
        if scale != 1.0:
            for group in self.actor.optimizer.param_groups:
                group["lr"] = group["lr"] * scale
        # Models saved before this option load without the attribute.
        entropy_scale = getattr(self, "entropy_learning_rate_scale", 1.0)
        if entropy_scale != 1.0 and getattr(self, "ent_coef_optimizer", None) is not None:
            for group in self.ent_coef_optimizer.param_groups:
                group["lr"] = group["lr"] * entropy_scale


def initialise_residual_policy(
    model: SAC,
    *,
    zero_mean: bool,
    log_std: float | None,
    outputs: slice | None = None,
) -> None:
    """Set the actor's output layers: zero residual and/or a fixed initial noise level,
    for all actions or only ``outputs`` (e.g. one hand's, when resuming)."""

    actor = model.actor
    if not isinstance(actor.mu, torch.nn.Linear) or not isinstance(actor.log_std, torch.nn.Linear):
        raise ValueError("Residual policy initialisation needs the default SAC actor (use_sde=False)")
    rows = slice(None) if outputs is None else outputs
    with torch.no_grad():
        if zero_mean:
            actor.mu.weight[rows] = 0.0
            actor.mu.bias[rows] = 0.0
        if log_std is not None:
            actor.log_std.weight[rows] = 0.0
            actor.log_std.bias[rows] = float(log_std)
