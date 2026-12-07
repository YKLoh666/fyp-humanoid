"""ResidualSAC, the residual policy initialisation and the shared config helpers.

These tests used the OakInk Dex5ResidualGraspEnv (tests/test_residual_sac_initialisation.py and
tests/test_residual_rl_utils.py, now in recycle_bin/). A stand-in environment with one ARCTIC hand's
19 actions tests the same things without it.
"""

from __future__ import annotations

import unittest

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv

from rl.residual_rl_utils import expand_seed_range, sac_config_from_mapping, validate_seed_ranges
from rl.train_sac import ResidualSAC, initialise_residual_policy


class _ResidualStandIn(gym.Env):
    """Four observations, 19 actions in [-1, 1] (one hand: 16 fingers, 3 for the shift), 5 steps."""

    observation_space = gym.spaces.Box(-1.0, 1.0, (4,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (19,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        return np.zeros(4, dtype=np.float32), 0.0, False, self.steps >= 5, {}


def _vec_env() -> DummyVecEnv:
    return DummyVecEnv([_ResidualStandIn])


def _model(algorithm: type[SAC], environment: DummyVecEnv, **options) -> SAC:
    return algorithm(
        "MlpPolicy",
        environment,
        learning_starts=100,
        buffer_size=200,
        batch_size=8,
        policy_kwargs={"net_arch": [16, 16]},
        seed=0,
        device="cpu",
        verbose=0,
        **options,
    )


class ResidualSacInitialisationTests(unittest.TestCase):
    def test_zero_initial_residual_is_the_baseline_action(self) -> None:
        environment = _vec_env()
        try:
            model = _model(SAC, environment)
            initialise_residual_policy(model, zero_mean=True, log_std=-2.0)
            observation = environment.reset()
            action, _ = model.predict(observation, deterministic=True)
            np.testing.assert_array_equal(action, 0.0)
            _, log_std, _ = model.actor.get_action_dist_params(
                torch.as_tensor(observation, dtype=torch.float32)
            )
            np.testing.assert_allclose(log_std.detach().numpy(), -2.0)
        finally:
            environment.close()

    def test_policy_warmup_acts_with_the_policy_not_uniform_noise(self) -> None:
        environment = _vec_env()
        try:
            uniform = _model(SAC, environment)
            warm = _model(ResidualSAC, environment, warmup_actions="policy")
            initialise_residual_policy(warm, zero_mean=True, log_std=-20.0)
            observation = environment.reset()
            for model in (uniform, warm):
                model._last_obs = observation
                model.num_timesteps = 0
            # Both are still inside the 100 warm-up steps.
            uniform_action, _ = uniform._sample_action(learning_starts=100)
            warm_action, _ = warm._sample_action(learning_starts=100)
            self.assertGreater(float(np.abs(uniform_action).max()), 0.1)
            np.testing.assert_allclose(warm_action, 0.0, atol=1e-6)
        finally:
            environment.close()

    def test_actor_is_frozen_until_actor_learning_starts(self) -> None:
        environment = _vec_env()
        try:
            model = _model(ResidualSAC, environment, actor_learning_starts=500)
            model.set_logger(configure(None, []))
            optimizers = [model.actor.optimizer, model.critic.optimizer]
            model.num_timesteps = 499
            model._update_learning_rate(optimizers)
            self.assertEqual(model.actor.optimizer.param_groups[0]["lr"], 0.0)
            self.assertAlmostEqual(model.critic.optimizer.param_groups[0]["lr"], 3e-4)
            model.num_timesteps = 500
            model._update_learning_rate(optimizers)
            self.assertAlmostEqual(model.actor.optimizer.param_groups[0]["lr"], 3e-4)
        finally:
            environment.close()

    def test_actor_learning_rate_scale_slows_only_the_actor(self) -> None:
        environment = _vec_env()
        try:
            model = _model(
                ResidualSAC,
                environment,
                actor_learning_starts=500,
                actor_learning_rate_scale=0.1,
            )
            model.set_logger(configure(None, []))
            optimizers = [model.actor.optimizer, model.critic.optimizer]
            model.num_timesteps = 100
            model._update_learning_rate(optimizers)
            self.assertEqual(model.actor.optimizer.param_groups[0]["lr"], 0.0)
            # Repeated calls must not compound the scale.
            for _ in range(3):
                model.num_timesteps = 600
                model._update_learning_rate(optimizers)
                self.assertAlmostEqual(model.actor.optimizer.param_groups[0]["lr"], 3e-5)
                self.assertAlmostEqual(model.critic.optimizer.param_groups[0]["lr"], 3e-4)
            with self.assertRaises(ValueError):
                _model(ResidualSAC, environment, actor_learning_rate_scale=0.0)
        finally:
            environment.close()

    def test_sac_config_accepts_only_known_warmup_modes(self) -> None:
        config = sac_config_from_mapping(
            {
                "warmup_actions": "policy",
                "actor_learning_starts": 10_000,
                "zero_initial_residual": True,
                "initial_log_std": -2.0,
            }
        )
        self.assertEqual(config.warmup_actions, "policy")
        self.assertEqual(config.actor_learning_starts, 10_000)
        self.assertTrue(config.zero_initial_residual)
        self.assertEqual(config.initial_log_std, -2.0)
        default = sac_config_from_mapping(None)
        self.assertEqual(default.warmup_actions, "uniform")
        self.assertEqual(default.actor_learning_starts, 0)
        self.assertFalse(default.zero_initial_residual)
        self.assertIsNone(default.initial_log_std)
        with self.assertRaises(ValueError):
            sac_config_from_mapping({"warmup_actions": "zero"})
        with self.assertRaises(ValueError):
            sac_config_from_mapping({"actor_learning_starts": -1})
        self.assertEqual(default.actor_learning_rate_scale, 1.0)
        self.assertEqual(
            sac_config_from_mapping({"actor_learning_rate_scale": 0.1}).actor_learning_rate_scale,
            0.1,
        )
        for invalid in (0.0, 1.5):
            with self.assertRaises(ValueError):
                sac_config_from_mapping({"actor_learning_rate_scale": invalid})
        self.assertEqual(sac_config_from_mapping({"policy_net_arch": [64, 64]}).policy_net_arch, (64, 64))
        with self.assertRaises(ValueError):
            sac_config_from_mapping({"no_such_key": 1})
        environment = _vec_env()
        try:
            with self.assertRaises(ValueError):
                ResidualSAC("MlpPolicy", environment, warmup_actions="zero")
        finally:
            environment.close()


class SeedRangeTests(unittest.TestCase):
    def test_seed_ranges_are_explicit_and_disjoint(self) -> None:
        config = {"seeds": {"train": {"start": 0, "end": 79}, "test": {"start": 80, "end": 99}}}
        train, test = validate_seed_ranges(config)
        self.assertEqual(train, set(range(80)))
        self.assertEqual(test, set(range(80, 100)))
        self.assertEqual(expand_seed_range(config, "test"), test)
        with self.assertRaises(ValueError):
            validate_seed_ranges({"seeds": {"train": {"start": 0, "end": 2}, "test": {"start": 2, "end": 4}}})


if __name__ == "__main__":
    unittest.main()
