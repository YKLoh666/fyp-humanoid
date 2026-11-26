from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from rl.residual_rl_utils import (
    build_residual_environment,
    load_or_retarget_frames,
    load_yaml_config,
    residual_environment_config_from_mapping,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _baseline_episode(friction: float, mass: float) -> tuple[bool, str, float]:
    """Zero-residual episode of the reference grasp with pinned friction and bottle mass."""
    payload = load_yaml_config(PROJECT_ROOT / "configs" / "residual_sac.yaml")
    config = residual_environment_config_from_mapping(payload["environment"])
    config = replace(
        config,
        randomization=("friction", "mass"),
        friction_range=(friction, friction),
        mass_range=(mass, mass),
        record_episode_artifacts=False,
    )
    frames, _, _ = load_or_retarget_frames(
        q_ref_path=PROJECT_ROOT / payload["retargeting"]["q_ref_path"],
        oakink_hand=None,
        mano_root=None,
        urdf_path=config.scene_config.urdf_path,
    )
    environment = build_residual_environment(frames, environment_config=config)
    try:
        environment.reset(seed=0)
        action = np.zeros(environment.action_space.shape, dtype=np.float32)
        terminated = truncated = False
        total = 0.0
        info: dict[str, object] = {}
        while not terminated and not truncated:
            _, reward, terminated, truncated, info = environment.step(action)
            total += reward
        metrics = info["episode_metrics"]
    finally:
        environment.close()
    return bool(metrics["success"]), str(metrics["failure_reason"]), total


class ResidualRewardOrderingTests(unittest.TestCase):
    def test_success_scores_above_every_kind_of_failure(self) -> None:
        success, _, success_reward = _baseline_episode(1.2, 0.06)
        self.assertTrue(success, "the reference grasp must hold at nominal physics")

        # A heavy bottle that is dropped early, and one that is lifted but never
        # held still for the full five seconds (the longest kind of episode).
        lost, lost_reason, lost_reward = _baseline_episode(0.45, 0.20)
        unstable, unstable_reason, unstable_reward = _baseline_episode(0.75, 0.15)
        self.assertFalse(lost, lost_reason)
        self.assertFalse(unstable, unstable_reason)
        self.assertGreater(success_reward, 0.0)
        self.assertLess(lost_reward, 0.0)
        self.assertLess(unstable_reward, 0.0)
        self.assertGreater(success_reward, max(lost_reward, unstable_reward) + 50.0)


if __name__ == "__main__":
    unittest.main()
