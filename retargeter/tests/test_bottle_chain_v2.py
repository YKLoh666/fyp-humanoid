"""Bottle chain v2: the firmness shapes, the put-down reward, the warm start and per-skill init_from."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from environment.arctic_sequence_env import ArcticSequenceConfig, ArcticSequenceEnv, SequenceRewardWeights
from rl.chain import load_chain, skill_config, skill_mapping, skill_training_payload
from rl.residual_rl_utils import PROJECT_ROOT

V1 = PROJECT_ROOT / "configs" / "bottle_chain_sac.yaml"
V2 = PROJECT_ROOT / "configs" / "bottle_chain_v2_sac.yaml"


class FirmnessTest(unittest.TestCase):
    def firmness(self, shape: str, distance: float, angle_deg: float) -> float:
        stub = SimpleNamespace(config=ArcticSequenceConfig(firmness=shape))  # max_drift 3 cm, 25 degrees
        return ArcticSequenceEnv._firmness(stub, distance, np.radians(angle_deg))

    def test_linear_is_zero_beyond_either_limit(self) -> None:
        self.assertEqual(ArcticSequenceConfig().firmness, "linear")
        self.assertAlmostEqual(self.firmness("linear", 0.0, 0.0), 1.0)
        self.assertAlmostEqual(self.firmness("linear", 0.015, 0.0), 0.5)
        self.assertEqual(self.firmness("linear", 0.05, 0.0), 0.0)
        self.assertEqual(self.firmness("linear", 0.0, 30.0), 0.0)

    def test_exp_still_pays_less_slide_and_turn_beyond_the_limits(self) -> None:
        self.assertAlmostEqual(self.firmness("exp", 0.0, 0.0), 1.0)
        self.assertAlmostEqual(self.firmness("exp", 0.06, 0.0), np.exp(-1.0))
        self.assertAlmostEqual(self.firmness("exp", 0.0, 50.0), np.exp(-1.0))
        beyond = [self.firmness("exp", d, a) for d, a in ((0.04, 30.0), (0.06, 30.0), (0.06, 45.0), (0.09, 45.0))]
        self.assertTrue(all(value > 0 for value in beyond))
        self.assertEqual(beyond, sorted(beyond, reverse=True))

    def test_unknown_shape_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            ArcticSequenceConfig(firmness="square")


class PutDownTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.payload, cls.skills = load_chain(V2)
        cls.env = ArcticSequenceEnv(skill_config(cls.payload, cls.skills[0]))
        cls.second = ArcticSequenceEnv(skill_config(cls.payload, cls.skills[1]), scene=cls.env.scene)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.second.close()
        cls.env.close()

    def test_config(self) -> None:
        config = self.env.config
        self.assertEqual((config.firmness, config.rewards.in_hand, config.rewards.put_down), ("exp", 2.0, 2.0))
        self.assertEqual(SequenceRewardWeights().put_down, 0.0)
        self.assertEqual([skill.init_from for skill in self.skills],
                         ["output/bottle_chain/skill_1_first_carry/seed_2", "output/bottle_chain/skill_2_left_pickup/seed_2"])

    def test_standing_pays_only_after_the_persons_carry(self) -> None:
        env = self.env
        env.reset(seed=3, options={"bottle": "round_01"})  # standing upright on the block
        first, last = next(segment for segment in env.segments if segment[0] >= env.episode_start)
        rest = last + 1
        self.assertTrue(env.reference.resting[rest])
        self.assertEqual(env._standing(env.episode_start + 2, True, True), 0.0)  # before the carry
        self.assertEqual(env._standing((first + last) // 2, True, True), 0.0)  # during it
        upright = env._standing(rest, True, True)
        self.assertAlmostEqual(upright, np.exp(-env._tilt_deg() / 15.0))
        self.assertGreater(upright, 0.9)
        self.assertEqual(env._standing(rest, False, True), 0.0)  # not following
        self.assertEqual(env._standing(rest, True, False), 0.0)  # not on the block

    def test_second_skill_start_is_not_a_put_down(self) -> None:
        second = self.second
        second.reset(seed=4, options={"bottle": "oval_01"})
        self.assertTrue(second.reference.resting[second.episode_start])
        self.assertEqual(second._standing(second.episode_start, True, True), 0.0)

    def test_reward_terms_and_metrics(self) -> None:
        env = self.env
        env.reset(seed=5, options={"bottle": "square_01"})
        while True:
            _, _, done, _, info = env.step(np.zeros(env.action_size))
            terms = info["reward_terms"]
            self.assertGreaterEqual(terms["put_down"], 0.0)
            self.assertGreaterEqual(terms["in_hand"], 0.0)
            if info["frame"] <= env.first_carry:
                self.assertEqual(terms["put_down"], 0.0)
            if done:
                break
        metrics = info["episode_metrics"]
        self.assertGreaterEqual(metrics["final_tilt_deg"], 0.0)
        self.assertIsInstance(metrics["final_on_block"], bool)


class WarmStartTest(unittest.TestCase):
    def source_run(self, root: Path, **environment_changes) -> Path:
        payload, skills = load_chain(V1)
        run = root / "run"
        (run / "model").mkdir(parents=True)
        (run / "normalization").mkdir()
        mapping = {**skill_mapping(payload, skills[0]), **environment_changes}
        (run / "config.json").write_text(json.dumps({"task": "sequence", "environment": mapping}), encoding="utf-8")
        (run / "model" / "selected_checkpoint.json").write_text(json.dumps({"checkpoint": "step_000000010"}), encoding="utf-8")
        (run / "model" / "sac_step_000000010.zip").write_bytes(b"")
        (run / "normalization" / "vecnormalize_step_000000010.pkl").write_bytes(b"")
        return run

    def test_source_may_differ_only_in_rewards(self) -> None:
        from rl.train_grasp import warm_start_source

        payload, skills = load_chain(V2)
        config = skill_config(payload, skills[0])
        with tempfile.TemporaryDirectory() as root:
            model, normalizer = warm_start_source(str(self.source_run(Path(root))), "sequence", config)
            self.assertEqual((model.name, normalizer.name), ("sac_step_000000010.zip", "vecnormalize_step_000000010.pkl"))
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "residual_scale"):
                warm_start_source(str(self.source_run(Path(root), residual_scale=0.4)), "sequence", config)

    def test_copies_the_policy(self) -> None:
        import gymnasium as gym
        from stable_baselines3 import SAC

        from rl.train_grasp import warm_start

        env = gym.make("Pendulum-v1")
        trained = SAC("MlpPolicy", env, seed=1, learning_starts=10, policy_kwargs={"net_arch": [16, 16]})
        trained.learn(40)
        fresh = SAC("MlpPolicy", env, seed=2, policy_kwargs={"net_arch": [16, 16]})
        observation = np.array([0.3, -0.2, 0.5], dtype=np.float32)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sac.zip"
            trained.save(path)
            self.assertFalse(np.allclose(fresh.predict(observation, deterministic=True)[0],
                                         trained.predict(observation, deterministic=True)[0]))
            warm_start(fresh, path)
        np.testing.assert_allclose(fresh.predict(observation, deterministic=True)[0],
                                   trained.predict(observation, deterministic=True)[0], rtol=1e-6)
        self.assertAlmostEqual(float(fresh.log_ent_coef.detach()), float(trained.log_ent_coef.detach()), places=6)
        env.close()


class FineTuningRatesTest(unittest.TestCase):
    def test_entropy_coefficient_held_and_actor_paused(self) -> None:
        import gymnasium as gym

        from rl.train_sac import ResidualSAC

        env = gym.make("Pendulum-v1")
        model = ResidualSAC("MlpPolicy", env, device="cpu", seed=3, learning_starts=10, policy_kwargs={"net_arch": [16, 16]},
                            actor_learning_starts=10_000, entropy_learning_rate_scale=0.0)
        alpha = float(model.log_ent_coef.detach())
        actor = {k: v.clone() for k, v in model.actor.state_dict().items()}
        critic = {k: v.clone() for k, v in model.critic.state_dict().items()}
        model.learn(60)
        self.assertEqual(float(model.log_ent_coef.detach()), alpha)
        for key, value in model.actor.state_dict().items():
            self.assertTrue(np.array_equal(value.numpy(), actor[key].numpy()), key)
        self.assertTrue(any(not np.array_equal(v.numpy(), critic[k].numpy()) for k, v in model.critic.state_dict().items()))
        moving = ResidualSAC("MlpPolicy", env, device="cpu", seed=3, learning_starts=10, policy_kwargs={"net_arch": [16, 16]})
        start = float(moving.log_ent_coef.detach())
        moving.learn(60)
        self.assertNotEqual(float(moving.log_ent_coef.detach()), start)  # the default still tunes it
        env.close()

    def test_v2_config_fine_tunes_gently(self) -> None:
        from rl.residual_rl_utils import sac_config_from_mapping

        payload, _ = load_chain(V2)
        sac = sac_config_from_mapping(payload["sac"])
        self.assertEqual((sac.actor_learning_starts, sac.actor_learning_rate_scale, sac.entropy_learning_rate_scale),
                         (20000, 0.2, 0.0))
        with self.assertRaises(ValueError):
            sac_config_from_mapping({**payload["sac"], "entropy_learning_rate_scale": 1.5})


class InitFromTest(unittest.TestCase):
    def test_skill_init_from_reaches_the_training_config(self) -> None:
        payload, skills = load_chain(V2)
        self.assertEqual(skill_training_payload(payload, skills[0], None)["sac"]["init_from"], skills[0].init_from)
        payload, skills = load_chain(V1)
        self.assertNotIn("init_from", skill_training_payload(payload, skills[0], None)["sac"])


if __name__ == "__main__":
    unittest.main()
