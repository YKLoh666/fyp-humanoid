from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from environment.dex5_residual_grasp_env import Dex5ResidualGraspConfig
from rl.residual_rl_utils import (
    expand_seed_range,
    load_or_retarget_frames,
    load_yaml_config,
    residual_environment_config_from_mapping,
    sac_config_from_mapping,
    save_experiment_config,
    validate_seed_ranges,
)
from simulation.dex5_physics_scene import SceneConfig
from simulation.oakink_dex5_grasp_eval import RetargetedFrame


def _frames() -> list[RetargetedFrame]:
    return [
        RetargetedFrame(
            source_index=0,
            q_ref=np.arange(16, dtype=np.float32) * 0.01,
            loss=0.001,
            target_fingertips={
                finger: np.zeros(3, dtype=np.float32)
                for finger in ("thumb", "index", "middle", "ring", "little")
            },
            robot_fingertips={},
        )
    ]


class ResidualRLUtilsTests(unittest.TestCase):
    def test_seed_ranges_are_explicit_and_disjoint(self) -> None:
        config = {"seeds": {"train": {"start": 0, "end": 79}, "test": {"start": 80, "end": 99}}}
        train, test = validate_seed_ranges(config)
        self.assertEqual(train, set(range(80)))
        self.assertEqual(test, set(range(80, 100)))
        self.assertEqual(expand_seed_range(config, "test"), test)
        with self.assertRaises(ValueError):
            validate_seed_ranges({"seeds": {"train": {"start": 0, "end": 2}, "test": {"start": 2, "end": 4}}})

    def test_nested_configuration_reconstructs_valid_dataclasses(self) -> None:
        config = residual_environment_config_from_mapping(
            {
                "delta_q_scale": 0.04,
                "scene_config": {
                    "simplified": True,
                    "movable_base": True,
                    "hand_position": [-0.08, 0.005, 0.018],
                },
                "randomization": ["friction", "mass"],
            }
        )
        self.assertIsInstance(config, Dex5ResidualGraspConfig)
        self.assertEqual(config.delta_q_scale, 0.04)
        self.assertEqual(config.randomization, ("friction", "mass"))
        self.assertIsInstance(config.scene_config, SceneConfig)
        self.assertTrue(config.scene_config.simplified)
        sac = sac_config_from_mapping({"total_timesteps": 12, "policy_net_arch": [32, 16]})
        self.assertEqual(sac.total_timesteps, 12)
        self.assertEqual(sac.policy_net_arch, (32, 16))

    def test_rl_scene_floor_matches_production_baseline(self) -> None:
        config = residual_environment_config_from_mapping(
            {
                "scene_config": {
                    "movable_base": True,
                    "floor_z": -0.180,
                }
            }
        )
        self.assertAlmostEqual(config.scene_config.floor_z, -0.180)

    def test_q_ref_loader_preserves_shape_and_values_without_retargeting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "q_ref.npy"
            expected = np.stack([frame.q_ref for frame in _frames()])
            np.save(path, expected)
            np.save(path.with_name("retarget_losses.npy"), np.asarray([0.007]))
            frames, metadata, urdf = load_or_retarget_frames(
                q_ref_path=path,
                oakink_hand=None,
                mano_root=None,
            )
            self.assertEqual(metadata["source"], "q_ref_sequence")
            self.assertEqual(frames[0].q_ref.shape, (16,))
            np.testing.assert_array_equal(frames[0].q_ref, expected[0])
            self.assertAlmostEqual(frames[0].loss, 0.007)
            self.assertTrue(urdf.is_file())

    def test_experiment_config_records_q_ref_hash_and_nested_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Dex5ResidualGraspConfig(
                scene_config=SceneConfig(simplified=True, movable_base=True)
            )
            path = save_experiment_config(
                directory,
                environment_config=config,
                sac_config=None,
                frames=_frames(),
                retarget_metadata={"source": "test"},
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["q_ref"]["shape"], [1, 16])
            self.assertEqual(len(payload["q_ref"]["sha256"]), 64)
            self.assertEqual(payload["environment"]["delta_q_scale"], 0.08)
            self.assertTrue((Path(directory) / "config.yaml").is_file())
            loaded = load_yaml_config(Path(directory) / "config.yaml")
            self.assertEqual(loaded["q_ref"]["shape"], [1, 16])


if __name__ == "__main__":
    unittest.main()