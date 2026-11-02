from __future__ import annotations

import tempfile
import unittest

import numpy as np

from simulation.dex5_grasp_environment import Dex5GraspEnvironment, TactileEpisodeConfig
from simulation.dex5_physics_scene import SceneConfig


class Dex5GraspEnvironmentTests(unittest.TestCase):
    def test_reset_and_baseline_step_return_fixed_rl_ready_observations(self) -> None:
        with Dex5GraspEnvironment.create(
            SceneConfig(
                simplified=True,
                hand_position=(0.30, 0.0, 0.10),
                bottle_position=(0.0, 0.0, 0.05),
                bottle_support=False,
            ),
            tactile_config=TactileEpisodeConfig(observation_interval=4),
        ) as environment:
            q_ref = np.zeros(16, dtype=np.float64)
            initial = environment.reset(q_ref=q_ref, source_index=17)
            stepped = environment.step(
                None,
                q_ref=q_ref,
                kp=8.0,
                kd=0.3,
                source_index=17,
            )

            self.assertEqual(initial.vector.shape, (148,))
            self.assertEqual(stepped.vector.shape, (148,))
            self.assertTrue(np.all(np.isfinite(initial.vector)))
            self.assertTrue(np.all(np.isfinite(stepped.vector)))
            self.assertEqual(environment.observation_dimensions.tactile, 54)
            self.assertEqual(environment.observation_dimensions.proprioception, 80)
            self.assertEqual(environment.observation_dimensions.retargeting_view, 32)
            self.assertEqual(environment.observation_dimensions.object, 14)
            self.assertEqual(environment.observation_dimensions.combined, 148)
            np.testing.assert_array_equal(stepped.retargeting.q_ref, q_ref)
            np.testing.assert_array_equal(
                stepped.retargeting.q_error,
                stepped.proprioception.q_error,
            )
            self.assertEqual(environment.physics_steps, 4)

            with tempfile.TemporaryDirectory() as directory:
                artifacts, summary = environment.save_tactile_artifacts(
                    directory,
                    metadata={"trial_index": 0},
                )
                self.assertTrue(artifacts.csv_path.is_file())
                self.assertTrue(artifacts.npz_path.is_file())
                self.assertTrue(artifacts.summary_path.is_file())
                self.assertEqual(summary["sample_count"], 1)
                self.assertTrue(summary["observations_finite"])

    def test_nonzero_residual_action_is_deliberately_not_implemented(self) -> None:
        with Dex5GraspEnvironment.create(
            SceneConfig(
                simplified=True,
                hand_position=(0.30, 0.0, 0.10),
                bottle_position=(0.0, 0.0, 0.05),
                bottle_support=False,
            ),
            tactile_config=TactileEpisodeConfig(),
        ) as environment:
            environment.reset(q_ref=np.zeros(16))
            with self.assertRaises(NotImplementedError):
                environment.step(
                    np.ones(16),
                    q_ref=np.zeros(16),
                    kp=8.0,
                    kd=0.3,
                )


if __name__ == "__main__":
    unittest.main()