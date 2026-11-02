from __future__ import annotations

import unittest

import mujoco
import numpy as np

from simulation.dex5_physics_scene import Dex5PhysicsScene, SceneConfig


class Dex5PhysicsSceneTests(unittest.TestCase):
    def test_default_hand_is_thumb_up_and_preserves_bottle_grasp_offset(self) -> None:
        with Dex5PhysicsScene.create(SceneConfig(simplified=True)) as scene:
            scene.reset()
            hand_rotation = scene.data.xmat[scene.hand_body_id].reshape(3, 3)
            thumb_direction_world = hand_rotation @ np.asarray([1.0, 0.0, 0.0])
            palm_normal_world = hand_rotation @ np.asarray([0.0, 0.0, 1.0])
            bottle_relative_world = (
                scene.bottle_state().position - scene.data.xpos[scene.hand_body_id]
            )
            bottle_relative_hand = hand_rotation.T @ bottle_relative_world
            thumb_tip_body_id = mujoco.mj_name2id(
                scene.model,
                mujoco.mjtObj.mjOBJ_BODY,
                f"Link_14{scene.kinematics.suffix}",
            )
            thumb_tip_offset_world = (
                scene.data.xpos[thumb_tip_body_id] - scene.data.xpos[scene.hand_body_id]
            )

            np.testing.assert_allclose(thumb_direction_world, [0.0, 0.0, 1.0], atol=1e-6)
            np.testing.assert_allclose(palm_normal_world, [0.0, 1.0, 0.0], atol=1e-6)
            self.assertGreater(thumb_tip_offset_world[2], 0.04)
            self.assertGreater(float(np.dot(palm_normal_world, bottle_relative_world)), 0.0)
            np.testing.assert_allclose(
                bottle_relative_hand,
                [-0.008, 0.090, 0.030],
                atol=1e-6,
            )

    def test_pd_control_steps_free_bottle_without_state_teleportation(self) -> None:
        config = SceneConfig(
            simplified=True,
            hand_position=(0.30, 0.0, 0.10),
            bottle_position=(0.0, 0.0, 0.05),
            bottle_support=False,
        )
        with Dex5PhysicsScene.create(config) as scene:
            scene.reset()
            self.assertEqual(scene.model.nu, 20)
            self.assertEqual(scene.model.neq, 0)

            joint_positions = scene.data.qpos[scene.qpos_addresses].copy()
            bottle_z = scene.bottle_state().position[2]
            target = np.full(16, 0.2, dtype=np.float32)
            telemetry = scene.apply_pd_control(target, kp=8.0, kd=0.3)

            np.testing.assert_allclose(scene.data.qpos[scene.qpos_addresses], joint_positions)
            self.assertEqual(np.count_nonzero(np.abs(scene.data.ctrl) > 0), 20)
            self.assertTrue(np.all(np.isfinite(telemetry.torque)))

            for _ in range(10):
                scene.apply_pd_control(target, kp=8.0, kd=0.3)
                scene.step()

            self.assertLess(scene.bottle_state().position[2], bottle_z)
            self.assertEqual(scene.contact_metrics().contact_count, 0)

    def test_movable_base_tracks_vertical_target_with_motor_force(self) -> None:
        config = SceneConfig(
            simplified=True,
            movable_base=True,
            bottle_support=False,
            base_lift_height=0.12,
            base_lift_speed=0.02,
        )
        with Dex5PhysicsScene.create(config) as scene:
            scene.reset()
            self.assertTrue(scene.has_movable_base)
            self.assertEqual(scene.model.nu, 21)
            for _ in range(300):
                bottle_qpos_before_control = scene.data.qpos[
                    scene.object_qpos_address : scene.object_qpos_address + 7
                ].copy()
                scene.apply_pd_control(
                    np.zeros(16, dtype=np.float32),
                    kp=8.0,
                    kd=0.3,
                    base_lift_target=0.02,
                    base_lift_velocity=0.02,
                )
                np.testing.assert_allclose(
                    scene.data.qpos[
                        scene.object_qpos_address : scene.object_qpos_address + 7
                    ],
                    bottle_qpos_before_control,
                )
                scene.step()

            self.assertGreater(scene.base_lift_position(), 0.005)
            self.assertIsNotNone(scene.last_base_lift_telemetry)
            self.assertNotEqual(
                scene.data.ctrl[scene.base_lift_actuator_id],
                0.0,
            )

    def test_support_can_be_released_without_moving_bottle_state(self) -> None:
        with Dex5PhysicsScene.create(SceneConfig(simplified=True)) as scene:
            scene.reset()
            bottle_qpos = scene.data.qpos[
                scene.object_qpos_address : scene.object_qpos_address + 7
            ].copy()
            self.assertGreaterEqual(scene.support_geom_id, 0)
            self.assertNotEqual(int(scene.model.geom_contype[scene.support_geom_id]), 0)

            scene.release_support()

            self.assertEqual(int(scene.model.geom_contype[scene.support_geom_id]), 0)
            self.assertEqual(int(scene.model.geom_conaffinity[scene.support_geom_id]), 0)
            np.testing.assert_allclose(
                scene.data.qpos[scene.object_qpos_address : scene.object_qpos_address + 7],
                bottle_qpos,
            )


if __name__ == "__main__":
    unittest.main()