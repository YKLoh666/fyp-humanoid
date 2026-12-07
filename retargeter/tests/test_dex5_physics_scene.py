from __future__ import annotations

import unittest
from pathlib import Path

import mujoco
import numpy as np

from retargeter.h2_wrist import H2_LEFT_WRIST, H2_RIGHT_WRIST
from simulation.dex5_physics_scene import DEFAULT_WRIST_BASE_LIFT_FORCE_LIMIT, Dex5PhysicsScene, SceneConfig
from simulation.dex5_physics_scene import DEFAULT_LEFT_URDF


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


BASELINE_PATH = Path(__file__).resolve().parent / "data" / "scene_baseline.npz"
HAND_BODIES = ("dex5_base", "Link_11R", "Link_14R", "Link_24R", "Link_34R", "Link_44R", "Link_54R")


def _wrist_config(**overrides) -> SceneConfig:
    values = {"simplified": True, "wrist": True, "base_lift_force_limit": DEFAULT_WRIST_BASE_LIFT_FORCE_LIMIT}
    values.update(overrides)
    return SceneConfig(**values)


def _body_pose(scene: Dex5PhysicsScene, name: str) -> tuple[np.ndarray, np.ndarray]:
    body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, name)
    return scene.data.xpos[body_id].copy(), scene.data.xmat[body_id].reshape(3, 3).copy()


class Dex5WristSceneTests(unittest.TestCase):
    def test_scene_without_wrist_matches_the_recorded_baseline(self) -> None:
        """The wrist option must not change the existing scene in any way."""
        baseline = np.load(BASELINE_PATH)
        for movable in (False, True):
            tag = "movable" if movable else "fixed"
            with Dex5PhysicsScene.create(SceneConfig(simplified=True, movable_base=movable)) as scene:
                model = scene.model
                sizes = [model.nq, model.nv, model.nu, model.nbody, model.njnt, model.ngeom, model.nmesh]
                np.testing.assert_array_equal(sizes, baseline[f"{tag}_sizes"])
                self.assertFalse(scene.has_wrist)
                scene.reset()
                target = np.full(16, 0.2, dtype=np.float32)
                trace = []
                for step in range(200):
                    if movable:
                        scene.apply_pd_control(target, kp=8.0, kd=0.3, base_lift_target=0.02)
                    else:
                        scene.apply_pd_control(target, kp=8.0, kd=0.3)
                    scene.step()
                    if step % 10 == 9:
                        trace.append(scene.data.qpos.copy())
                np.testing.assert_allclose(np.asarray(trace), baseline[f"{tag}_qpos_trace"], atol=1e-10, rtol=0)

    def test_hand_is_exactly_where_it_was_at_zero_wrist_angles(self) -> None:
        cases = (
            {"movable_base": False},
            {"movable_base": True},
            {"movable_base": False, "hand_position": (0.1, -0.2, 0.3), "hand_quaternion": (0.3, 0.1, -0.7, 0.2)},
        )
        for case in cases:
            with self.subTest(**case):
                with Dex5PhysicsScene.create(SceneConfig(simplified=True, **case)) as plain, Dex5PhysicsScene.create(
                    _wrist_config(**case)
                ) as wrist:
                    plain.reset()
                    wrist.reset()
                    self.assertEqual(wrist.model.nu, plain.model.nu + 3)
                    for name in HAND_BODIES:
                        plain_position, plain_rotation = _body_pose(plain, name)
                        wrist_position, wrist_rotation = _body_pose(wrist, name)
                        np.testing.assert_allclose(wrist_position, plain_position, atol=1e-9)
                        np.testing.assert_allclose(wrist_rotation, plain_rotation, atol=1e-9)
                    np.testing.assert_allclose(
                        wrist.bottle_state().position, plain.bottle_state().position, atol=1e-12
                    )

    def test_mujoco_wrist_matches_the_retargeter_kinematics(self) -> None:
        rng = np.random.default_rng(0)
        with Dex5PhysicsScene.create(_wrist_config()) as scene:
            kinematics = scene.wrist_kinematics
            assert kinematics is not None
            scene.reset()
            stub_position, stub_rotation = _body_pose(scene, "h2_wrist_forearm_stub")
            for _ in range(20):
                q_wrist = rng.uniform(scene.wrist_lower, scene.wrist_upper)
                scene.reset(initial_q_wrist=q_wrist)
                np.testing.assert_allclose(scene.wrist_position(), q_wrist)
                hand = kinematics.hand_transform(q_wrist)
                position, rotation = _body_pose(scene, "dex5_base")
                np.testing.assert_allclose(rotation, stub_rotation @ hand[:3, :3], atol=1e-9)
                np.testing.assert_allclose(position, stub_position + stub_rotation @ hand[:3, 3], atol=1e-9)

    def test_wrist_links_carry_the_h2_masses(self) -> None:
        with Dex5PhysicsScene.create(_wrist_config()) as scene:
            for link in H2_RIGHT_WRIST.links:
                body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, link.name)
                self.assertAlmostEqual(float(scene.model.body_mass[body_id]), link.mass, places=9)
            ranges = scene.model.actuator_ctrlrange[scene.wrist_actuator_ids]
            np.testing.assert_allclose(ranges[:, 1], [60.0, 10.0, 10.0])

    def test_lift_motor_must_be_able_to_carry_the_wrist(self) -> None:
        with self.assertRaisesRegex(ValueError, "base_lift_force_limit"):
            Dex5PhysicsScene.create(_wrist_config(movable_base=True, base_lift_force_limit=20.0))

    def test_wrist_holds_during_the_lift_and_tracks_a_step(self) -> None:
        config = _wrist_config(movable_base=True, bottle_support=False)
        with Dex5PhysicsScene.create(config) as scene:
            scene.reset()
            fingers = np.zeros(16, dtype=np.float32)
            worst_error = 0.0
            for step in range(1500):
                lift_target = min(config.base_lift_height, config.base_lift_speed * step * 0.001 * 4.0)
                scene.apply_pd_control(fingers, kp=8.0, kd=0.3, base_lift_target=lift_target)
                scene.step()
                telemetry = scene.last_wrist_telemetry
                assert telemetry is not None
                self.assertEqual(telemetry.saturated_count, 0)
                worst_error = max(worst_error, float(np.abs(telemetry.error).max()))
            self.assertLess(worst_error, 0.01)
            self.assertGreater(scene.base_lift_position(), 0.1)

            target = np.array([0.3, 0.3, 0.5])
            positions = []
            for _ in range(500):
                scene.apply_pd_control(fingers, kp=8.0, kd=0.3, wrist_target=target)
                scene.step()
                positions.append(scene.wrist_position())
            positions = np.asarray(positions)
            np.testing.assert_allclose(positions[300:], np.broadcast_to(target, (200, 3)), atol=0.01)
            self.assertLess(float((positions.max(axis=0) / target).max()), 1.2)

    def test_targets_outside_the_limits_are_clipped(self) -> None:
        with Dex5PhysicsScene.create(_wrist_config()) as scene:
            scene.reset(initial_q_wrist=np.array([0.0, 2.0, -3.0]))
            np.testing.assert_allclose(scene.wrist_target, [0.0, 0.576, -1.22])

    def test_scene_without_wrist_rejects_wrist_targets(self) -> None:
        with Dex5PhysicsScene.create(SceneConfig(simplified=True)) as scene:
            scene.reset(initial_q_wrist=np.zeros(3))
            with self.assertRaises(ValueError):
                scene.reset(initial_q_wrist=np.array([0.1, 0.0, 0.0]))
            with self.assertRaises(ValueError):
                scene.apply_pd_control(np.zeros(16), kp=8.0, kd=0.3, wrist_target=np.array([0.1, 0.0, 0.0]))

    def test_left_hand_gets_the_left_wrist(self) -> None:
        for movable in (False, True):
            with self.subTest(movable_base=movable):
                with Dex5PhysicsScene.create(
                    SceneConfig(urdf_path=DEFAULT_LEFT_URDF, simplified=True, movable_base=movable)
                ) as plain, Dex5PhysicsScene.create(
                    _wrist_config(urdf_path=DEFAULT_LEFT_URDF, movable_base=movable)
                ) as wrist:
                    plain.reset()
                    wrist.reset()
                    self.assertEqual(wrist.wrist_model, H2_LEFT_WRIST)
                    self.assertEqual(wrist.wrist_joint_names[0], "left_wrist_roll_joint")
                    for name in ("dex5_base", "Link_14L", "Link_24L", "Link_54L"):
                        plain_position, plain_rotation = _body_pose(plain, name)
                        wrist_position, wrist_rotation = _body_pose(wrist, name)
                        np.testing.assert_allclose(wrist_position, plain_position, atol=1e-9)
                        np.testing.assert_allclose(wrist_rotation, plain_rotation, atol=1e-9)
                    for link in H2_LEFT_WRIST.links:
                        body_id = mujoco.mj_name2id(wrist.model, mujoco.mjtObj.mjOBJ_BODY, link.name)
                        self.assertAlmostEqual(float(wrist.model.body_mass[body_id]), link.mass, places=9)
                    kinematics = wrist.wrist_kinematics
                    assert kinematics is not None
                    stub_position, stub_rotation = _body_pose(wrist, "h2_wrist_forearm_stub")
                    q_wrist = np.array([0.4, -0.3, 0.9])
                    wrist.reset(initial_q_wrist=q_wrist)
                    hand = kinematics.hand_transform(q_wrist)
                    position, rotation = _body_pose(wrist, "dex5_base")
                    np.testing.assert_allclose(rotation, stub_rotation @ hand[:3, :3], atol=1e-9)
                    np.testing.assert_allclose(position, stub_position + stub_rotation @ hand[:3, 3], atol=1e-9)

    def test_wrist_contacts_are_reported_apart_from_hand_contacts(self) -> None:
        config = _wrist_config(bottle_support=False, bottle_position=(-0.17, 0.0429, 0.0))
        with Dex5PhysicsScene.create(config) as scene:
            scene.reset()
            self.assertEqual(len(scene.wrist_geom_ids), 3)
            self.assertTrue(scene.wrist_geom_ids.isdisjoint(scene.hand_geom_ids))
            contacts = scene.contact_metrics()
            self.assertGreater(contacts.wrist_contacts, 0)
            self.assertEqual(contacts.contact_count, 0)
            self.assertEqual(contacts.palm_contacts, 0)


if __name__ == "__main__":
    unittest.main()