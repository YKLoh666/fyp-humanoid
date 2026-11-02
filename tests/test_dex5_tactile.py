from __future__ import annotations

import unittest
import json
import tempfile

import mujoco
import numpy as np

from simulation.dex5_physics_scene import Dex5PhysicsScene, SceneConfig
from tactile import (
    Dex5TactileConfig,
    Dex5TactileSensor,
    TactileLogger,
    TactileObservationNormalizer,
)


FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")


def _fixture(
    *,
    thumb_position: tuple[float, float, float] = (-0.15, 0.0, 0.0),
    index_position: tuple[float, float, float] = (0.15, 0.0, 0.0),
    object_position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    object_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    support_z: float = -0.1,
) -> tuple[mujoco.MjModel, mujoco.MjData, Dex5TactileSensor]:
    xml = f"""
    <mujoco model="tactile_fixture">
      <option gravity="0 0 0" timestep="0.001" cone="elliptic"/>
      <worldbody>
        <geom name="thumb_geom" type="sphere" pos="{' '.join(map(str, thumb_position))}" size="0.1" friction="0.8 0.01 0.001"/>
        <geom name="index_geom" type="sphere" pos="{' '.join(map(str, index_position))}" size="0.1" friction="0.8 0.01 0.001"/>
        <geom name="middle_geom" type="sphere" pos="0 2 0" size="0.1"/>
        <geom name="ring_geom" type="sphere" pos="0 3 0" size="0.1"/>
        <geom name="little_geom" type="sphere" pos="0 4 0" size="0.1"/>
        <geom name="support" type="plane" pos="0 0 {support_z}" size="1 1 0.1"/>
        <body name="grasp_object" pos="{' '.join(map(str, object_position))}">
          <freejoint name="object_freejoint"/>
          <geom name="object_geom" type="sphere" size="0.1" mass="1" friction="0.8 0.01 0.001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    object_joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "object_freejoint",
    )
    object_dof_address = int(model.jnt_dofadr[object_joint_id])
    data.qvel[object_dof_address : object_dof_address + 3] = object_velocity
    mujoco.mj_forward(model, data)
    sensor = Dex5TactileSensor(
        model,
        Dex5TactileConfig(
            finger_geoms={
                "thumb": ("thumb_geom",),
                "index": ("index_geom",),
                "middle": ("middle_geom",),
                "ring": ("ring_geom",),
                "little": ("little_geom",),
            },
            object_geoms=("object_geom",),
            command_joint_names=(),
            full_joint_names=(),
        ),
    )
    sensor.reset(data)
    return model, data, sensor


class Dex5TactileTests(unittest.TestCase):
    def test_no_contact(self) -> None:
        _, data, sensor = _fixture(
            thumb_position=(-1.0, 0.0, 0.0),
            index_position=(1.0, 0.0, 0.0),
            support_z=-2.0,
        )
        observation = sensor.observe_tactile(data)
        self.assertEqual(observation.aggregate.total_contact_count, 0)
        for finger in FINGER_NAMES:
            value = observation.fingers[finger]
            self.assertFalse(value.contact)
            self.assertEqual(value.normal_force, 0.0)
            self.assertEqual(value.tangential_force, 0.0)

    def test_one_finger_contact(self) -> None:
        _, data, sensor = _fixture(index_position=(1.0, 0.0, 0.0), support_z=-2.0)
        observation = sensor.observe_tactile(data)
        self.assertTrue(observation.fingers["thumb"].contact)
        self.assertFalse(observation.fingers["index"].contact)
        self.assertEqual(observation.aggregate.contacting_finger_count, 1)

    def test_multiple_finger_contacts(self) -> None:
        _, data, sensor = _fixture(support_z=-2.0)
        observation = sensor.observe_tactile(data)
        self.assertEqual(observation.aggregate.contacting_finger_count, 2)
        self.assertTrue(observation.fingers["thumb"].contact)
        self.assertTrue(observation.fingers["index"].contact)

    def test_support_contact_is_not_tactile(self) -> None:
        _, data, sensor = _fixture(
            thumb_position=(-1.0, 0.0, 0.0),
            index_position=(1.0, 0.0, 0.0),
            support_z=-0.05,
        )
        support_id = mujoco.mj_name2id(
            sensor.model,
            mujoco.mjtObj.mjOBJ_GEOM,
            "support",
        )
        object_id = next(iter(sensor.object_geom_ids))
        support_contacts = [
            data.contact[index]
            for index in range(data.ncon)
            if {int(data.contact[index].geom1), int(data.contact[index].geom2)}
            == {support_id, object_id}
        ]
        self.assertTrue(support_contacts)
        self.assertTrue(any(int(contact.efc_address) >= 0 for contact in support_contacts))
        observation = sensor.observe_tactile(data)
        self.assertEqual(observation.aggregate.total_contact_count, 0)
        self.assertFalse(any(value.contact for value in observation.fingers.values()))

    def test_force_calculation_matches_mujoco(self) -> None:
        model, data, sensor = _fixture(
            index_position=(1.0, 0.0, 0.0),
            object_velocity=(0.0, 1.0, 0.0),
            support_z=-2.0,
        )
        raw = sensor.raw_contacts(data)[0]
        force = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(model, data, raw.contact_id, force)
        self.assertGreaterEqual(raw.normal_force, 0.0)
        self.assertGreaterEqual(raw.tangential_force, 0.0)
        self.assertAlmostEqual(raw.normal_force, max(float(force[0]), 0.0))
        self.assertAlmostEqual(
            raw.tangential_force,
            float(np.linalg.norm(force[1:3])),
        )
        self.assertAlmostEqual(
            raw.total_force,
            float(np.hypot(raw.normal_force, raw.tangential_force)),
        )

    def test_friction_metric(self) -> None:
        _, data, sensor = _fixture(
            index_position=(1.0, 0.0, 0.0),
            object_velocity=(0.0, 1.0, 0.0),
            support_z=-2.0,
        )
        raw = sensor.raw_contacts(data)[0]
        expected_ratio = raw.tangential_force / (
            raw.normal_force + sensor.config.force_epsilon
        )
        expected_margin = (
            raw.friction_coefficient * raw.normal_force - raw.tangential_force
        )
        self.assertAlmostEqual(raw.friction_ratio, expected_ratio)
        self.assertAlmostEqual(raw.friction_margin, expected_margin)

    def test_observation_shape(self) -> None:
        with Dex5PhysicsScene.create(
            SceneConfig(
                simplified=True,
                hand_position=(0.30, 0.0, 0.10),
                bottle_position=(0.0, 0.0, 0.05),
                bottle_support=False,
            )
        ) as scene:
            scene.reset()
            sensor = Dex5TactileSensor.from_scene(scene)
            sensor.reset(scene.data)
            observation = sensor.observe(
                scene.data,
                q_ref=np.zeros(16, dtype=np.float32),
            )
            self.assertEqual(sensor.flatten_tactile(observation.tactile).shape, (54,))
            self.assertEqual(
                sensor.flatten_proprioception(observation.proprioception).shape,
                (80,),
            )
            self.assertEqual(sensor.flatten_object(observation.object).shape, (14,))
            self.assertEqual(sensor.flatten_observation(observation).shape, (148,))

    def test_no_contact_repeated_observations_are_finite(self) -> None:
        _, data, sensor = _fixture(
            thumb_position=(-1.0, 0.0, 0.0),
            index_position=(1.0, 0.0, 0.0),
            support_z=-2.0,
        )
        for _ in range(20):
            observation = sensor.observe_tactile(data)
            vector = sensor.flatten_tactile(observation)
            self.assertTrue(np.all(np.isfinite(vector)))
            self.assertEqual(observation.aggregate.slip_score, 0.0)
            self.assertFalse(observation.aggregate.slip_detected)

    def test_reset_clears_displacement_history(self) -> None:
        _, data, sensor = _fixture(
            thumb_position=(-1.0, 0.0, 0.0),
            index_position=(1.0, 0.0, 0.0),
            support_z=-2.0,
        )
        data.qpos[sensor.object_qpos_address] += 0.05
        mujoco.mj_forward(sensor.model, data)
        before_reset = sensor.observe_object(data)
        self.assertGreater(before_reset.displacement, 0.0)

        sensor.reset(data)

        after_reset = sensor.observe_object(data)
        self.assertEqual(after_reset.displacement, 0.0)
        tactile = sensor.observe_tactile(data)
        self.assertEqual(tactile.aggregate.slip_score, 0.0)

    def test_optional_normalizer_preserves_raw_observation(self) -> None:
        with Dex5PhysicsScene.create(
            SceneConfig(
                simplified=True,
                hand_position=(0.30, 0.0, 0.10),
                bottle_position=(0.0, 0.0, 0.05),
                bottle_support=False,
            )
        ) as scene:
            scene.reset()
            sensor = Dex5TactileSensor.from_scene(scene)
            sensor.reset(scene.data)
            observation = sensor.observe(scene.data, q_ref=np.zeros(16))
            raw_before = sensor.flatten_tactile(observation.tactile).copy()
            normalizer = TactileObservationNormalizer(
                {name: (-1.0, 1.0) for name in sensor.tactile_feature_names()}
            )

            normalized = normalizer.normalize_tactile(sensor, observation)

            self.assertEqual(normalized.shape, (54,))
            self.assertTrue(np.all(np.isfinite(normalized)))
            np.testing.assert_array_equal(
                sensor.flatten_tactile(observation.tactile),
                raw_before,
            )

    def test_logger_raw_contacts_are_opt_in(self) -> None:
        _, data, sensor = _fixture(index_position=(1.0, 0.0, 0.0), support_z=-2.0)
        observation = sensor.observe(data, q_ref=np.empty(0, dtype=np.float64))
        logger = TactileLogger(sensor, include_raw_contacts=True)
        logger.record(observation, frame=0, phase="TEST")

        with tempfile.TemporaryDirectory() as directory:
            artifacts = logger.save(directory, metadata={"seed": 3})
            self.assertIsNotNone(artifacts.raw_contacts_path)
            assert artifacts.raw_contacts_path is not None
            payload = json.loads(
                artifacts.raw_contacts_path.read_text(encoding="utf-8").strip()
            )
            self.assertEqual(len(payload["contacts"]), 1)
            self.assertEqual(payload["contacts"][0]["finger"], "thumb")


if __name__ == "__main__":
    unittest.main()