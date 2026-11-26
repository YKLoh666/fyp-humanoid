from __future__ import annotations

import unittest

import mujoco
import numpy as np

from tactile import Dex5TactileConfig, Dex5TactileSensor


def _moving_hand_fixture(*, use_hand_body: bool = True) -> tuple[mujoco.MjModel, mujoco.MjData, Dex5TactileSensor]:
    """Two finger spheres on a hand that slides along z, squeezing a free sphere."""
    xml = """
    <mujoco model="slip_fixture">
      <option gravity="0 0 0" timestep="0.001" cone="elliptic"/>
      <worldbody>
        <body name="hand">
          <joint name="hand_lift" type="slide" axis="0 0 1"/>
          <geom name="thumb_geom" type="sphere" pos="-0.15 0 0" size="0.1" mass="1" friction="0.8 0.01 0.001"/>
          <geom name="index_geom" type="sphere" pos="0.15 0 0" size="0.1" mass="1" friction="0.8 0.01 0.001"/>
        </body>
        <geom name="middle_geom" type="sphere" pos="0 2 0" size="0.1"/>
        <geom name="ring_geom" type="sphere" pos="0 3 0" size="0.1"/>
        <geom name="little_geom" type="sphere" pos="0 4 0" size="0.1"/>
        <body name="grasp_object">
          <freejoint name="object_freejoint"/>
          <geom name="object_geom" type="sphere" size="0.1" mass="1" friction="0.8 0.01 0.001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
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
            hand_body_name="hand" if use_hand_body else None,
            command_joint_names=(),
            full_joint_names=(),
        ),
    )
    sensor.reset(data)
    return model, data, sensor


def _set_state(model, data, *, hand_z=0.0, hand_vz=0.0, object_z=0.0, object_vz=0.0) -> None:
    hand_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hand_lift")
    object_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "object_freejoint")
    data.qpos[model.jnt_qposadr[hand_joint]] = hand_z
    data.qvel[model.jnt_dofadr[hand_joint]] = hand_vz
    data.qpos[model.jnt_qposadr[object_joint] + 2] = object_z
    data.qvel[model.jnt_dofadr[object_joint] + 2] = object_vz
    mujoco.mj_forward(model, data)


class TactileSlipTests(unittest.TestCase):
    def test_object_carried_by_a_lifting_hand_is_not_slip(self) -> None:
        model, data, sensor = _moving_hand_fixture()
        # Hand and object have both risen 10 cm and move up together at 4 cm/s.
        _set_state(model, data, hand_z=0.10, hand_vz=0.04, object_z=0.10, object_vz=0.04)
        aggregate = sensor.observe_tactile(data).aggregate
        self.assertEqual(aggregate.contacting_finger_count, 2)
        self.assertAlmostEqual(aggregate.slip_speed, 0.0, places=9)
        self.assertAlmostEqual(aggregate.object_displacement, 0.0, places=9)
        self.assertFalse(aggregate.slip_detected)
        # The object state itself is still reported in the world frame.
        self.assertAlmostEqual(sensor.observe_object(data).displacement, 0.10, places=9)

    def test_object_sliding_through_the_fingers_is_slip(self) -> None:
        model, data, sensor = _moving_hand_fixture()
        # The hand rises at 4 cm/s but the object stays behind.
        _set_state(model, data, hand_z=0.0, hand_vz=0.04, object_z=0.0, object_vz=-0.04)
        aggregate = sensor.observe_tactile(data).aggregate
        self.assertAlmostEqual(aggregate.slip_speed, 0.08, places=9)
        self.assertGreaterEqual(aggregate.slip_score, 0.08 / sensor.config.slip_speed_threshold - 1e-9)
        self.assertTrue(aggregate.slip_detected)

    def test_object_displaced_inside_the_hand_is_slip(self) -> None:
        model, data, sensor = _moving_hand_fixture()
        # The hand has risen 10 cm but the object only 5 cm: it slid 5 cm in the grip.
        _set_state(model, data, hand_z=0.10, object_z=0.05)
        aggregate = sensor.observe_tactile(data).aggregate
        self.assertGreater(aggregate.total_contact_count, 0)
        self.assertAlmostEqual(aggregate.object_displacement, 0.05, places=9)
        self.assertTrue(aggregate.slip_detected)

    def test_without_a_hand_body_motion_is_measured_in_the_world_frame(self) -> None:
        model, data, sensor = _moving_hand_fixture(use_hand_body=False)
        _set_state(model, data, hand_z=0.10, hand_vz=0.04, object_z=0.10, object_vz=0.04)
        aggregate = sensor.observe_tactile(data).aggregate
        self.assertAlmostEqual(aggregate.slip_speed, 0.04, places=9)
        self.assertAlmostEqual(aggregate.object_displacement, 0.10, places=9)

    def test_friction_component_uses_the_friction_coefficient(self) -> None:
        model, data, sensor = _moving_hand_fixture()
        observation = sensor.observe_tactile(data)
        capacity = sum(contact.friction_coefficient * contact.normal_force for contact in observation.raw_contacts)
        tangential = sum(contact.tangential_force for contact in observation.raw_contacts)
        self.assertGreater(capacity, 0.0)
        expected = tangential / capacity / sensor.config.slip_friction_ratio_threshold
        # Nothing moves, so the friction term is the only contribution to the score.
        np.testing.assert_allclose(observation.aggregate.slip_score, expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
