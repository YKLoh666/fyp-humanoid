from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from simulation import arctic_ketchup, arctic_laptop
from simulation.arctic_object import object_module, resting_height, standalone_model, write_model


def _has_meshes(module) -> bool:
    mesh_dir = module.config().mesh_dir
    return (mesh_dir / "top.obj").is_file() and (mesh_dir / "bottom.obj").is_file()


def _has_grab_inputs(module) -> bool:
    return (
        _has_meshes(module)
        and module.SEQUENCE_PATH.is_file()
        and (module.RETARGET_DIR / "right" / "robot_base_pose.npy").is_file()
        and (module.RETARGET_DIR / "left" / "robot_base_pose.npy").is_file()
    )


def _settle(model: mujoco.MjModel, name: str, steps: int = 1000) -> tuple[float, float]:
    """Displacement (m) and hinge change (rad) of an object left alone on its pedestal."""
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    hinge = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_hinge")]
    start, angle = data.xpos[body].copy(), float(data.qpos[hinge])
    for _ in range(steps):
        mujoco.mj_step(model, data)
    return float(np.linalg.norm(data.xpos[body] - start)), abs(float(data.qpos[hinge]) - angle)


@unittest.skipUnless(_has_meshes(arctic_laptop), "ARCTIC laptop meshes are not in data/laptop")
class ArcticLaptopModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = arctic_laptop.config(texture=False)
        cls.model = standalone_model(cls.config, arctic_laptop.rest_pose())

    def test_two_bodies_joined_by_the_arctic_hinge(self) -> None:
        model = self.model
        hinge = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "laptop_hinge")
        lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "laptop_lid")
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "laptop")
        self.assertEqual(int(model.body_parentid[lid]), base)
        np.testing.assert_allclose(model.jnt_axis[hinge], [0.0, 0.0, -1.0])
        np.testing.assert_allclose(model.jnt_range[hinge], self.config.hinge_range)
        self.assertAlmostEqual(
            float(model.body_subtreemass[base]), self.config.base_mass + self.config.lid_mass, places=6
        )

    def test_opening_lifts_the_lid_off_the_base(self) -> None:
        data = mujoco.MjData(self.model)
        lid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "laptop_lid")
        hinge = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "laptop_hinge")]
        mujoco.mj_forward(self.model, data)
        closed_z = float(data.xipos[lid][2])
        data.qpos[hinge] = 1.2
        mujoco.mj_forward(self.model, data)
        self.assertGreater(float(data.xipos[lid][2]) - closed_z, 0.05)

    def test_box_is_a_closed_laptop(self) -> None:
        box = arctic_laptop.laptop_box()
        np.testing.assert_allclose(box.axes.T @ box.axes, np.eye(3), atol=1e-9)
        np.testing.assert_allclose(box.half_size, [0.100, 0.0155, 0.163], atol=0.003)  # about 20 x 3 x 33 cm
        pose = arctic_laptop.rest_pose()
        centre = pose[:3, :3] @ box.centre + pose[:3, 3]
        self.assertLess(float(box.signed_distance(centre[None], pose)[0]), -0.015)
        above = centre + [0.0, 0.0, 0.05]
        self.assertAlmostEqual(float(box.signed_distance(above[None], pose)[0]), 0.05 - box.half_size[1], delta=0.002)

    def test_rest_pose_lies_flat_with_the_lid_up(self) -> None:
        lid_normal = arctic_laptop.rest_pose()[:3, :3] @ arctic_laptop.laptop_box().axes[:, 1]
        self.assertGreater(float(lid_normal[2]), 0.999)
        self.assertAlmostEqual(resting_height(arctic_laptop.rest_pose(), self.config), 0.9425, delta=0.003)

    def test_laptop_stays_put_on_the_pedestal(self) -> None:
        moved, hinge_change = _settle(self.model, "laptop", steps=500)
        self.assertLess(moved, 0.003)
        self.assertLess(hinge_change, 0.01)

    def test_written_model_loads_on_its_own(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_model(Path(directory), self.config, arctic_laptop.rest_pose())
            model = mujoco.MjModel.from_xml_path(str(path))
            self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "laptop_hinge"), 0)


@unittest.skipUnless(_has_meshes(arctic_ketchup), "ARCTIC ketchup meshes are not in data/ketchup")
class ArcticKetchupModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = arctic_ketchup.config(texture=False)
        cls.model = standalone_model(cls.config, arctic_ketchup.rest_pose())

    def test_object_registry_finds_both_objects(self) -> None:
        self.assertIs(object_module("ketchup"), arctic_ketchup)
        self.assertIs(object_module("laptop"), arctic_laptop)
        with self.assertRaises(ValueError):
            object_module("mug")

    def test_bottle_stands_upright_on_the_shared_pedestal(self) -> None:
        pose = arctic_ketchup.rest_pose()
        np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        self.assertGreater(float(pose[2, 0]), 0.99)  # bottle axis (object x) up
        self.assertAlmostEqual(resting_height(pose, self.config), arctic_ketchup.PEDESTAL_TOP, delta=1e-4)

    def test_cap_starts_open_and_stays_open(self) -> None:
        data = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, data)
        hinge = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ketchup_hinge")]
        self.assertAlmostEqual(float(data.qpos[hinge]), arctic_ketchup.OPEN_CAP_ANGLE)
        moved, hinge_change = _settle(self.model, "ketchup")
        self.assertLess(moved, 0.015)
        self.assertLess(hinge_change, 0.05)

    def test_fit_reproduces_the_rest_pose_from_the_hand(self) -> None:
        if not arctic_ketchup.SEQUENCE_PATH.is_file():
            self.skipTest("ketchup_grab_01.npz is missing")
        result = arctic_ketchup.fit_rest_pose()
        np.testing.assert_allclose(result["world_from_object"], arctic_ketchup.rest_pose(), atol=1e-4)
        # Thumb, index, middle and ring tips touch the bottle (finger radius ~1 cm).
        self.assertTrue(np.all(result["fingertip_distance_m"][:4] < 0.016))
        self.assertGreater(result["cap_alignment"], 0.9)

    def test_written_model_keeps_the_open_cap_in_a_keyframe(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_model(Path(directory), self.config, arctic_ketchup.rest_pose())
            model = mujoco.MjModel.from_xml_path(str(path))
            key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "rest")
            hinge = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ketchup_hinge")]
            self.assertAlmostEqual(float(model.key_qpos[key, hinge]), arctic_ketchup.OPEN_CAP_ANGLE, places=5)


class ArcticGrabTests(unittest.TestCase):
    @unittest.skipUnless(_has_grab_inputs(arctic_laptop), "laptop_grab_01 data or its retargeted sequences are missing")
    def test_both_hands_lift_the_laptop_off_the_pedestal(self) -> None:
        from simulation.arctic_grab import grab_config, run

        config = grab_config("laptop", object_config=arctic_laptop.config(texture=False), end_frame=64)
        result = run(arctic_laptop.RETARGET_DIR, config, progress=False)
        self.assertIsNotNone(result.summary["first_both_hands_contact_frame"])
        self.assertGreater(result.summary["max_lift_cm"], 15.0)
        self.assertFalse(bool(result.pedestal_contact[-1]))
        self.assertLess(result.summary["max_hinge_deg"], 10.0)

    @unittest.skipUnless(_has_grab_inputs(arctic_ketchup), "ketchup_grab_01 data or its retargeted sequences are missing")
    def test_right_hand_lifts_the_ketchup(self) -> None:
        from simulation.arctic_grab import grab_config, run

        config = grab_config("ketchup", object_config=arctic_ketchup.config(texture=False), end_frame=60)
        result = run(arctic_ketchup.RETARGET_DIR, config, progress=False)
        self.assertGreater(result.summary["max_lift_cm"], 5.0)
        self.assertGreater(result.summary["lifted_by_hand_frames"]["right"], 5)
        self.assertEqual(result.summary["lifted_by_hand_frames"]["left"], 0)
        self.assertFalse(bool(result.pedestal_contact[-1]))


if __name__ == "__main__":
    unittest.main()
