"""ARCTIC objects (two rigid parts on one hinge) as articulated MuJoCo bodies.

Every ARCTIC object folder (``data/<object>``) holds ``bottom.obj`` and
``top.obj`` in millimetres in the object frame, and the texture
``material.jpg``. ARCTIC articulates an object by rotating ``top`` about -z
through the object origin by the articulation angle, so each object here is
two bodies: ``<name>`` (the bottom part, free joint ``<name>_freejoint``) and
its child ``<name>_lid`` on the hinge ``<name>_hinge`` (axis (0, 0, -1) at the
origin, 0 = closed). Each part is one mesh geom; MuJoCo collides with its
convex hull.

The objects and where they rest in their ARCTIC sequences are defined in
``simulation/arctic_laptop.py`` and ``simulation/arctic_ketchup.py``.

Run from the repository root:

    python -m simulation.arctic_object --object ketchup --viewer
    python -m simulation.arctic_object --object laptop --write output/laptop_model
    python -m simulation.arctic_object --object laptop --compare-image data/00022.jpg
"""

from __future__ import annotations

import argparse
import functools
import importlib
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import mujoco
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MESH_SCALE = 0.001  # ARCTIC meshes are in millimetres.
HINGE_AXIS = (0.0, 0.0, -1.0)
PARTS = ("bottom", "top")

# Contact classes as in simulation/dex5_physics_scene.py: hand geoms have
# contype 1 / conaffinity 2, the grasped object 2 / 5, floor and supports 4 / 2.
OBJECT_CONTYPE = 2
OBJECT_CONAFFINITY = 5
SUPPORT_CONTYPE = 4
SUPPORT_CONAFFINITY = 2

# The wooden block objects rest on in ARCTIC, the plate under it and a table
# down to the floor. Sizes are estimates from the images; only the block's
# top height matters.
PEDESTAL_HALF_SIZE = (0.08, 0.08, 0.06)
PLATE_HALF_SIZE = (0.26, 0.22, 0.005)

# Objects with a module defining them: name -> module.
OBJECT_MODULES = {"laptop": "simulation.arctic_laptop", "ketchup": "simulation.arctic_ketchup"}


@dataclass(frozen=True)
class ArcticObjectConfig:
    name: str
    mesh_dir: Path
    # ARCTIC has no masses; each object module states its assumption.
    base_mass: float
    lid_mass: float
    hinge_range: tuple[float, float]
    hinge_damping: float
    # Static friction of the hinge, so the lid keeps its angle when carried.
    hinge_frictionloss: float
    friction: tuple[float, float, float] = (1.2, 0.02, 0.001)
    # Hinge angle at rest (MuJoCo qpos0), radians.
    initial_angle: float = 0.0
    texture: bool = True
    texture_size: int = 2048
    rgba: tuple[float, float, float, float] = (0.8, 0.7, 0.6, 1.0)
    # Per-axis scale of both meshes in the object frame (simulation/bottles.py: the ARCTIC
    # ketchup stretched taller, shorter, wider or thinner); 1 = as recorded.
    mesh_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)

    @property
    def lid_body(self) -> str:
        return f"{self.name}_lid"

    @property
    def hinge_joint(self) -> str:
        return f"{self.name}_hinge"

    @property
    def free_joint(self) -> str:
        return f"{self.name}_freejoint"


def object_module(name: str) -> ModuleType:
    """The module defining an object: config(), rest_pose(), its sequence and grab settings."""
    if name not in OBJECT_MODULES:
        raise ValueError(f"Unknown ARCTIC object {name!r}; known: {', '.join(OBJECT_MODULES)}")
    return importlib.import_module(OBJECT_MODULES[name])


def matrix_to_quat(rotation: np.ndarray) -> np.ndarray:
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation, dtype=np.float64).reshape(9))
    return quaternion


@functools.lru_cache(maxsize=256)
def _read_obj_vertices(path: str) -> np.ndarray:
    vertices = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("v "):
                vertices.append([float(value) for value in line.split()[1:4]])
    array = np.asarray(vertices, dtype=np.float64) * MESH_SCALE
    array.setflags(write=False)
    return array


def read_obj_vertices(path: Path) -> np.ndarray:
    """Vertices of an OBJ file, in metres (cached, read-only)."""
    return _read_obj_vertices(str(Path(path).resolve()))


def lid_rotation(angle: float) -> np.ndarray:
    """Rotation of the top part about the hinge axis (-z) by ``angle``."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def object_vertices(config: ArcticObjectConfig, angle: float | None = None) -> np.ndarray:
    """Both parts' vertices in the object frame, the lid at ``angle`` (default: at rest)."""
    angle = config.initial_angle if angle is None else angle
    scale = np.asarray(config.mesh_scale, dtype=np.float64)
    bottom = read_obj_vertices(Path(config.mesh_dir) / "bottom.obj") * scale
    top = (read_obj_vertices(Path(config.mesh_dir) / "top.obj") * scale) @ lid_rotation(angle).T
    return np.vstack([bottom, top])


def resting_height(pose: np.ndarray, config: ArcticObjectConfig) -> float:
    """World z of the lowest vertex at ``pose`` (where the pedestal top must be)."""
    return float((object_vertices(config) @ pose[:3, :3].T + pose[:3, 3])[:, 2].min())


def prepare_texture(config: ArcticObjectConfig, directory: Path) -> Path | None:
    """PNG copy of the object's texture (MuJoCo does not read JPEG)."""
    if not config.texture:
        return None
    source = Path(config.mesh_dir) / "material.jpg"
    if not source.is_file():
        return None
    from PIL import Image

    target = Path(directory) / f"{config.name}_texture.png"
    if not target.is_file():
        image = Image.open(source).convert("RGB")
        if max(image.size) > config.texture_size:
            image = image.resize((config.texture_size, config.texture_size), Image.LANCZOS)
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target)
    return target


def add_object(
    spec: mujoco.MjSpec,
    pose: np.ndarray,
    config: ArcticObjectConfig,
    *,
    texture_path: Path | None = None,
    mesh_paths: dict[str, Path] | None = None,
) -> mujoco.MjsBody:
    """Add the object's assets and bodies to ``spec`` at ``pose`` (world_from_object, 4x4).

    The hinge starts at 0; call ``set_initial_angle`` on the compiled model to
    open the lid to ``config.initial_angle``.
    """
    name = config.name
    mesh_paths = mesh_paths or {part: Path(config.mesh_dir) / f"{part}.obj" for part in PARTS}
    for path in mesh_paths.values():
        if not Path(path).is_file():
            raise FileNotFoundError(f"{name} mesh does not exist: {path}")
    for part, path in mesh_paths.items():
        mesh = spec.add_mesh(name=f"{name}_{part}", file=str(Path(path).resolve().as_posix()))
        mesh.scale = [MESH_SCALE * float(scale) for scale in config.mesh_scale]
    material = None
    if texture_path is not None:
        spec.add_texture(
            name=f"{name}_texture",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str(Path(texture_path).resolve().as_posix()),
        )
        material = spec.add_material(name=f"{name}_material", specular=0.2, shininess=0.2)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"{name}_texture"

    def add_part(body: mujoco.MjsBody, part: str, mass: float) -> None:
        geom = body.add_geom(
            name=f"{name}_{'lid' if part == 'top' else 'base'}_geom",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=f"{name}_{part}",
            mass=mass,
            friction=list(config.friction),
            condim=4,
            contype=OBJECT_CONTYPE,
            conaffinity=OBJECT_CONAFFINITY,
            solref=[0.004, 1.0],
            solimp=[0.95, 0.99, 0.001, 0.5, 2.0],
            rgba=[1.0, 1.0, 1.0, 1.0] if material is not None else list(config.rgba),
        )
        if material is not None:
            geom.material = f"{name}_material"

    base = spec.worldbody.add_body(name=name, pos=list(pose[:3, 3]), quat=list(matrix_to_quat(pose[:3, :3])))
    base.add_freejoint(name=config.free_joint)
    add_part(base, "bottom", config.base_mass)
    lid = base.add_body(name=config.lid_body)
    lid.add_joint(
        name=config.hinge_joint,
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=list(HINGE_AXIS),
        range=list(config.hinge_range),
        limited=mujoco.mjtLimited.mjLIMITED_TRUE,
        damping=config.hinge_damping,
        frictionloss=config.hinge_frictionloss,
        armature=0.001,
    )
    add_part(lid, "top", config.lid_mass)
    return base


def set_initial_angle(model: mujoco.MjModel, config: ArcticObjectConfig) -> None:
    """Make ``config.initial_angle`` the hinge's reset value (qpos0)."""
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, config.hinge_joint)
    model.qpos0[model.jnt_qposadr[joint]] = config.initial_angle


def add_supports(spec: mujoco.MjSpec, centre_xy: np.ndarray, support_top: float, floor: bool = True) -> None:
    """Pedestal block (top at ``support_top``), plate, table and floor under ``centre_xy``."""
    x, y = float(centre_xy[0]), float(centre_xy[1])
    common = dict(contype=SUPPORT_CONTYPE, conaffinity=SUPPORT_CONAFFINITY, condim=4, friction=[1.0, 0.02, 0.001])
    spec.worldbody.add_geom(
        name="pedestal",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(PEDESTAL_HALF_SIZE),
        pos=[x, y, support_top - PEDESTAL_HALF_SIZE[2]],
        rgba=[0.62, 0.45, 0.30, 1.0],
        **common,
    )
    plate_z = support_top - 2 * PEDESTAL_HALF_SIZE[2] - PLATE_HALF_SIZE[2]
    spec.worldbody.add_geom(
        name="support_plate",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(PLATE_HALF_SIZE),
        pos=[x, y + 0.03, plate_z],
        rgba=[0.92, 0.92, 0.90, 1.0],
        **common,
    )
    table_top = plate_z - PLATE_HALF_SIZE[2]
    if table_top > 0.0:
        spec.worldbody.add_geom(
            name="table",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[PLATE_HALF_SIZE[0] - 0.03, PLATE_HALF_SIZE[1] - 0.03, 0.5 * table_top],
            pos=[x, y + 0.03, 0.5 * table_top],
            rgba=[0.35, 0.36, 0.38, 1.0],
            **common,
        )
    if floor:
        spec.worldbody.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[2.0, 2.0, 0.05],
            pos=[0.0, 0.0, 0.0],
            rgba=[0.20, 0.22, 0.25, 1.0],
            **common,
        )


def add_object_on_pedestal(
    spec: mujoco.MjSpec,
    pose: np.ndarray,
    config: ArcticObjectConfig,
    *,
    texture_path: Path | None = None,
    mesh_paths: dict[str, Path] | None = None,
) -> None:
    """The object at ``pose`` and the pedestal under it, its top touching the object."""
    vertices = object_vertices(config) @ pose[:3, :3].T + pose[:3, 3]
    centre_xy = 0.5 * (vertices[:, :2].min(axis=0) + vertices[:, :2].max(axis=0))
    add_supports(spec, centre_xy, float(vertices[:, 2].min()))
    add_object(spec, pose, config, texture_path=texture_path, mesh_paths=mesh_paths)


def _base_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    spec.option.timestep = 0.001
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.worldbody.add_light(pos=[0.0, 0.3, 2.5], dir=[0.0, -0.1, -1.0], diffuse=[0.8, 0.8, 0.8])
    return spec


def standalone_model(
    config: ArcticObjectConfig, pose: np.ndarray, *, texture_path: Path | None = None
) -> mujoco.MjModel:
    """The object resting on its pedestal, with light and floor, lid at its rest angle."""
    spec = _base_spec()
    add_object_on_pedestal(spec, pose, config, texture_path=texture_path)
    model = spec.compile()
    set_initial_angle(model, config)
    return model


def write_png(path: Path, image: np.ndarray) -> None:
    from PIL import Image

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(path)


def camera_render(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_r: np.ndarray,
    cam_t: np.ndarray,
    intrinsics: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """Render from an OpenCV world-to-camera extrinsic and pinhole intrinsics."""
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    model.vis.global_.fovy = float(np.degrees(2.0 * np.arctan(0.5 * height / intrinsics[1, 1])))
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    centre = -cam_r.T @ cam_t
    forward = cam_r[2]
    camera.lookat[:] = centre + forward
    camera.distance = 1.0
    camera.azimuth = float(np.degrees(np.arctan2(forward[1], forward[0])))
    camera.elevation = float(np.degrees(np.arcsin(np.clip(forward[2], -1.0, 1.0))))
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera)
        image = renderer.render()
    # Free cameras keep the horizon level; ARCTIC's head camera is nearly level
    # in roll, so only the principal point offset is corrected here.
    shift_x = int(round(intrinsics[0, 2] - 0.5 * width))
    shift_y = int(round(intrinsics[1, 2] - 0.5 * height))
    return np.roll(np.roll(image, shift_y, axis=0), shift_x, axis=1)


def compare_with_image(
    config: ArcticObjectConfig,
    pose: np.ndarray,
    image_path: Path,
    sequence_path: Path,
    output: Path,
    *,
    frame: int | None = None,
) -> Path:
    """Photo | object at ``pose`` rendered from that frame's head camera | blend."""
    from PIL import Image

    frame = int(Path(image_path).stem) - 1 if frame is None else frame
    with np.load(sequence_path) as archive:
        cam_r = archive["cam_R"][frame]
        cam_t = archive["cam_T"][frame]
        intrinsics = archive["K"]
    photo = np.asarray(Image.open(image_path).convert("RGB"))
    height, width = photo.shape[:2]
    with tempfile.TemporaryDirectory(prefix=f"arctic_{config.name}_") as directory:
        model = standalone_model(config, pose, texture_path=prepare_texture(config, Path(directory)))
        data = mujoco.MjData(model)
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        render = camera_render(model, data, cam_r, cam_t, intrinsics, width, height)
    blend = (0.5 * photo + 0.5 * render).astype(np.uint8)
    write_png(output, np.concatenate([photo, render, blend], axis=1))
    return output


def write_model(directory: Path, config: ArcticObjectConfig, pose: np.ndarray) -> Path:
    """Write a standalone MJCF folder (object on its pedestal, meshes, texture)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meshes = {}
    for part in PARTS:
        meshes[part] = directory / f"{config.name}_{part}.obj"
        shutil.copyfile(Path(config.mesh_dir) / f"{part}.obj", meshes[part])
    texture = prepare_texture(config, directory)
    spec = _base_spec()
    add_object_on_pedestal(spec, pose, config, texture_path=texture, mesh_paths=meshes)
    # MJCF has no qpos0: the lid's rest angle goes into a keyframe named "rest".
    model = spec.compile()
    set_initial_angle(model, config)
    spec.add_key(name="rest", qpos=list(model.qpos0))
    spec.compile()
    xml = spec.to_xml().replace(str(directory.resolve().as_posix()) + "/", "")
    path = directory / f"arctic_{config.name}.xml"
    path.write_text(xml, encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="ARCTIC objects in MuJoCo.")
    parser.add_argument("--object", choices=sorted(OBJECT_MODULES), default="laptop")
    parser.add_argument("--viewer", action="store_true", help="Open the object on its pedestal in the MuJoCo viewer.")
    parser.add_argument("--write", type=Path, default=None, help="Write a standalone MJCF folder here.")
    parser.add_argument("--compare-image", type=Path, default=None, help="An ARCTIC photo (00022.jpg = frame 21).")
    parser.add_argument("--sequence", type=Path, default=None, help="Sequence npz with the cameras (default: the object's).")
    parser.add_argument("--out", type=Path, default=None, help="With --compare-image: output PNG.")
    parser.add_argument("--no-texture", action="store_true")
    args = parser.parse_args()
    if not (args.viewer or args.write or args.compare_image):
        parser.error("choose --viewer, --write and/or --compare-image")
    module = object_module(args.object)
    config = module.config(texture=not args.no_texture)
    pose = module.rest_pose()
    if args.write is not None:
        print(f"model: {write_model(args.write, config, pose)}")
    if args.compare_image is not None:
        sequence = args.sequence or module.SEQUENCE_PATH
        out = args.out or PROJECT_ROOT / "output" / f"{args.object}_model" / f"compare_{args.compare_image.stem}.png"
        print(f"photo | render | blend: {compare_with_image(config, pose, args.compare_image, sequence, out)}")
    if args.viewer:
        from mujoco import viewer as mujoco_viewer

        with tempfile.TemporaryDirectory(prefix=f"arctic_{args.object}_") as directory:
            model = standalone_model(config, pose, texture_path=prepare_texture(config, Path(directory)))
            data = mujoco.MjData(model)
            mujoco.mj_resetData(model, data)
            print("viewer: double-click the lid and Ctrl+right-drag to move it")
            mujoco_viewer.launch(model, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
