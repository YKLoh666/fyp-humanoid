"""The ARCTIC laptop, and where it rests in laptop_grab_01.

The laptop (``data/laptop``) is built by ``simulation/arctic_object.py``:
body ``laptop`` (the base) and ``laptop_lid`` on ``laptop_hinge``. In the
ARCTIC object frame the laptop is closed, its long side runs along z (about
33 cm), its depth along x (20 cm) and the lid lies on the -y side of the base.

Rest pose in laptop_grab_01
---------------------------
The exported sequence has no object pose, so the pose where the laptop rests
before the grab was fitted to the image of frame 21 (``data/00022.jpg``): the
laptop's outline, projected with that frame's camera (``cam_R``, ``cam_T``,
``K``), was matched to the segmented wood pixels, with the laptop lying flat
(IoU 0.977; ``fit_rest_pose`` repeats the fit). The fitted pose agrees with
the hands: at frames 42-46, when both hands close on the laptop, their palm
centres sit at its two short ends (x = +-0.19 m) at mid-thickness (z = 0.967 m).
Which long edge carries the hinge was checked against the lid logo
(``python -m simulation.arctic_object --object laptop --compare-image data/00022.jpg``).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from simulation.arctic_object import PROJECT_ROOT, ArcticObjectConfig, read_obj_vertices


LAPTOP_DIR = PROJECT_ROOT / "data" / "laptop"
SEQUENCE_PATH = PROJECT_ROOT / "data" / "laptop_grab_01.npz"
RETARGET_DIR = PROJECT_ROOT / "output" / "keypoints" / "laptop_grab_01"

# world_from_object of the resting laptop in laptop_grab_01 (ARCTIC world
# frame, z up, metres). See the module docstring.
LAPTOP_GRAB_01_REST_ROTATION = np.array(
    [
        [-0.012995, 0.001302, -0.999915],
        [0.985896, 0.166885, -0.012595],
        [0.166854, -0.985975, -0.003453],
    ]
)
LAPTOP_GRAB_01_REST_POSITION = np.array([0.030123, -0.152005, 0.95752])

# Grab settings (simulation/arctic_grab.py). The hands pinch the two short
# ends; a 0.6 kg laptop slips out of the bottle experiments' finger PD
# (kp 8, 0.1 N m), so the PD is stiffer and stronger (still below the
# 0.93 N m effort in the Dex5 URDF) and both palms close 2 cm further.
GRAB_SETTINGS = {"grip": 1.0, "squeeze": 0.02, "kp": 20.0, "torque_limit": 0.3}
# ARCTIC head-camera photos of laptop_grab_01 in data/ (00069.jpg = frame 68).
PHOTOS = ("00001.jpg", "00002.jpg", "00022.jpg", "00069.jpg", "00075.jpg", "00285.jpg", "00318.jpg", "00388.jpg", "00437.jpg", "00493.jpg")


def config(**overrides) -> ArcticObjectConfig:
    """The laptop. Masses are assumed: about 0.6 kg suits a 20 x 33 x 3 cm wooden mock-up."""
    base = ArcticObjectConfig(
        name="laptop",
        mesh_dir=LAPTOP_DIR,
        base_mass=0.36,
        lid_mass=0.24,
        hinge_range=(0.0, 2.6),
        hinge_damping=0.05,
        # Holds the lid against its own weight (about 0.24 N m when level), like
        # a real laptop hinge, so the laptop stays closed while it is carried.
        hinge_frictionloss=0.4,
        rgba=(0.82, 0.70, 0.55, 1.0),
    )
    return replace(base, **overrides)


def rest_pose() -> np.ndarray:
    """4x4 world_from_object of the resting laptop in laptop_grab_01."""
    pose = np.eye(4)
    pose[:3, :3] = LAPTOP_GRAB_01_REST_ROTATION
    pose[:3, 3] = LAPTOP_GRAB_01_REST_POSITION
    return pose


@dataclass(frozen=True)
class LaptopBox:
    """Oriented bounding box of the closed laptop, in the object frame (metres).

    ``axes`` columns: depth, lid normal (pointing out of the lid), long side.
    """

    axes: np.ndarray
    centre: np.ndarray
    half_size: np.ndarray

    def signed_distance(self, points: np.ndarray, world_from_object: np.ndarray) -> np.ndarray:
        """Signed distance of world points to the box (negative inside)."""
        local = (np.asarray(points, dtype=np.float64) - world_from_object[:3, 3]) @ world_from_object[:3, :3]
        q = np.abs((local - self.centre) @ self.axes) - self.half_size
        return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(q.max(axis=-1), 0.0)


@functools.lru_cache(maxsize=4)
def laptop_box(mesh_dir: Path = LAPTOP_DIR) -> LaptopBox:
    vertices = np.vstack([read_obj_vertices(Path(mesh_dir) / f"{part}.obj") for part in ("bottom", "top")])
    centred = vertices - vertices.mean(axis=0)
    normal = np.linalg.svd(centred, full_matrices=False)[2][2]
    normal *= np.sign(normal @ np.array([0.2, -1.0, 0.0]))  # lid side
    depth = np.cross(normal, [0.0, 0.0, 1.0])
    depth /= np.linalg.norm(depth)
    long_axis = np.cross(depth, normal)
    axes = np.stack([depth, normal, long_axis], axis=1)
    projected = vertices @ axes
    lower, upper = projected.min(axis=0), projected.max(axis=0)
    return LaptopBox(axes=axes, centre=axes @ (0.5 * (lower + upper)), half_size=0.5 * (upper - lower))


def fit_rest_pose(image_path: Path, sequence_path: Path = SEQUENCE_PATH, *, frame: int | None = None) -> dict:
    """Fit a flat laptop pose (x, y, z, yaw) to the wood pixels of one image.

    Returns the box centre, yaw and IoU. The laptop's oriented bounding box is
    projected with the frame's camera and its convex outline compared with the
    pixels whose red channel clearly exceeds blue (the light wood) over the
    white plate and dark floor.
    """
    from PIL import Image, ImageDraw
    from scipy.optimize import minimize
    from scipy.spatial import ConvexHull

    frame = int(Path(image_path).stem) - 1 if frame is None else frame
    with np.load(sequence_path) as archive:
        cam_r = archive["cam_R"][frame]
        cam_t = archive["cam_T"][frame]
        intrinsics = archive["K"]
    image = np.asarray(Image.open(image_path).convert("RGB")).astype(np.float64)
    mask = (image[..., 0] - image[..., 2] > 22) & (image[..., 0] > 120)
    height, width = mask.shape

    half = laptop_box().half_size
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half

    def outline(params: np.ndarray) -> np.ndarray:
        x, y, z, yaw = params
        long_world = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        rotation = np.stack([np.cross(up, long_world), up, long_world], axis=1)
        camera_points = (corners @ rotation.T + [x, y, z]) @ cam_r.T + cam_t
        pixels = camera_points @ intrinsics.T
        pixels = pixels[:, :2] / pixels[:, 2:]
        hull = pixels[ConvexHull(pixels).vertices]
        canvas = Image.new("L", (width, height), 0)
        ImageDraw.Draw(canvas).polygon([tuple(point) for point in hull], fill=1)
        return np.asarray(canvas).astype(bool)

    def cost(params: np.ndarray) -> float:
        silhouette = outline(params)
        return 1.0 - (silhouette & mask).sum() / max((silhouette | mask).sum(), 1)

    # Height and distance along the viewing ray trade off, so search both first.
    start = min(
        (np.array([0.0, y, z, 0.0]) for z in np.arange(0.85, 1.05, 0.02) for y in np.arange(-0.15, 0.05, 0.01)),
        key=cost,
    )
    result = minimize(cost, start, method="Powell", options={"xtol": 1e-5, "ftol": 1e-6})
    return {"box_centre": result.x[:3], "yaw": float(result.x[3]), "iou": 1.0 - float(result.fun)}
