"""The ARCTIC ketchup bottle, and where it stands in ketchup_grab_01.

The bottle (``data/ketchup``) is built by ``simulation/arctic_object.py``:
body ``ketchup`` (the bottle, ``bottom.obj``) and ``ketchup_lid`` (the flip
cap, ``top.obj``) on ``ketchup_hinge``. In the ARCTIC object frame the bottle
runs along +x (21 cm, the cap end at x = 0), its body is a 6.4 x 8 cm oval
narrowing to a 5 cm neck, and the bottle axis leans about 4 degrees from x.

Rest pose in ketchup_grab_01
----------------------------
The sequence has no object pose. The bottle stands on the same wooden block
as the laptop in laptop_grab_01 (both sequences share the ARCTIC world frame:
the hands' rest poses at frame 0 agree to 2 cm), so its base is put on that
block's top, z = 0.9425 m. Its position and yaw come from the right hand,
which rests on the bottle at frames 41-45 before lifting it: the pose keeps
every hand keypoint outside the bottle and the fingertips on its surface
(thumb, index, middle and ring tips 9-12 mm from it, the finger radius).
The oval body is nearly symmetric, so the hand cannot tell yaw from yaw + 180
degrees; the open flip cap in ``data/00021.jpg`` points away from the person
(+x, -y), which picks one. ``fit_rest_pose`` repeats the fit.

The photo agrees: rendered with frame 20's head camera, the fitted bottle
lands within about 1 cm of the photographed one (silhouette IoU 0.64, 0.78
after a 1 cm shift; ``python -m simulation.arctic_object --object ketchup
--compare-image data/00021.jpg``). The photo alone is a weak guide to height
for an object this small: a silhouette fit to it put the bottle 8 cm too high,
into the grasping hand.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from simulation.arctic_object import PROJECT_ROOT, ArcticObjectConfig, lid_rotation, read_obj_vertices


KETCHUP_DIR = PROJECT_ROOT / "data" / "ketchup"
SEQUENCE_PATH = PROJECT_ROOT / "data" / "ketchup_grab_01.npz"
# The bottle is held against the palm, so it uses the retargeter's power profile
# (python -m retargeter.arctic_to_dex5 data/ketchup_grab_01.npz --profile power).
RETARGET_DIR = PROJECT_ROOT / "output" / "keypoints" / "ketchup_grab_01_power"
# Top of the wooden block, from the laptop's rest pose in laptop_grab_01.
PEDESTAL_TOP = 0.9425
# Open flip cap in data/00021.jpg (radians) and the world direction it points.
OPEN_CAP_ANGLE = 2.6
CAP_DIRECTION = np.array([0.63, -0.78])

# world_from_object of the standing bottle in ketchup_grab_01. See the module docstring.
KETCHUP_GRAB_01_REST_ROTATION = np.array(
    [
        [0.043781, -0.601300, -0.797823],
        [-0.046430, 0.796501, -0.602851],
        [0.997962, 0.063436, 0.006953],
    ]
)
KETCHUP_GRAB_01_REST_POSITION = np.array([0.006886, -0.069295, 1.139563])

# Grab settings (simulation/arctic_grab.py): one hand at a time wraps the
# bottle, so the palms are not pushed together.
GRAB_SETTINGS = {"grip": 0.6, "squeeze": 0.0, "kp": 20.0, "torque_limit": 0.3}
# ARCTIC head-camera photos of ketchup_grab_01 in data/ (00021.jpg = frame 20).
PHOTOS = ("00021.jpg",)


def config(**overrides) -> ArcticObjectConfig:
    """The bottle. Mass is assumed: 0.25 kg, a part-filled 500 ml squeeze bottle."""
    base = ArcticObjectConfig(
        name="ketchup",
        mesh_dir=KETCHUP_DIR,
        base_mass=0.24,
        lid_mass=0.01,
        hinge_range=(0.0, 2.9),
        hinge_damping=0.002,
        # The cap weighs ~10 g at ~2 cm: 0.002 N m. A little more holds it open.
        hinge_frictionloss=0.01,
        initial_angle=OPEN_CAP_ANGLE,
        rgba=(0.75, 0.15, 0.10, 1.0),
    )
    return replace(base, **overrides)


def rest_pose() -> np.ndarray:
    """4x4 world_from_object of the standing bottle in ketchup_grab_01."""
    pose = np.eye(4)
    pose[:3, :3] = KETCHUP_GRAB_01_REST_ROTATION
    pose[:3, 3] = KETCHUP_GRAB_01_REST_POSITION
    return pose


def _upright_rotation(vertices: np.ndarray) -> np.ndarray:
    """Rotation that stands the bottle on its base (base normal -> world +z)."""
    base = vertices[vertices[:, 0] < vertices[:, 0].min() + 0.003]
    normal = np.linalg.svd(base - base.mean(axis=0))[2][2]
    normal *= np.sign(normal[0])  # towards the cap
    up = np.array([0.0, 0.0, 1.0])
    axis = np.cross(normal, up)
    sin, cos = np.linalg.norm(axis), float(normal @ up)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + skew + skew @ skew * ((1 - cos) / sin**2)


def fit_rest_pose(
    sequence_path: Path = SEQUENCE_PATH,
    *,
    side: str = "right",
    frames: tuple[int, ...] = (41, 42, 43, 44, 45),
    pedestal_top: float = PEDESTAL_TOP,
    cap_direction: np.ndarray = CAP_DIRECTION,
) -> dict:
    """Fit the standing bottle to the hand that rests on it before the lift.

    Unknowns are x, y and yaw (the base stands on ``pedestal_top``). The cost
    pushes every finger keypoint out of the bottle's convex hull and pulls
    each onto the surface at the finger radius (8 mm), fingertips three
    times as strongly. Of the two near-equal yaws 180 degrees apart, the one
    whose open cap points along ``cap_direction`` is kept.
    """
    from scipy.optimize import minimize
    from scipy.spatial import Delaunay, cKDTree

    vertices = read_obj_vertices(KETCHUP_DIR / "bottom.obj")
    tree = cKDTree(vertices[::4])
    hull = Delaunay(vertices[::40])
    upright = _upright_rotation(vertices)
    with np.load(sequence_path) as archive:
        hand = np.asarray(archive[f"{side}_gt_world"], dtype=np.float64)
    keypoints = np.concatenate([hand[frame][1:] for frame in frames])
    tips = np.tile(np.isin(np.arange(1, 21), [4, 8, 12, 16, 20]), len(frames))

    def pose(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y, yaw = params
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ upright
        z = pedestal_top - (vertices @ rotation.T)[:, 2].min()
        return rotation, np.array([x, y, z])

    def cost(params: np.ndarray) -> float:
        rotation, position = pose(params)
        local = (keypoints - position) @ rotation
        distance, _ = tree.query(local)
        inside = hull.find_simplex(local) >= 0
        penetration = np.where(inside, (distance + 0.008) ** 2, np.maximum(0.008 - distance, 0.0) ** 2)
        near = np.minimum((distance - 0.008) ** 2, 0.03**2)
        return float(100 * penetration.sum() + 3 * near[tips].sum() + near[~tips].sum())

    palm = hand[frames[len(frames) // 2]][[0, 5, 9, 13, 17]].mean(axis=0)
    starts = sorted(
        (
            np.array([palm[0] + radius * np.cos(angle), palm[1] + radius * np.sin(angle), yaw])
            for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False)
            for radius in (0.03, 0.05, 0.07, 0.09)
            for yaw in np.linspace(-np.pi, np.pi, 12, endpoint=False)
        ),
        key=cost,
    )[:8]
    candidates = []
    for start in starts:
        for flip in (0.0, np.pi):
            simplex = np.array([start] + [start + step for step in np.diag([0.01, 0.01, 0.3])])
            simplex[:, 2] += flip
            result = minimize(cost, simplex[0], method="Nelder-Mead", options={"initial_simplex": simplex})
            candidates.append(result)
    best_cost = min(result.fun for result in candidates)
    top = read_obj_vertices(KETCHUP_DIR / "top.obj") @ lid_rotation(OPEN_CAP_ANGLE).T

    def cap_alignment(result) -> float:
        rotation, _ = pose(result.x)
        offset = (top.mean(axis=0) @ rotation.T)[:2]
        return float(offset @ cap_direction / np.linalg.norm(offset))

    # Within 5% of the best hand fit, keep the cap pointing the right way.
    good = [result for result in candidates if result.fun <= 1.05 * best_cost]
    chosen = max(good, key=cap_alignment)
    rotation, position = pose(chosen.x)
    local = (hand[frames[len(frames) // 2]] - position) @ rotation
    tip_distance = tree.query(local[[4, 8, 12, 16, 20]])[0]
    world_from_object = np.eye(4)
    world_from_object[:3, :3] = rotation
    world_from_object[:3, 3] = position
    return {
        "world_from_object": world_from_object,
        "cost": float(chosen.fun),
        "fingertip_distance_m": tip_distance,
        "cap_alignment": cap_alignment(chosen),
    }
