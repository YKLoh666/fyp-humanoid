"""Bottles of many shapes for the bottle-general skills (``configs/bottle_chain_sac.yaml``).

The person's ketchup_grab_01 motion stays the demonstration; the robot has to
carry it out on other bottles. The set (``assets/bottles/bottles.json``) is
generated once, deterministically, and stored with its meshes, so every
machine trains and tests on the same bottles:

* four generated families, each split into training, validation (checkpoint
  choice) and test bottles:

  - ``round``: circular body;
  - ``oval``: elliptical body (aspect up to 1.8);
  - ``square``: rounded-rectangle body (superellipse exponent 3.5-6);
  - ``scaled_ketchup``: the ARCTIC ketchup mesh stretched along its axis
    (x 0.75-1.3) and across it (0.75-1.3 each), by ``ArcticObjectConfig.mesh_scale``.

  Generated bodies are 15-27 cm tall and 4.5-10 cm across each way; above the
  shoulder (55-85% of the height) they taper to a 1.0-2.0 cm neck, 2-5 cm long,
  with a closed cap on top;
* real bottles, test only: the ARCTIC ketchup itself and YCB scans
  (``--import-ycb``; Calli et al., the YCB object set, CC BY 4.0).

Every bottle uses ARCTIC's object convention, like ``data/ketchup``: the long
axis is +x, the base at x = -height and the top of the neck at x = 0, the
thinner cross-section direction along y; meshes in millimetres. ``bottom.obj``
is the body (one convex hull for MuJoCo), ``top.obj`` the cap on the object's
hinge, which here is held fixed (zero range), except the ketchup family's flip
cap.

Each bottle stands where the person's ketchup stood at frame 0 (its base
centre on the same spot of the block, cross-section turned the same way,
``rest_pose``), and the person's bottle motion carries over to it rigidly
(``ObjectReference.for_object``).

Shape descriptor (the policy's input with ``observe_shape``): the height, then
the width (y) and depth (z) at 10, 30, 50, 70 and 90% of the height, in cm.

    python -m simulation.bottles --generate                    # assets/bottles from seed 2026
    python -m simulation.bottles --import-ycb DIR/006_mustard_bottle/google_16k/textured.obj ...
    python -m simulation.bottles --list
"""

from __future__ import annotations

import argparse
import functools
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from simulation.arctic_object import PROJECT_ROOT, ArcticObjectConfig, object_vertices, read_obj_vertices

BOTTLES_DIR = PROJECT_ROOT / "assets" / "bottles"
BOTTLE_SET = BOTTLES_DIR / "bottles.json"
KETCHUP_ID = "ketchup"
FAMILIES = ("round", "oval", "square", "scaled_ketchup")
SPLITS = ("train", "validation", "test")
SPLIT_COUNTS = {"train": 15, "validation": 3, "test": 3}  # per generated family
DESCRIPTOR_HEIGHTS = (0.1, 0.3, 0.5, 0.7, 0.9)
DESCRIPTOR_SIZE = 1 + 2 * len(DESCRIPTOR_HEIGHTS)
FAMILY_COLOURS = {
    "round": (0.20, 0.45, 0.80, 1.0),
    "oval": (0.20, 0.65, 0.45, 1.0),
    "square": (0.85, 0.60, 0.15, 1.0),
    "scaled_ketchup": (0.75, 0.15, 0.10, 1.0),
    "ketchup": (0.75, 0.15, 0.10, 1.0),
    "scan": (0.85, 0.85, 0.80, 1.0),
}
# Generated shapes (metres).
HEIGHT_RANGE = (0.15, 0.27)
SIZE_RANGE = (0.045, 0.10)  # width and depth of the body
MAX_ASPECT = 1.8
SHOULDER_RANGE = (0.55, 0.85)  # fraction of the height where the taper begins
NECK_RADIUS_RANGE = (0.010, 0.020)
NECK_LENGTH_RANGE = (0.02, 0.05)
CAP_LENGTH_RANGE = (0.015, 0.025)
SQUARE_EXPONENT_RANGE = (3.5, 6.0)
SCALE_ALONG_RANGE = (0.75, 1.3)
SCALE_ACROSS_RANGE = (0.75, 1.3)
RING_POINTS = 40


@dataclass(frozen=True)
class BottleSpec:
    id: str
    family: str
    split: str
    mesh_dir: str  # relative to the project root
    mesh_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    params: dict[str, float] = field(default_factory=dict)
    descriptor: tuple[float, ...] = ()
    source: str = ""

    @property
    def is_ketchup_mesh(self) -> bool:
        return self.family in ("ketchup", "scaled_ketchup")


# --- the set ------------------------------------------------------------------------------
@functools.lru_cache(maxsize=4)
def _load(path: str) -> dict[str, BottleSpec]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    bottles = {}
    for entry in payload["bottles"]:
        entry = dict(entry)
        entry["mesh_scale"] = tuple(float(v) for v in entry.get("mesh_scale", (1.0, 1.0, 1.0)))
        entry["descriptor"] = tuple(float(v) for v in entry.get("descriptor", ()))
        bottles[entry["id"]] = BottleSpec(**entry)
    return bottles


def load_bottle_set(path: str | Path = BOTTLE_SET) -> dict[str, BottleSpec]:
    """id -> BottleSpec of a bottle set (cached). Relative paths are from the project root."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return _load(str(path.resolve()))


def bottle_ids(bottles: dict[str, BottleSpec], split: str) -> list[str]:
    ids = sorted(bottle_id for bottle_id, spec in bottles.items() if spec.split == split)
    if not ids:
        raise ValueError(f"the bottle set has no {split!r} bottles")
    return ids


def _mesh_dir(spec: BottleSpec) -> Path:
    path = Path(spec.mesh_dir)
    return path if path.is_absolute() else PROJECT_ROOT / path


def object_config(spec: BottleSpec, base: ArcticObjectConfig) -> ArcticObjectConfig:
    """The MuJoCo object of a bottle. ``base``: the person's object (the reference's ketchup config,
    with its recorded cap angle), which the ketchup family keeps (scaled)."""
    if spec.family == "ketchup":
        return base
    if spec.is_ketchup_mesh:
        return replace(base, name="bottle", mesh_scale=tuple(spec.mesh_scale), rgba=FAMILY_COLOURS["scaled_ketchup"])
    return ArcticObjectConfig(
        name="bottle",
        mesh_dir=_mesh_dir(spec),
        base_mass=0.24,
        lid_mass=0.01 if spec.family != "scan" else 0.001,
        hinge_range=(0.0, 0.001),  # the cap is fixed (MuJoCo needs a nonzero range)
        hinge_damping=0.002,
        hinge_frictionloss=0.01,
        initial_angle=0.0,
        texture=False,
        rgba=FAMILY_COLOURS.get(spec.family, FAMILY_COLOURS["scan"]),
        mesh_scale=tuple(spec.mesh_scale),
    )


def body_vertices(config: ArcticObjectConfig) -> np.ndarray:
    """The bottle body's vertices (``bottom.obj``, scaled) in the object frame, metres."""
    return read_obj_vertices(Path(config.mesh_dir) / "bottom.obj") * np.asarray(config.mesh_scale, dtype=np.float64)


def shape_descriptor(vertices: np.ndarray) -> np.ndarray:
    """(11,) cm: height along x, then width (y) and depth (z) at DESCRIPTOR_HEIGHTS of it from the base."""
    x = vertices[:, 0]
    base, height = float(x.min()), float(np.ptp(x))
    values = [height]
    for fraction in DESCRIPTOR_HEIGHTS:
        level = base + fraction * height
        near = np.abs(x - level)
        slab = vertices[near <= max(0.005, float(np.partition(near, min(40, len(near) - 1))[min(40, len(near) - 1)]))]
        values += [float(np.ptp(slab[:, 1])), float(np.ptp(slab[:, 2]))]
    return np.asarray(values) * 100.0


@functools.lru_cache(maxsize=256)
def _descriptor_cached(mesh_dir: str, scale: tuple[float, float, float]) -> tuple[float, ...]:
    vertices = read_obj_vertices(Path(mesh_dir) / "bottom.obj") * np.asarray(scale, dtype=np.float64)
    return tuple(float(v) for v in shape_descriptor(vertices))


def config_descriptor(config: ArcticObjectConfig) -> np.ndarray:
    """The shape descriptor of an object config's body (cached)."""
    return np.asarray(_descriptor_cached(str(Path(config.mesh_dir).resolve()), tuple(config.mesh_scale)))


def _base_centre(vertices: np.ndarray) -> np.ndarray:
    """Mean of the points within 5 mm of the lowest one (world frame)."""
    low = vertices[:, 2] <= vertices[:, 2].min() + 0.005
    return vertices[low].mean(axis=0)


def rest_pose(config: ArcticObjectConfig, person_pose: np.ndarray, person_config: ArcticObjectConfig) -> np.ndarray:
    """world_from_object of the bottle standing where the person's object stands at ``person_pose``:
    upright, its base centre on the same spot of the block, its cross-section turned the same way.
    The ketchup family keeps the person's rotation (its base is the same, scaled)."""
    person = object_vertices(person_config) @ person_pose[:3, :3].T + person_pose[:3, 3]
    target = _base_centre(person)
    support_top = float(person[:, 2].min())
    if config.mesh_dir == person_config.mesh_dir:
        rotation = person_pose[:3, :3].copy()
    else:
        across = person_pose[:3, 1].copy()  # the person's object's y (thin) direction, made horizontal
        across[2] = 0.0
        across /= np.linalg.norm(across)
        up = np.array([0.0, 0.0, 1.0])
        rotation = np.column_stack([up, across, np.cross(up, across)])
    vertices = object_vertices(config) @ rotation.T
    centre = _base_centre(vertices)
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = [target[0] - centre[0], target[1] - centre[1], support_top - float(vertices[:, 2].min())]
    return pose


# --- generated meshes ----------------------------------------------------------------------
def _superellipse(a: float, b: float, exponent: float, points: int = RING_POINTS) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, points, endpoint=False)
    c, s = np.cos(angles), np.sin(angles)
    power = 2.0 / exponent
    return np.column_stack([a * np.sign(c) * np.abs(c) ** power, b * np.sign(s) * np.abs(s) ** power])


def _loft(rings: list[tuple[float, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Closed surface through rings (x, (P, 2) y-z points), each ring counter-clockwise seen from +x,
    with flat ends; faces point outwards."""
    points = len(rings[0][1])
    vertices = [np.array([rings[0][0], 0.0, 0.0])]
    for x, ring in rings:
        vertices += [np.array([x, y, z]) for y, z in ring]
    vertices.append(np.array([rings[-1][0], 0.0, 0.0]))
    faces = []
    first, last = 0, len(vertices) - 1
    ring_start = lambda index: 1 + index * points
    for k in range(points):  # bottom fan, facing -x
        faces.append((first, ring_start(0) + (k + 1) % points, ring_start(0) + k))
    for index in range(len(rings) - 1):
        lower, upper = ring_start(index), ring_start(index + 1)
        for k in range(points):
            k2 = (k + 1) % points
            faces.append((lower + k, lower + k2, upper + k2))
            faces.append((lower + k, upper + k2, upper + k))
    top = ring_start(len(rings) - 1)
    for k in range(points):  # top fan, facing +x
        faces.append((last, top + k, top + (k + 1) % points))
    return np.asarray(vertices), np.asarray(faces)


def profile_bottle(params: dict[str, float]) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """(body, cap) meshes (vertices in metres, faces) of a generated bottle."""
    height, width, depth = params["height"], params["width"], params["depth"]
    exponent, shoulder = params["exponent"], params["shoulder"]
    neck_radius, neck_length, cap_length = params["neck_radius"], params["neck_length"], params["cap_length"]
    neck_start = 1.0 - neck_length / height
    heights = sorted(
        set(np.round(np.concatenate([[0.0, 0.004 / height, 0.012 / height], np.linspace(0.03, shoulder, 8),
                                     np.linspace(shoulder, neck_start, 12), np.linspace(neck_start, 1.0, 4)]), 6))
    )
    rings = []
    for t in heights:
        if t <= shoulder:
            blend = 1.0
        elif t >= neck_start:
            blend = 0.0
        else:
            blend = 0.5 * (1.0 + np.cos(np.pi * (t - shoulder) / (neck_start - shoulder)))
        a = neck_radius + (0.5 * width - neck_radius) * blend
        b = neck_radius + (0.5 * depth - neck_radius) * blend
        inset = {0.0: 0.003}.get(round(t, 6), 0.001 if t * height < 0.005 else 0.0)  # rounded base edge
        rings.append((-height + t * height, _superellipse(a - inset, b - inset, 2.0 + (exponent - 2.0) * blend)))
    body = _loft(rings)
    cap_radius = neck_radius + 0.002
    circle = _superellipse(cap_radius, cap_radius, 2.0, 24)
    cap = _loft([(-0.002, circle), (cap_length - 0.002, 0.97 * circle)])
    return body, cap


def write_obj(path: Path, vertices: np.ndarray, faces: np.ndarray, comment: str = "") -> None:
    """OBJ in millimetres (ARCTIC's unit), 1-based faces."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {comment}"] if comment else []
    lines += [f"v {x * 1000:.3f} {y * 1000:.3f} {z * 1000:.3f}" for x, y, z in vertices]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sample_params(family: str, rng: np.random.Generator) -> dict[str, float]:
    if family == "scaled_ketchup":
        return {
            "scale_along": float(rng.uniform(*SCALE_ALONG_RANGE)),
            "scale_y": float(rng.uniform(*SCALE_ACROSS_RANGE)),
            "scale_z": float(rng.uniform(*SCALE_ACROSS_RANGE)),
        }
    while True:
        width = float(rng.uniform(*SIZE_RANGE))
        depth = width if family == "round" else float(rng.uniform(*SIZE_RANGE))
        if family == "oval" and not 1.15 <= max(width, depth) / min(width, depth) <= MAX_ASPECT:
            continue
        if max(width, depth) / min(width, depth) <= MAX_ASPECT:
            break
    width, depth = sorted((width, depth))  # the thinner direction along y, as the ketchup's
    neck_radius = float(min(rng.uniform(*NECK_RADIUS_RANGE), 0.5 * width - 0.006))
    return {
        "height": float(rng.uniform(*HEIGHT_RANGE)),
        "width": width,
        "depth": depth,
        "exponent": 2.0 if family in ("round", "oval") else float(rng.uniform(*SQUARE_EXPONENT_RANGE)),
        "shoulder": float(rng.uniform(*SHOULDER_RANGE)),
        "neck_radius": neck_radius,
        "neck_length": float(rng.uniform(*NECK_LENGTH_RANGE)),
        "cap_length": float(rng.uniform(*CAP_LENGTH_RANGE)),
    }


def _relative(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def generate(output: Path = BOTTLES_DIR, seed: int = 2026) -> list[BottleSpec]:
    """Write the generated families and the ketchup entry; keeps scans already in ``bottles.json``."""
    from simulation import arctic_ketchup

    rng = np.random.default_rng(seed)
    output = Path(output)
    specs = []
    ketchup = arctic_ketchup.config(texture=False)
    for family in FAMILIES:
        index = 0
        for split in SPLITS:
            for _ in range(SPLIT_COUNTS[split]):
                bottle_id = f"{family}_{index:02d}"
                index += 1
                params = _sample_params(family, rng)
                if family == "scaled_ketchup":
                    scale = (params["scale_along"], params["scale_y"], params["scale_z"])
                    config = replace(ketchup, mesh_scale=scale)
                    spec = BottleSpec(bottle_id, family, split, _relative(arctic_ketchup.KETCHUP_DIR), scale, params)
                else:
                    (body, body_faces), (cap, cap_faces) = profile_bottle(params)
                    directory = output / bottle_id
                    write_obj(directory / "bottom.obj", body, body_faces, f"{bottle_id} body, simulation/bottles.py")
                    write_obj(directory / "top.obj", cap, cap_faces, f"{bottle_id} cap")
                    spec = BottleSpec(bottle_id, family, split, _relative(directory), (1.0, 1.0, 1.0), params)
                    config = replace(ketchup, mesh_dir=directory)
                specs.append(replace(spec, descriptor=tuple(round(float(v), 3) for v in shape_descriptor(body_vertices(config)))))
    descriptor = shape_descriptor(body_vertices(ketchup))
    specs.append(BottleSpec(KETCHUP_ID, "ketchup", "test", _relative(arctic_ketchup.KETCHUP_DIR),
                            descriptor=tuple(round(float(v), 3) for v in descriptor), source="ARCTIC ketchup_grab_01"))
    existing = load_bottle_set(output / "bottles.json") if (output / "bottles.json").is_file() else {}
    specs += [spec for spec in existing.values() if spec.family == "scan"]
    save_bottle_set(output / "bottles.json", specs, seed)
    return specs


def save_bottle_set(path: Path, specs: list[BottleSpec], seed: int | None = None) -> None:
    payload = {"seed": seed, "bottles": [asdict(spec) for spec in specs]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    _load.cache_clear()


# --- scanned bottles (YCB) ---------------------------------------------------------------------
def read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (file units) and triangle faces (0-based) of an OBJ; polygons are fanned."""
    vertices, faces = [], []
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("v "):
                vertices.append([float(value) for value in line.split()[1:4]])
            elif line.startswith("f "):
                indices = [int(token.split("/")[0]) for token in line.split()[1:]]
                indices = [index - 1 if index > 0 else len(vertices) + index for index in indices]
                faces += [(indices[0], indices[k], indices[k + 1]) for k in range(1, len(indices) - 1)]
    return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def orient_scan(vertices: np.ndarray) -> np.ndarray:
    """A scanned standing bottle (metres) in the convention: its longest bounding-box axis -> x with
    the base (the wider end) at x = -height and the top at 0, the thinner other axis -> y, centred."""
    extents = np.ptp(vertices, axis=0)
    along = int(np.argmax(extents))
    others = sorted((axis for axis in range(3) if axis != along), key=lambda axis: extents[axis])
    points = vertices[:, [along, others[0], others[1]]].copy()
    x = points[:, 0]
    span = float(np.ptp(x))

    def area(low: bool) -> float:
        end = x <= x.min() + 0.05 * span if low else x >= x.max() - 0.05 * span
        return float(np.ptp(points[end, 1]) * np.ptp(points[end, 2]))

    if area(low=False) > area(low=True):  # base at the high end: turn over (about z, keeps handedness)
        points[:, 0] *= -1.0
        points[:, 1] *= -1.0
    if np.linalg.det(np.eye(3)[[along, others[0], others[1]]]) < 0:
        points[:, 2] *= -1.0  # a reflection would turn the mesh inside out
    points[:, 0] -= points[:, 0].max()
    points[:, 1:] -= 0.5 * (points[:, 1:].min(axis=0) + points[:, 1:].max(axis=0))
    return points


def import_scan(obj_path: Path, bottle_id: str, *, output: Path = BOTTLES_DIR, units: float = 1.0, source: str = "") -> BottleSpec:
    """A scanned bottle as a test bottle: the oriented scan as ``bottom.obj`` and a tiny cap inside it."""
    vertices, faces = read_obj(Path(obj_path))
    vertices = orient_scan(vertices * units)
    directory = Path(output) / bottle_id
    write_obj(directory / "bottom.obj", vertices, faces, f"{bottle_id}: {source}")
    height = float(np.ptp(vertices[:, 0]))
    dummy = np.array([[-0.2 * height, 0.0, 0.0], [-0.2 * height - 0.004, 0.004, 0.0],
                      [-0.2 * height - 0.004, -0.002, 0.0035], [-0.2 * height - 0.004, -0.002, -0.0035]])
    write_obj(directory / "top.obj", dummy, np.array([[0, 2, 1], [0, 3, 2], [0, 1, 3], [1, 2, 3]]), "hidden placeholder cap")
    from simulation import arctic_ketchup

    config = replace(arctic_ketchup.config(texture=False), mesh_dir=directory, mesh_scale=(1.0, 1.0, 1.0))
    descriptor = tuple(round(float(v), 3) for v in shape_descriptor(body_vertices(config)))
    spec = BottleSpec(bottle_id, "scan", "test", _relative(directory), descriptor=descriptor, source=source)
    path = Path(output) / "bottles.json"
    specs = [s for s in (load_bottle_set(path).values() if path.is_file() else []) if s.id != bottle_id]
    save_bottle_set(path, specs + [spec], json.loads(path.read_text(encoding="utf-8")).get("seed") if path.is_file() else None)
    return spec


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or list the bottle set for the bottle-general skills.")
    parser.add_argument("--generate", action="store_true", help="Write the generated families (seed --seed).")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--import-ycb", type=Path, nargs="*", default=[],
                        help="YCB google_16k textured.obj files (metres); the id is ycb_<name after the number>.")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--output", type=Path, default=BOTTLES_DIR)
    args = parser.parse_args()
    if args.generate:
        specs = generate(args.output, args.seed)
        print(f"wrote {len(specs)} bottles to {args.output}")
    for path in args.import_ycb:
        name = Path(path).resolve().parents[1].name  # e.g. 006_mustard_bottle
        bottle_id = "ycb_" + name.split("_", 1)[1]
        spec = import_scan(path, bottle_id, output=args.output, source=f"YCB {name} (google_16k), CC BY 4.0")
        print(f"imported {spec.id}: descriptor {spec.descriptor}")
    if args.list or not (args.generate or args.import_ycb):
        for spec in load_bottle_set(args.output / "bottles.json").values():
            h, *rest = spec.descriptor
            print(f"{spec.id:20s} {spec.family:15s} {spec.split:10s} height {h:5.1f} cm  "
                  f"width {min(rest[0::2]):4.1f}-{max(rest[0::2]):4.1f}  depth {min(rest[1::2]):4.1f}-{max(rest[1::2]):4.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
