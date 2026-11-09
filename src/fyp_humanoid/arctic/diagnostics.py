from __future__ import annotations

import numpy as np

from ..core import BONES
from .core import MANO_TO_OPENPOSE, TIPS


# --------------------------------------------------------------------------- structure inspection
def _short(x, n=70):
    s = repr(x)
    return s if len(s) <= n else s[: n - 3] + "..."


def describe(obj, name: str = "root", max_depth: int = 3, max_items: int = 8, _depth: int = 0):
    """Print the nested structure: dict keys, array shapes/dtypes, list lengths, scalar values."""
    pad = "  " * _depth
    if isinstance(obj, np.ndarray):
        print(f"{pad}{name}: ndarray {obj.shape} {obj.dtype}")
    elif isinstance(obj, dict):
        keys = list(obj)
        more = f" ... (+{len(keys) - max_items})" if len(keys) > max_items else ""
        print(f"{pad}{name}: dict[{len(keys)}] keys={[str(k) for k in keys[:max_items]]}{more}")
        if _depth < max_depth:
            for k in keys[:max_items]:
                describe(obj[k], str(k), max_depth, max_items, _depth + 1)
    elif isinstance(obj, (list, tuple)):
        first = _short(obj[0]) if len(obj) else None
        print(f"{pad}{name}: {type(obj).__name__}[{len(obj)}] first={first}")
    else:
        print(f"{pad}{name}: {type(obj).__name__} = {_short(obj)}")


def find_keys(obj, substr: str, _path: str = "") -> list[str]:
    """Paths of all dict keys containing `substr` (case-insensitive), searched recursively."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{_path}/{k}"
            if substr.lower() in str(k).lower():
                found.append(p)
            found += find_keys(v, substr, p)
    return found


def find_array(d: dict, name: str):
    """d[name], or the first d[sub][name] one level down. Raises KeyError listing what exists."""
    if name in d:
        return d[name]
    for sub in d.values():
        if isinstance(sub, dict) and name in sub:
            return sub[name]
    raise KeyError(f"{name!r} not found; top-level keys: {list(d)}")


# --------------------------------------------------------------------------- joint order
def joint_order_report(joints: np.ndarray, perm: np.ndarray = MANO_TO_OPENPOSE) -> dict:
    """Check an assumed joint order. joints: (T,21,3) in the SOURCE order; perm maps it to OpenPose order.

    In a MANO hand, a bone between two kinematically connected joints keeps a constant length
    whatever the pose, while the distance between unrelated joints changes. So with the right order
    the 15 non-tip bones have (near) zero spread over time. Tip bones are excluded because
    fingertips come from mesh vertices and vary slightly.
    """
    J = np.asarray(joints, dtype=np.float64)[:, perm]
    a, b = np.array(BONES).T
    lengths = np.linalg.norm(J[:, b] - J[:, a], axis=-1)                     # (T,20)
    rigid = np.array([bone[1] not in TIPS for bone in BONES])
    mean, std = np.nanmean(lengths, axis=0), np.nanstd(lengths, axis=0)
    overall = float(np.nanmedian(mean))
    return {
        "mean_length": mean, "std_length": std, "rigid_mask": rigid,
        "max_rigid_std": float(std[rigid].max()),
        "median_bone_length": overall,
        "units_guess": "metres" if overall < 1.0 else "millimetres",
    }
