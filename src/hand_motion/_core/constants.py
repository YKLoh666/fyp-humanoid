"""Shared constants. Joint order everywhere: OpenPose-21
(0 wrist, 1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky)."""

import os
import pickle

import numpy as np

SIDES = ("left", "right")
N_JOINTS = 21
WRIST, THUMB_TIP, INDEX_TIP = 0, 4, 8
FINGERTIP_INDICES = [4, 8, 12, 16, 20]     # thumb, index, middle, ring, pinky

# ARCTIC ego images after the 0.3 resize (2800x2000 -> 840x600). Per-sequence
# `img_wh` in the .npz overrides this; these are only fallbacks for old .npz.
IMG_W, IMG_H = 840, 600

BONE_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]

# ARCTIC order: 0 wrist | thumb 13-16 | index 1-3,17 | middle 4-6,18 | ring 10-12,19 | pinky 7-9,20
ARCTIC_TO_OPENPOSE = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
# MANO fingertip vertices (thumb..pinky). Verified in the pilot: GT built with these matches ARCTIC's stored joints.
TIP_VERTEX_IDS = [744, 320, 443, 554, 671]

# 21-joint MANO kinematic tree (20 edges) — used for bone-length loss & edges
MANO_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (0, 9), (9, 10), (10, 11), (11, 12),   # middle
    (0, 13), (13, 14), (14, 15), (15, 16), # ring
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
]


# --------------------------------------------------------------------- MANO faces
_MANO_FACES = None


def _lazy_mano_faces(mano_dir=None):
    """Load the MANO_RIGHT.pkl triangle faces once. `mano_dir` may be omitted if
    the MANO_DIR environment variable is set (which `Config` already relies on)."""
    global _MANO_FACES
    if _MANO_FACES is None:
        if mano_dir is None:
            mano_dir = os.environ.get("MANO_DIR")
        if mano_dir is None:
            raise RuntimeError(
                "MANO faces requested but no mano_dir was given and MANO_DIR is not set. "
                "Call `mano_hand_faces(cfg.mano_dir)` first, or export MANO_DIR."
            )
        with open(os.path.join(str(mano_dir), "mano", "MANO_RIGHT.pkl"), "rb") as f:
            mano = pickle.load(f, encoding="latin1")
        _MANO_FACES = np.asarray(mano["f"], np.int32)
    return _MANO_FACES


def mano_hand_faces(mano_dir=None):
    """Public accessor: (F,3) triangle faces of the MANO hand. Safe to call from
    `visibility.py` and `arctic/objects.py`; caches internally."""
    return _lazy_mano_faces(mano_dir)


def __getattr__(name):
    """PEP 562: allow `from hand_motion._core.constants import MANO_HAND_FACES` as a lazy attribute.
    Only resolves after `mano_hand_faces(dir)` has been called once, or after
    MANO_DIR is in the environment — otherwise raises a clear AttributeError so
    callers switch to `mano_hand_faces(dir)`."""
    if name == "MANO_HAND_FACES":
        if _MANO_FACES is None:
            raise AttributeError(
                "MANO_HAND_FACES is not loaded yet. Call `constants.mano_hand_faces(cfg.mano_dir)` "
                "before accessing the module attribute, or set MANO_DIR in the environment."
            )
        return _MANO_FACES
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")