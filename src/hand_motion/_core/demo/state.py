"""Method help and input identities for the demonstration interface."""

import hashlib
import json
from pathlib import Path

DESCRIPTIONS = {
    "raw": "Baseline · Original predictions on detected frames.",
    "linear": "Gap handling · Fills short missing intervals; detected frames stay unchanged.",
    "savgol": "Baseline · Smooths each joint's coordinates with a local polynomial.",
    "one_euro": "Baseline · Adapts coordinate smoothing to movement speed.",
    "shape": "Intermediate · Keeps one estimated hand shape throughout the recording.",
    "articulation": "Intermediate · Adds smoothing of whole-hand and finger rotations.",
    "structured_init": "Foundation · Structured MANO hand-shape and motion initializer.",
    "const_rot_control": "Research control · Adds a training-fitted constant rotation; unrelated to camera calibration.",
    "orientation_refined": "Component · Learns whole-hand orientation correction while preserving finger geometry.",
    "wrist_refined": "Component · Learns wrist movement correction while preserving relative hand pose.",
    "refined": "Proposed pipeline · Combines the independently selected orientation and wrist corrections.",
}


def footage_signature(payload, seconds, camera_settings, horizontal_fov=60., hand_confidence=.5,
                      camera_track=None, sync_offset_s=0.):
    """Identify the video and active inference settings, excluding evaluation references."""
    settings = json.dumps({"seconds": seconds, "camera": camera_settings,
                           "fov": horizontal_fov if camera_settings is None else None,
                           "hand_confidence": hand_confidence,
                           "camera_track_sha256": hashlib.sha256(camera_track).hexdigest()
                           if camera_track is not None else None,
                           "sync_offset_s": sync_offset_s}, sort_keys=True)
    digest = hashlib.sha256(payload)
    digest.update(settings.encode())
    return digest.hexdigest()


def projection_key(run, methods, show_gt, start, stop, sides=(0, 1),
                   show_hand_crop_inset=False):
    """One identity for both rendered files and the currently displayed video."""
    reference = Path(run) / "reference.npz"
    identity = json.dumps(["projection_v3_optional_hand_crop", methods, show_gt, start, stop,
                           sides, show_hand_crop_inset,
                           reference.stat().st_mtime_ns if show_gt and reference.exists() else 0])
    return hashlib.sha256(identity.encode()).hexdigest()[:16]


