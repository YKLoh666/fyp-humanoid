from __future__ import annotations

import dataclasses

import numpy as np

from ..detection import WiLoRDetection


# --------------------------------------------------------------------------- re-lifting with real intrinsics
def relift_cam_t(seq, f_true, c_true=None):
    """Copy of a WiLoR HandSequence whose cam_t is re-lifted with real intrinsics instead of WiLoR's virtual camera.

    WiLoR places the hand with a large assumed focal length (and the image centre as principal point), so its depth
    is off by f_wilor / f_true while its image position is right. The wrist keeps its pixel position and gets
    depth z * f_true / f_wilor; the other joints keep WiLoR's own (metric-sized) hand shape.
    f_true: float or (T,) focal in the pixel space of the images the sequence was run on (per frame when they are
            crops, since the crop scale changes with the box). c_true: None (image centre) or (2,) / (T,2)
            principal point in the same pixel space. No ground-truth 3D is used."""
    w, h = seq.size
    T = len(seq)
    f_true = np.broadcast_to(np.asarray(f_true, dtype=np.float64), (T,))
    c_img = np.array([w / 2.0, h / 2.0])
    c_true = np.broadcast_to(c_img if c_true is None else np.asarray(c_true, dtype=np.float64), (T, 2))
    frames = []
    for i, f in enumerate(seq.frames):
        new = {}
        for side, d in f.items():
            if not isinstance(d, WiLoRDetection):
                new[side] = d
                continue
            wrist = d.kp[0].astype(np.float64) + d.cam_t.astype(np.float64)
            pix = d.focal * wrist[:2] / wrist[2] + c_img
            z = wrist[2] * f_true[i] / d.focal
            xy = (pix - c_true[i]) / f_true[i] * z
            cam_t = np.array([xy[0], xy[1], z]) - d.kp[0].astype(np.float64)
            new[side] = dataclasses.replace(d, cam_t=cam_t.astype(np.float32), focal=float(f_true[i]))
        frames.append(new)
    meta = dict(seq.meta)
    meta["camera_space"] = "calibrated"
    meta["camera_space_focal"] = "provided"
    return type(seq)(seq.backend + "+relift", seq.fps, seq.size, frames, meta)
