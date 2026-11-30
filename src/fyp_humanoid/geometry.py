"""Camera geometry validated in the pilot: WiLoR crop camera -> ego camera frame, and frame conversion."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot


def scaled_intrinsics(ego, scale):
    """Raw ARCTIC ego K (full-res ~2800x2000) -> K of the resized 840x600 frames."""
    K = np.array(ego["intrinsics"], dtype=np.float64)
    K[:2] *= scale
    return K


def crop_to_full_translation(pred_cam, bbox, K, box_scale):
    """Weak-perspective crop camera (s, tx, ty) -> full-image translation with the real K.
    box_scale is WiLoR-mini's bbox padding (2.5): the crop is a padded square around the detector box."""
    x1, y1, x2, y2 = bbox
    side = max(x2 - x1, y2 - y1) * box_scale
    f = (K[0, 0] + K[1, 1]) / 2
    s, tx, ty = pred_cam
    bs = side * s + 1e-9
    return np.array([2 * ((x1 + x2) / 2 - K[0, 2]) / bs + tx,
                     2 * ((y1 + y2) / 2 - K[1, 2]) / bs + ty,
                     2 * f / bs])


def _ray(bbox, K):
    """
    Compute the ray from the camera center through the center of the bounding box.
    """
    x1, y1, x2, y2 = bbox
    r = np.linalg.solve(K, np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.0]))
    return r / np.linalg.norm(r)


def crop_rotation(bbox, K, alpha=1.0):
    """Rotation taking the optical axis to the ray through the bbox centre, scaled by alpha.
    WiLoR predicts relative to a virtual camera centred on the crop; this re-expresses it in the real camera."""
    ray = _ray(bbox, K)
    axis = np.cross([0.0, 0.0, 1.0], ray)
    s = np.linalg.norm(axis)
    if s < 1e-12:
        return np.eye(3)
    return Rot.from_rotvec(alpha * np.arctan2(s, ray[2]) * axis / s).as_matrix()


def crop_angle_deg(bbox, K):
    return float(np.degrees(np.arccos(np.clip(_ray(bbox, K)[2], -1, 1))))


def world_to_cam(P, R, T, mode):
    """P (n,21,3), R (n,3,3), T (n,3); vectorised over frames. NaN propagates.
    mode 'w2c': p_c = R p_w + T.   mode 'c2w': p_c = R^T (p_w - T)."""
    if mode == "w2c":
        return np.einsum("nji,nki->njk", P, R) + T[:, None]
    if mode == "c2w":
        return np.einsum("nji,nik->njk", P - T[:, None], R)
    raise ValueError(mode)


def cam_to_world(P, R, T, mode):
    """Inverse of world_to_cam."""
    if mode == "w2c":
        return np.einsum("nji,nik->njk", P - T[:, None], R)
    if mode == "c2w":
        return np.einsum("nji,nki->njk", P, R) + T[:, None]
    raise ValueError(mode)
