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

def rotation_matrix_to_6d(R):
    """Zhou et al. 2019 continuous 6D rep. R: [...,3,3] -> [...,6]."""
    return R[..., :, :2].swapaxes(-1, -2).reshape(R.shape[:-2] + (6,))


def rotation_6d_to_matrix(d6):
    """Gram-Schmidt inverse. d6: [...,6] -> [...,3,3]."""
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / np.clip(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-9, None)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / np.clip(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-9, None)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def axis_angle_to_matrix(aa):
    """aa: [...,3] -> [...,3,3]."""
    from scipy.spatial.transform import Rotation as Rot
    flat = aa.reshape(-1, 3)
    R = Rot.from_rotvec(flat).as_matrix()
    return R.reshape(aa.shape[:-1] + (3, 3))


def project_joints_cam(J_cam, K):
    """J_cam: [T,J,3], K:[3,3] -> uv [T,J,2], z [T,J]."""
    uvw = np.einsum("ij,tkj->tki", K, J_cam)
    z = uvw[..., 2]
    uv = uvw[..., :2] / np.clip(z[..., None], 1e-6, None)
    return uv, z


def estimate_wrist_rotation_from_joints(J):
    """Fallback wrist frame when tracker gives no MANO global_orient.
    Uses wrist -> middle-MCP as primary axis, wrist -> index-MCP for up.
    J: [T,21,3] -> R: [T,3,3] (columns are basis vectors)."""
    w    = J[:, 0]
    i_mcp = J[:, 5]
    m_mcp = J[:, 9]
    x = m_mcp - w
    x = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-9, None)
    y = i_mcp - w
    y = y - (y * x).sum(-1, keepdims=True) * x
    y = y / np.clip(np.linalg.norm(y, axis=1, keepdims=True), 1e-9, None)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=-1)