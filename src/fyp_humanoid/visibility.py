"""Per-joint visibility-mask mining per Methodology §5."""
import numpy as np

from .constants import mano_hand_faces
from .geometry  import project_joints_cam


def out_of_frame_mask(J_cam, K, W, H):
    uv, z = project_joints_cam(J_cam, K)
    inside = ((z > 1e-6) & (uv[..., 0] >= 0) & (uv[..., 0] < W)
                           & (uv[..., 1] >= 0) & (uv[..., 1] < H))
    return ~inside


def raycast_occlusion(joints_cam, verts_cam, faces, eps=1e-3):
    """joints_cam: (T,J,3); verts_cam: (T,V,3); faces: (F,3) -> (T,J) bool."""
    try:
        import trimesh
    except ImportError:
        raise RuntimeError("visibility mining requires `trimesh`")
    T, J, _ = joints_cam.shape
    occ = np.zeros((T, J), bool)
    for t in range(T):
        v = verts_cam[t]
        if v is None or not np.isfinite(v).all():
            continue
        mesh = trimesh.Trimesh(vertices=v, faces=faces, process=False)
        origins = np.zeros((J, 3))
        dists   = np.linalg.norm(joints_cam[t], axis=1)
        dirs    = joints_cam[t] / np.clip(dists[:, None], 1e-9, None)
        locs, ridx, _ = mesh.ray.intersects_location(
            origins, dirs, multiple_hits=True)
        for loc, ri in zip(locs, ridx):
            if np.linalg.norm(loc) < dists[ri] - eps:
                occ[t, ri] = True
    return occ


def mine_visibility_masks(joints_cam, K, W, H, *,
                          obj_seq=None, contralateral_verts_cam=None,
                          mine_mesh_occlusion=True, mano_dir=None):
    """joints_cam: (T,21,3) GT joints in cam frame.
    obj_seq: dict(verts=(T,V,3), faces=(F,3)) or None.
    contralateral_verts_cam: (T,V,3) or None.
    mano_dir: str|Path — required only when contralateral_verts_cam is set.

    Returns M (T,21) int8 (1=visible) and per-source bool decomposition.
    """
    T, J, _ = joints_cam.shape
    oof      = out_of_frame_mask(joints_cam, K, W, H)
    occ_obj  = np.zeros((T, J), bool)
    occ_hand = np.zeros((T, J), bool)

    if mine_mesh_occlusion:
        if obj_seq is not None:
            occ_obj = raycast_occlusion(
                joints_cam, obj_seq["verts"], obj_seq["faces"])
        if contralateral_verts_cam is not None:
            occ_hand = raycast_occlusion(
                joints_cam, contralateral_verts_cam,
                mano_hand_faces(mano_dir))

    M = ~(oof | occ_obj | occ_hand)
    return M.astype(np.int8), dict(oof=oof, occ_obj=occ_obj, occ_hand=occ_hand)