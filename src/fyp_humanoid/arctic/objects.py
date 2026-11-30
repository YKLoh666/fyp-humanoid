"""Per-frame articulated-object mesh in the ego-camera frame (Methodology §5).

ARCTIC stores object motion as a (T,4,4) homogeneous transform per frame mapping
the object's vertex-template mesh into the ARCTIC world frame. Compose with the
ego-camera extrinsics (world→cam) and you get the mesh the camera actually saw,
which is what `visibility.raycast_occlusion` needs.

Returns None (and the caller logs a warning) if any annotation is missing, so
sequences without object data still build with the mask reduced to out-of-frame.
"""
import json
from pathlib import Path

import numpy as np

from ..geometry import world_to_cam


def _object_name(seq_name: str) -> str:
    """'box_grab_01' -> 'box'. All standard ARCTIC sequences follow this pattern."""
    return seq_name.split("_", 1)[0]


def _poses_to_Rt(poses):
    """(T,4,4) | (T,3,4) | (T,7) -> R (T,3,3), t (T,3).
    For (T,7) the layout is [tx,ty,tz, qx,qy,qz,qw] (scipy default order)."""
    poses = np.asarray(poses, np.float64)
    if poses.ndim == 3 and poses.shape[1:] in ((4, 4), (3, 4)):
        return poses[:, :3, :3], poses[:, :3, 3]
    if poses.ndim == 2 and poses.shape[1] == 7:
        from scipy.spatial.transform import Rotation as Rot
        R = Rot.from_quat(poses[:, 3:7]).as_matrix()
        return R, poses[:, :3]
    raise ValueError(f"unrecognized object-pose array shape {poses.shape}")


def load_object_sequence(seq, n, cam_R, cam_T, cfg):
    """Return dict(verts=[n,V,3] in CAM frame, faces=[F,3]) or None.

    cam_R, cam_T:  per-frame world→cam extrinsics, (n,3,3), (n,3).
    cfg:           the dataset Config; `cfg.data_root` is the ARCTIC data root.
    """
    base_verts, faces, poses = _RAW_LOADER(seq, cfg)
    if base_verts is None or poses is None:
        return None

    poses = poses[:n]
    R_obj, t_obj = _poses_to_Rt(poses)                          # (n,3,3), (n,3)

    # object template -> world, per frame
    verts_world = np.einsum("nij,vj->nvi", R_obj, base_verts) + t_obj[:, None, :]

    # world -> cam (same extrinsics path used for the GT joints)
    verts_cam = world_to_cam(verts_world, cam_R, cam_T, cfg.extrinsics_mode)
    return dict(verts=verts_cam, faces=np.asarray(faces, np.int32))


def _RAW_LOADER(seq, cfg):
    """Read (base_verts, faces, world_poses) from the ARCTIC on-disk layout.

    Returns (None, None, None) when either the mesh or the pose file is absent,
    so the builder silently falls back to out-of-frame only for that sequence.
    """
    try:
        import trimesh
    except ImportError:
        return None, None, None

    object_name = _object_name(seq.name)

    # --- base mesh
    obj_dir  = Path(cfg.data_root) / "meta" / "object_vtemplates" / object_name
    obj_path = obj_dir / f"{object_name}.obj"
    if not obj_path.exists():
        # Some objects ship only under a sub-folder name or with a parts.json;
        # fall back to the first .obj in the folder.
        cands = sorted(obj_dir.glob("*.obj"))
        if not cands:
            return None, None, None
        obj_path = cands[0]

    mesh = trimesh.load(str(obj_path), process=False, force="mesh")
    base_verts = np.asarray(mesh.vertices, np.float64)
    faces      = np.asarray(mesh.faces,    np.int32)

    # --- per-frame object pose (object -> world)
    pose_p = Path(cfg.data_root) / "raw_seqs" / seq.subject / f"{seq.name}.object.npy"
    if not pose_p.exists():
        return None, None, None
    poses = np.load(pose_p)

    return base_verts, faces, poses