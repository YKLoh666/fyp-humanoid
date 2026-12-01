"""Per-frame articulated-object mesh in the ego-camera frame (Methodology §5).

ARCTIC layout (what the files on disk actually contain):
  raw_seqs/<subj>/<seq>.object.npy   (T, 7) = [articulation angle (rad), global rotation (axis-angle, 3), translation (3, MILLIMETRES)]
  meta/object_vtemplates/<obj>/      mesh.obj (full mesh, MILLIMETRES), top.obj, bottom.obj, parts.json (per-vertex part id), ...
The object is articulated: the top part rotates about the template z axis by the angle, then the whole object gets the global
rotation + translation. The result is in the ARCTIC world frame (metres); compose with the ego-camera extrinsics (world->cam) to get
the mesh the camera actually saw, which is what `visibility.raycast_occlusion` needs.

Returns None (and the caller logs a warning) if any annotation is missing, so sequences without object data still build with the mask
reduced to out-of-frame.
"""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from ..geometry import world_to_cam

MM = 1e-3
ARTI_AXIS = np.array([0.0, 0.0, -1.0])      # ARCTIC articulates the top part about the template -z axis (angle >= 0)


def _object_name(seq_name: str) -> str:
    """'box_grab_01' -> 'box'. All standard ARCTIC sequences follow this pattern."""
    return seq_name.split("_", 1)[0]


def _mesh_dir(cfg, object_name):
    root = Path(cfg.obj_mesh_dir) if getattr(cfg, "obj_mesh_dir", None) else Path(cfg.data_root) / "meta" / "object_vtemplates"
    return root / object_name


def _top_vertex_mask(obj_dir, n_verts):
    """Boolean (V,) mask of the articulated (top) part, or None if it cannot be determined (-> treated as rigid).
    The part label of 'top' is found by matching the vertex count of top.obj, not by assuming 1 or 2."""
    import trimesh
    pp, tp = obj_dir / "parts.json", obj_dir / "top.obj"
    if not pp.exists() or not tp.exists():
        return None
    parts = np.asarray(json.loads(pp.read_text())).reshape(-1)
    if len(parts) != n_verts:
        return None
    n_top = len(trimesh.load(str(tp), process=False, force="mesh").vertices)
    for lab in np.unique(parts):
        if int((parts == lab).sum()) == n_top:
            return parts == lab
    return None


def _RAW_LOADER(seq, cfg):
    """-> (base_verts (V,3) in metres, faces (F,3), top_mask (V,) | None, poses (T,7)); (None,)*4 if the mesh or poses are absent."""
    try:
        import trimesh
    except ImportError:
        return None, None, None, None
    object_name = _object_name(seq.name)
    obj_dir = _mesh_dir(cfg, object_name)
    obj_path = obj_dir / "mesh.obj"                      # the full object (top.obj / bottom.obj are its two parts)
    if not obj_path.exists():
        return None, None, None, None
    pose_p = Path(cfg.data_root) / "raw_seqs" / seq.subject / f"{seq.name}.object.npy"
    if not pose_p.exists():
        return None, None, None, None
    mesh = trimesh.load(str(obj_path), process=False, force="mesh")
    base_verts = np.asarray(mesh.vertices, np.float64) * MM
    faces = np.asarray(mesh.faces, np.int32)
    poses = np.load(pose_p)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError(f"unrecognized object-pose array shape {poses.shape} (expected (T,7))")
    return base_verts, faces, _top_vertex_mask(obj_dir, len(base_verts)), np.asarray(poses, np.float64)


def load_object_sequence(seq, n, cam_R, cam_T, cfg):
    """Return dict(verts=[n,V,3] float32 in CAM frame, faces=[F,3]) or None.

    cam_R, cam_T:  per-frame world->cam extrinsics, (n,3,3), (n,3).
    cfg:           the dataset Config; `cfg.data_root` is the ARCTIC data root, `cfg.obj_mesh_dir` (optional) the mesh root.
    """
    base_verts, faces, top, poses = _RAW_LOADER(seq, cfg)
    if base_verts is None or poses is None:
        return None
    n = min(n, len(poses))
    poses = poses[:n]
    angle, R_obj, t_obj = poses[:, 0], Rot.from_rotvec(poses[:, 1:4]).as_matrix(), poses[:, 4:7] * MM
    R_arti = Rot.from_rotvec(angle[:, None] * ARTI_AXIS[None]).as_matrix() if top is not None else None

    # chunked, float32 output: a one-shot float64 (n, V, 3) pipeline holds several GB per long sequence on a dense mesh
    verts_cam = np.empty((n, base_verts.shape[0], 3), np.float32)
    for a in range(0, n, 128):
        b = min(a + 128, n)
        v = np.broadcast_to(base_verts, (b - a,) + base_verts.shape).copy()
        if top is not None:                                          # articulate the top part about the template axis
            v[:, top] = np.einsum("nij,vj->nvi", R_arti[a:b], base_verts[top])
        vw = np.einsum("nij,nvj->nvi", R_obj[a:b], v) + t_obj[a:b, None, :]
        verts_cam[a:b] = world_to_cam(vw, cam_R[a:b], cam_T[a:b], cfg.extrinsics_mode)
    return dict(verts=verts_cam, faces=faces)