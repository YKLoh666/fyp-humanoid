"""ARCTIC ground truth: MANO parameters -> 21 joints (OpenPose order)."""
import numpy as np
import torch

from ..constants import ARCTIC_TO_OPENPOSE, SIDES, TIP_VERTEX_IDS


def build_mano_layers(mano_dir):
    """-> (layers per side, hand-mean pose per side). ARCTIC `pose` is mean-relative (flat_hand_mean=False);
    WiLoR's `hand_pose` is absolute, so absolute GT pose = pose + hand mean (checked in the pilot)."""
    import smplx
    layers = {s: smplx.create(str(mano_dir), "mano", is_rhand=(s == "right"), use_pca=False,
                              flat_hand_mean=False, batch_size=1) for s in SIDES}
    means = {s: layers[s].pose_mean.detach().cpu().numpy().reshape(-1)[-45:] for s in SIDES}
    return layers, means


@torch.no_grad()
def gt_world_joints(layer, g, n, chunk=256):
    """GT MANO params of the first n frames -> (n, 21, 3), world frame, OpenPose order. `trans` is applied as transl."""
    rot, pose, trans = (torch.as_tensor(np.asarray(g[k])[:n], dtype=torch.float32) for k in ("rot", "pose", "trans"))
    betas = torch.as_tensor(np.asarray(g["shape"]), dtype=torch.float32)
    out = []
    for s in range(0, len(rot), chunk):
        r, p, t = rot[s:s + chunk], pose[s:s + chunk], trans[s:s + chunk]
        o = layer(global_orient=r, hand_pose=p, betas=betas.expand(len(r), -1), transl=t)
        out.append(torch.cat([o.joints[:, :16], o.vertices[:, TIP_VERTEX_IDS]], dim=1).numpy())
    return np.concatenate(out)[:, ARCTIC_TO_OPENPOSE]
