"""ARCTIC ground truth: MANO parameters -> 21 joints (OpenPose order)."""

import numpy as np
import torch

from hand_motion._core.constants import ARCTIC_TO_OPENPOSE, MANO_EDGES, SIDES, TIP_VERTEX_IDS


def build_mano_layers(mano_dir):
    """-> (layers per side, hand-mean pose per side). ARCTIC `pose` is mean-relative (flat_hand_mean=False);
    WiLoR's `hand_pose` is absolute, so absolute GT pose = pose + hand mean (checked in the pilot)."""
    import smplx

    layers = {
        s: smplx.create(
            str(mano_dir),
            "mano",
            is_rhand=(s == "right"),
            use_pca=False,
            flat_hand_mean=False,
            batch_size=1,
        )
        for s in SIDES
    }
    means = {s: layers[s].pose_mean.detach().cpu().numpy().reshape(-1)[-45:] for s in SIDES}
    return layers, means


@torch.no_grad()
def gt_world_joints(layer, g, n, chunk=256):
    """GT MANO params of the first n frames -> (n, 21, 3), world frame, OpenPose order. `trans` is applied as transl."""
    rot, pose, trans = (
        torch.as_tensor(np.asarray(g[k])[:n], dtype=torch.float32) for k in ("rot", "pose", "trans")
    )
    betas = torch.as_tensor(np.asarray(g["shape"]), dtype=torch.float32)
    out = []
    for s in range(0, len(rot), chunk):
        r, p, t = rot[s : s + chunk], pose[s : s + chunk], trans[s : s + chunk]
        o = layer(global_orient=r, hand_pose=p, betas=betas.expand(len(r), -1), transl=t)
        out.append(torch.cat([o.joints[:, :16], o.vertices[:, TIP_VERTEX_IDS]], dim=1).numpy())
    return np.concatenate(out)[:, ARCTIC_TO_OPENPOSE]


def canonical_bone_lengths(mano_layer, side="right"):
    """Template MANO bone lengths (mean shape, zero pose) — §2 stage 2 / §4.3.

    Uses the same OpenPose-21 assembly as gt_world_joints so that the returned
    lengths line up with MANO_EDGES exactly.
    Returns (20,) numpy float32.
    """
    import torch

    with torch.no_grad():
        out = mano_layer(
            global_orient=torch.zeros(1, 3),
            hand_pose=torch.zeros(1, 45),
            betas=torch.zeros(1, 10),
            transl=torch.zeros(1, 3),
        )
        J = (
            torch.cat([out.joints[:, :16], out.vertices[:, TIP_VERTEX_IDS]], dim=1)[0]
            .cpu()
            .numpy()[ARCTIC_TO_OPENPOSE]
        )  # (21,3)
    lengths = np.array([np.linalg.norm(J[u] - J[v]) for u, v in MANO_EDGES], dtype=np.float32)
    return lengths
