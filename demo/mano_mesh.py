"""Optional MANO surfaces decoded from exported parameters, outside playback."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from hand_motion._core.config import Config
from hand_motion._core.demo.demonstration import COLORS, LABELS
from hand_motion._core.refinement.motion import mano_layer


@st.cache_data(show_spinner=False, max_entries=4)
def decode_mesh(rotations, betas, joints_camera, model_path, model_revision):
    """Decode canonical-right MANO, mirror left, then anchor to the exported wrist."""
    import torch

    layer = mano_layer(model_path)
    vertices = np.full((*joints_camera.shape[:2], 778, 3), np.nan, dtype=np.float32)
    for side in (0, 1):
        valid = (
            np.isfinite(rotations[:, side]).all(axis=(1, 2, 3))
            & np.isfinite(betas[:, side]).all(axis=1)
            & np.isfinite(joints_camera[:, side, 0]).all(axis=1)
        )
        indices = np.flatnonzero(valid)
        with torch.no_grad():
            for start in range(0, len(indices), 64):
                ids = indices[start : start + 64]
                r = torch.as_tensor(rotations[ids, side], dtype=torch.float32)
                output = layer(
                    global_orient=r[:, :1],
                    hand_pose=r[:, 1:],
                    betas=torch.as_tensor(betas[ids, side], dtype=torch.float32),
                )
                relative = (output.vertices - output.joints[:, :1]).numpy()
                if side == 0:
                    relative[..., 0] *= -1
                vertices[ids, side] = relative + joints_camera[ids, side, :1]
    return vertices, np.asarray(layer.faces, dtype=np.int32)


def load_mesh(track):
    path = Config().mano_dir / "mano/MANO_RIGHT.pkl"
    return decode_mesh(
        track["mano_rotations"],
        track["betas"],
        track["joints_camera"],
        str(path),
        path.stat().st_mtime_ns,
    )


def add_mesh(figure, updates, vertices, faces, track, method, sides, pinned):
    """Append surface traces and coordinate updates to the shared browser playhead."""
    for trace in figure.data:
        if trace.name == LABELS[method]:
            trace.visible = False
    for side in sides:
        points = vertices[:, side].copy()
        if pinned:
            points -= track["joints_camera"][:, side, :1]
        points = points[..., [0, 2, 1]] * [1000, 1000, -1000]
        # Plotly should leave unsupported frames empty, rather than connect them.
        first = points[0]
        figure.add_trace(
            go.Mesh3d(
                x=first[:, 0],
                y=first[:, 1],
                z=first[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                color=COLORS[method],
                opacity=1,
                flatshading=False,
                lighting={"ambient": 0.65, "diffuse": 0.75, "specular": 0.15, "roughness": 0.8},
                name=f"{LABELS[method]} · {'Left' if side == 0 else 'Right'} MANO",
                showlegend=False,
                hoverinfo="skip",
            )
        )
        for index, frame in enumerate(points):
            updates[index].append({"x": frame[:, 0], "y": frame[:, 1], "z": frame[:, 2]})
