"""Visualisation: interactive 3D comparison viewer (Plotly) and a 2D overlay video (OpenCV drawing -> ffmpeg H.264).
Inputs are {source_name: {'left': (n,21,3), 'right': (n,21,3)}} in the ego camera frame, NaN where missing."""

import shutil
import subprocess
from pathlib import Path

import numpy as np

from hand_motion._core.constants import BONE_PARENTS, SIDES

COLORS = [
    (31, 119, 180),
    (214, 39, 40),
    (44, 160, 44),
    (148, 103, 189),
    (255, 127, 14),
    (23, 190, 207),
    (227, 119, 194),
    (188, 189, 34),
    (140, 86, 75),
    (127, 127, 127),
]  # RGB
SYMBOLS = {"left": "circle", "right": "diamond"}
AXES = {
    "camera": (
        lambda p: np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1),
        ("X (right)", "Z (depth)", "-Y (up)"),
    ),
    "world": (lambda p: p, ("X", "Y", "Z (up)")),
}


def _hand_traces(go, pts, color, name, symbol, show_legend):
    xs, ys, zs = [], [], []
    for child, parent in enumerate(BONE_PARENTS):
        if parent >= 0:
            xs += [pts[parent, 0], pts[child, 0], None]
            ys += [pts[parent, 1], pts[child, 1], None]
            zs += [pts[parent, 2], pts[child, 2], None]
    return [
        go.Scatter3d(
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            mode="markers",
            name=name,
            legendgroup=name,
            showlegend=show_legend,
            marker={"size": 3.5, "color": color, "symbol": symbol},
        ),
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="lines",
            legendgroup=name,
            showlegend=False,
            line={"color": color, "width": 5},
        ),
    ]


def visualize(
    sources,
    frame="camera",
    stride=1,
    fps=30,
    margin=0.05,
    title="Hand trajectories",
    frame_indices=None,
    status=None,
):
    """Each source gets its own colour (legend click toggles it); left hands are circles, right hands diamonds.
    stride > 1 subsamples frames to keep the figure light. Run in a notebook or call .write_html()."""
    import plotly.graph_objects as go

    mapping, titles = AXES[frame]
    mapped = {
        n: {s: mapping(np.asarray(seqs[s], float)) for s in SIDES} for n, seqs in sources.items()
    }
    colors = {n: f"rgb{COLORS[k % len(COLORS)]}" for k, n in enumerate(sources)}
    n_frames = len(next(iter(mapped.values()))["left"])
    assert all(len(m[s]) == n_frames for m in mapped.values() for s in SIDES), (
        "all sequences must have the same length"
    )
    allp = np.concatenate([m[s].reshape(-1, 3) for m in mapped.values() for s in SIDES])
    if np.isnan(allp).all():
        raise RuntimeError("No hands in any frame.")
    lo, hi = np.nanmin(allp, 0) - margin, np.nanmax(allp, 0) + margin
    nan = np.full((21, 3), np.nan)
    pick = lambda m, s, i: m[s][i] if np.isfinite(m[s][i, 0, 0]) else nan

    def data(i):
        return [
            t
            for name, m in mapped.items()
            for s in SIDES
            for t in _hand_traces(go, pick(m, s, i), colors[name], name, SYMBOLS[s], s == "left")
        ]

    labels = np.arange(n_frames) if frame_indices is None else frame_indices
    idx = list(range(0, n_frames, stride))
    fig = go.Figure(
        data=data(idx[0]),
        frames=[
            go.Frame(
                data=data(i),
                name=str(i),
                layout={"title": {"text": title + ("<br>" + status[i] if status else "")}},
            )
            for i in idx
        ],
    )
    anim = lambda dur, **kw: dict(
        frame={"duration": dur, "redraw": True}, transition={"duration": 0}, **kw
    )
    fig.update_layout(
        title=title,
        width=900,
        height=700,
        scene={
            "xaxis": {"range": [lo[0], hi[0]], "title": titles[0]},
            "yaxis": {"range": [lo[1], hi[1]], "title": titles[1]},
            "zaxis": {"range": [lo[2], hi[2]], "title": titles[2]},
            "aspectmode": "data",
        },
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.05,
                "y": 0,
                "xanchor": "left",
                "yanchor": "top",
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [None, anim(int(1000 / fps * stride), fromcurrent=True)],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.15,
                "len": 0.8,
                "y": 0,
                "yanchor": "top",
                "currentvalue": {"prefix": "Frame: "},
                "steps": [
                    {
                        "label": str(labels[i]),
                        "method": "animate",
                        "args": [[str(i)], anim(0, mode="immediate")],
                    }
                    for i in idx
                ],
            }
        ],
    )
    return fig


# ------------------------------------------------------------------ 2D overlay video
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError(
            "ffmpeg not found: install it (apt/brew) or `pip install imageio-ffmpeg`."
        )


def project_points(pts_cam, K):
    """Pinhole projection. Returns (21, 2) pixels and a mask of points in front of the camera."""
    z = pts_cam[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        uv = (pts_cam @ K.T)[:, :2] / np.where(z > 1e-6, z, 1.0)[:, None]
    return uv, (z > 1e-3) & np.isfinite(uv).all(1)


def draw_hand(cv2, img, pts_cam, K, color_bgr, thickness=2):
    uv, ok = project_points(pts_cam, K)
    pt = lambda k: (round(uv[k, 0]), round(uv[k, 1]))
    for child, parent in enumerate(BONE_PARENTS):
        if parent >= 0 and ok[child] and ok[parent]:
            cv2.line(img, pt(parent), pt(child), color_bgr, thickness, cv2.LINE_AA)
    for k in range(21):
        if ok[k]:
            cv2.circle(img, pt(k), thickness + 1, color_bgr, -1, cv2.LINE_AA)


def export_overlay_video(
    frame_paths,
    sources,
    K,
    out_path,
    fps=30,
    crf=18,
    stride=1,
    frame_indices=None,
    status=None,
    caption=None,
):
    """Draw every source's camera-frame joints on the original frames and encode with libx264 (yuv420p, faststart).
    frame_paths: image files in frame order; sources: {name: {'left': (n,21,3), 'right': (n,21,3)}}."""
    import cv2

    n = len(frame_paths)
    assert all(len(seqs[s]) == n for seqs in sources.values() for s in SIDES), (
        "sequences must match the video length"
    )
    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise FileNotFoundError(frame_paths[0])
    h, w = first.shape[:2]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        find_ffmpeg(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps / stride),
        "-i",
        "-",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i in range(0, n, stride):
            img = cv2.imread(str(frame_paths[i]))
            if img is None:
                raise FileNotFoundError(frame_paths[i])
            intrinsics = K[i] if np.ndim(K) == 3 else K
            for k, (name, seqs) in enumerate(sources.items()):
                bgr = COLORS[k % len(COLORS)][::-1]
                for s in SIDES:
                    if np.isfinite(seqs[s][i, 0, 0]):
                        draw_hand(cv2, img, seqs[s][i], intrinsics, bgr)
                cv2.putText(
                    img, name, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, bgr, 2, cv2.LINE_AA
                )
            frame_id = i if frame_indices is None else frame_indices[i]
            if caption:
                cv2.putText(
                    img,
                    caption,
                    (10, h - 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            if status:
                cv2.putText(
                    img,
                    status[i],
                    (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
            cv2.putText(
                img,
                f"frame {frame_id}",
                (w - 130, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed:\n{err}")
    except BaseException:
        proc.kill()
        raise
    return out_path


def compare_recording(recording, configs, methods, checkpoints, destination):
    """Build matched 3D and RGB views for the chosen recording."""
    from hand_motion._core.refinement.motion import refine

    sources = {}
    if np.isfinite(recording.gt).any():
        sources["GT"] = {side: recording.gt[:, i] for i, side in enumerate(SIDES)}
    status_outputs = None
    for method in methods:
        outputs = [
            refine(recording, i, configs[method], method, checkpoints.get(method))
            for i in range(len(SIDES))
        ]
        sources[method] = {side: outputs[i]["joints"] for i, side in enumerate(SIDES)}
        if method == "structured_init" or status_outputs is None:
            status_outputs = outputs
    status = [
        " | ".join(
            side
            + " "
            + (
                "detected"
                if output["available"][t]
                else "interpolated"
                if output["valid"][t]
                else "unsupported"
            )
            for side, output in zip(SIDES, status_outputs)
        )
        for t in range(len(recording.raw))
    ]
    destination.mkdir(parents=True, exist_ok=True)
    stem = destination / recording.key.replace("/", "_")
    html = stem.with_suffix(".html")
    video = stem.with_suffix(".mp4")
    visualize(
        sources, stride=2, title=f"{recording.key} · camera-space hand motion",
        frame_indices=recording.frame_indices, status=status,
    ).write_html(html)
    export_overlay_video(
        recording.image_paths, sources, recording.intrinsics, video,
        frame_indices=recording.frame_indices, caption="Camera-space hand trajectories", status=status,
    )
    return html, video
