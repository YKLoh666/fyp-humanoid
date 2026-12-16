"""Shared presentation for dataset and uploaded-video demonstrations."""

import base64
import json

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.offline import get_plotlyjs
from plotly.utils import PlotlyJSONEncoder

from hand_motion._core.constants import MANO_EDGES
from hand_motion._core.demo.demonstration import COLORS, LABELS


def pose_plot(tracks, frame, sides, relative, reference=None):
    figure = go.Figure()
    samples = []
    sources = {method: track["joints_camera"] for method, track in tracks.items()}
    if reference is not None:
        sources["gt"] = reference["joints_camera"]
    for method, joints in sources.items():
        for number, side in enumerate(sides):
            points = joints[frame, side].copy()
            if relative:
                points -= points[:1]
            # Camera x right / z depth / -y up for an intuitive display; data stay unchanged.
            points = points[:, [0, 2, 1]] * [1000, 1000, -1000]
            if np.isfinite(points).all():
                samples.append(points)
            xyz = [[], [], []]
            for a, b in MANO_EDGES:
                for axis in range(3):
                    xyz[axis].extend([points[a, axis], points[b, axis], None])
            figure.add_trace(go.Scatter3d(
                x=xyz[0], y=xyz[1], z=xyz[2], mode="lines+markers", name=LABELS[method],
                legendgroup=method, showlegend=number == 0,
                line={"color": COLORS[method], "width": 5},
                marker={"size": 3, "color": COLORS[method],
                        "symbol": "diamond" if side == 0 else "circle"},
            ))
    scene = {"aspectmode": "cube", "xaxis_title": "Right (mm)",
             "yaxis_title": "Depth (mm)", "zaxis_title": "Up (mm)"}
    if samples:
        points = np.concatenate(samples)
        centre = (points.min(0) + points.max(0)) / 2
        radius = max(np.ptp(points, axis=0).max() / 2, 40) * 1.2
        for axis, value in zip(("xaxis", "yaxis", "zaxis"), centre):
            scene[axis] = {"range": [value - radius, value + radius]}
    figure.update_layout(height=500, margin={"l": 0, "r": 0, "t": 10, "b": 0},
                         scene=scene, uirevision=f"hand-{relative}-{sides}")
    return figure


def pose_sequence_plot(tracks, sides, relative, reference=None, initial_frame=0, world=False, stride=3):
    """Build the 3D view and coordinate-only frames for the complete sequence."""
    sources = {method: track["joints_camera"] for method, track in tracks.items()}
    if reference is not None:
        sources["gt"] = reference["joints_camera"]
    timestamps = next(iter(tracks.values()))["timestamps"]
    stride = max(1, int(stride))
    frames_at = sorted(set(range(0, len(timestamps), stride))
                       | {min(max(initial_frame, 0), len(timestamps) - 1), len(timestamps) - 1})

    def trace_data(frame):
        data, points = [], []
        for method, joints in sources.items():
            for side in sides:
                hand = joints[frame, side].copy()
                if relative:
                    hand -= hand[:1]
                hand = hand[:, [0, 2, 1]] * ([1000, 1000, 1000] if world else [1000, 1000, -1000])
                if np.isfinite(hand).all():
                    points.append(hand)
                    xyz = [[], [], []]
                    for a, b in MANO_EDGES:
                        for axis in range(3):
                            xyz[axis].extend([hand[a, axis], hand[b, axis], None])
                else:
                    xyz = [[None] * (3 * len(MANO_EDGES)) for _ in range(3)]
                data.append(go.Scatter3d(
                    x=xyz[0], y=xyz[1], z=xyz[2], mode="lines+markers",
                    name=LABELS[method], legendgroup=method, showlegend=side == sides[0],
                    line={"color": COLORS[method], "width": 5},
                    marker={"size": 3, "color": COLORS[method],
                            "symbol": "diamond" if side == 0 else "circle"},
                ))
        if world:
            camera = next((track.get("camera_to_world") for track in tracks.values()
                           if track.get("camera_to_world") is not None), None)
            if camera is not None:
                path = camera[:, :3, 3]
                ok = np.isfinite(path).all(-1)
                path = path[ok][:, [0, 2, 1]] * 1000
                current = camera[frame, :3, 3]
                current = current[[0, 2, 1]] * 1000 if np.isfinite(current).all() else [None] * 3
                data.append(go.Scatter3d(x=path[:, 0] if len(path) else [],
                                         y=path[:, 1] if len(path) else [],
                                         z=path[:, 2] if len(path) else [], mode="lines",
                                         name="Camera path", line={"color": "#555", "width": 3},
                                         showlegend=frame == initial_frame))
                data.append(go.Scatter3d(x=[current[0]], y=[current[1]], z=[current[2]],
                                         mode="markers", name="Camera position",
                                         marker={"color": "#111", "size": 5},
                                         showlegend=frame == initial_frame))
        return data, points

    initial_data, _ = trace_data(initial_frame)
    figure = go.Figure(data=initial_data)
    animation_frames = []
    all_points = []
    for frame in frames_at:
        data, points = trace_data(frame)
        all_points.extend(points)
        animation_frames.append([
            {"x": trace.x, "y": trace.y, "z": trace.z} for trace in data
        ])
    scene = {"aspectmode": "cube", "xaxis_title": "Right (mm)",
             "yaxis_title": "Depth (mm)", "zaxis_title": "Up (mm)",
             "uirevision": "hand-sequence-camera"}
    if all_points:
        points = np.concatenate(all_points)
        centre = (points.min(0) + points.max(0)) / 2
        radius = max(np.ptp(points, axis=0).max() / 2, 40) * 1.2
        for axis, value in zip(("xaxis", "yaxis", "zaxis"), centre):
            scene[axis] = {"range": [value - radius, value + radius]}
    figure.update_layout(
        height=500, margin={"l": 0, "r": 0, "t": 10, "b": 0}, scene=scene,
        uirevision="hand-sequence",
    )
    frame_times = [float(timestamps[frame]) for frame in frames_at]
    active_index = frames_at.index(min(max(initial_frame, 0), len(timestamps) - 1))
    return figure, animation_frames, frame_times, active_index


def _xyz_mm(points):
    points = np.asarray(points, float)
    return points[:, [0, 2, 1]] * [1000, 1000, -1000]


def _pose_trace_coordinates(hand, pinned=True):
    hand = np.asarray(hand, float)
    if pinned:
        hand = hand - hand[:1]
    points = _xyz_mm(hand)
    bones = [[], [], []]
    for a, b in MANO_EDGES:
        for axis in range(3):
            bones[axis].extend([points[a, axis], points[b, axis], None])
    tips = (4, 8, 12, 16, 20)
    vectors = [[], [], []]
    for tip in tips:
        for axis in range(3):
            vectors[axis].extend([points[0, axis], points[tip, axis], None])
    palm = np.cross(hand[5] - hand[0], hand[17] - hand[0])
    norm = np.linalg.norm(palm)
    end = points[0] + (_xyz_mm((palm / norm * .045)[None])[0] if norm > 1e-9 else np.zeros(3))
    normal = [[points[0, i], end[i], None] for i in range(3)]
    aperture = [[points[4, i], points[8, i], None] for i in range(3)]
    return bones, vectors, normal, aperture


def wrist_pinned_figure(tracks, frame, side, reference=None, show_vectors=False):
    """Build one local pose scene and update payload for every frame."""
    sources = dict(tracks)
    if reference is not None:
        sources["gt"] = reference
    source_names = list(sources)
    figure = go.Figure()
    for name in source_names:
        bones, vectors, normal, aperture = _pose_trace_coordinates(sources[name]["joints_camera"][frame, side])
        color = COLORS[name]
        style = {"raw": (2, "dash", .85), "structured_init": (4, "solid", .95),
                 "orientation_refined": (5, "solid", 1), "refined": (7, "solid", 1),
                 "wrist_refined": (5, "solid", 1), "gt": (5, "solid", .48)}.get(name, (3, "solid", .82))
        width, dash, opacity = style
        figure.add_trace(go.Scatter3d(x=bones[0], y=bones[1], z=bones[2], mode="lines",
            name=LABELS[name], legendgroup=name, line={"color": color, "width": width, "dash": dash},
            opacity=opacity, hoverinfo="skip"))
        figure.add_trace(go.Scatter3d(x=vectors[0], y=vectors[1], z=vectors[2], mode="lines+markers",
            name=f"{LABELS[name]} · wrist-to-tip vectors", legendgroup=name, showlegend=False,
            line={"color": "#8295b3", "width": 2, "dash": "dot"},
            marker={"color": "#8295b3", "size": 2, "symbol": "diamond"},
            opacity=opacity * .55, hoverinfo="skip"))
        figure.add_trace(go.Scatter3d(x=normal[0], y=normal[1], z=normal[2], mode="lines+markers",
            name=f"{LABELS[name]} · palm normal", legendgroup=name, showlegend=False,
            line={"color": "#a28bae", "width": 2, "dash": "dash"},
            marker={"color": "#a28bae", "size": 3, "symbol": "diamond"},
            opacity=opacity * .65, hoverinfo="skip"))
        figure.add_trace(go.Scatter3d(x=aperture[0], y=aperture[1], z=aperture[2], mode="lines",
            name=f"{LABELS[name]} · thumb-index aperture", legendgroup=name, showlegend=False,
            line={"color": "#b5a17a", "width": 2, "dash": "dot"},
            opacity=opacity * .6, hoverinfo="skip"))
    for index, trace in enumerate(figure.data):
        if index % 4:
            trace.visible = show_vectors
        else:
            trace.mode = "lines+markers"
            trace.marker = {"size": 3, "color": trace.line.color}
            trace.line.width = 5
    figure.update_layout(height=510, margin={"l": 0, "r": 0, "t": 38, "b": 0},
        title="Retargeting frame · wrist pinned at origin", scene={"aspectmode": "cube",
        "xaxis_title": "Right (mm)", "yaxis_title": "Depth (mm)", "zaxis_title": "Up (mm)"},
        legend={"orientation": "h", "y": 1.12}, uirevision="wrist-pinned-view")
    updates = []
    for frame_index in range(len(next(iter(tracks.values()))["joints_camera"])):
        values = []
        for name in source_names:
            bones, vectors, normal, aperture = _pose_trace_coordinates(sources[name]["joints_camera"][frame_index, side])
            values.extend((bones, vectors, normal, aperture))
        updates.append([{"x": item[0], "y": item[1], "z": item[2]} for item in values])
    return figure, updates


def both_hands_camera_figure(tracks, frame=0, reference=None):
    """Show both hands together in camera space, preserving wrist translation."""
    sources = dict(tracks)
    if reference is not None:
        sources["gt"] = reference
    names = list(sources)
    figure = go.Figure()
    for name, source in sources.items():
        for side in (0, 1):
            hand = source["joints_camera"][frame, side]
            bones = _pose_trace_coordinates(hand, pinned=False)[0]
            figure.add_trace(go.Scatter3d(
                x=bones[0], y=bones[1], z=bones[2], mode="lines+markers",
                name=LABELS[name],
                legendgroup=name, showlegend=side == 0,
                line={"color": COLORS[name], "width": 5 if name != "raw" else 2,
                      "dash": "dash" if name == "raw" else "solid"},
                marker={"color": COLORS[name], "size": 2,
                        "symbol": "diamond" if side == 0 else "circle"},
                opacity=.5 if name == "gt" else .9,
                connectgaps=False, hoverinfo="skip"))
    # Keep bounds fixed as the frame changes so camera-space translation stays visible.
    all_points = []
    for source in sources.values():
        points = _xyz_mm(np.asarray(source["joints_camera"]).reshape(-1, 3))
        points = points[np.isfinite(points).all(axis=1)]
        if len(points):
            all_points.append(points)
    scene = {"aspectmode": "cube", "xaxis_title": "Right (mm)",
             "yaxis_title": "Depth (mm)", "zaxis_title": "Up (mm)"}
    if all_points:
        points = np.concatenate(all_points)
        centre = (points.min(0) + points.max(0)) / 2
        radius = max(np.ptp(points, axis=0).max() / 2, 40) * 1.2
        for axis, value in zip(("xaxis", "yaxis", "zaxis"), centre):
            scene[axis] = {"range": [value - radius, value + radius]}
    figure.update_layout(height=430, margin={"l": 0, "r": 0, "t": 38, "b": 0},
        title="Both hands · camera space (wrist translation preserved)", scene=scene,
        legend={"orientation": "h", "y": 1.12}, uirevision="both-hands-camera-space")
    updates = []
    frame_count = len(next(iter(tracks.values()))["joints_camera"])
    for frame_index in range(frame_count):
        values = []
        for name in names:
            for side in (0, 1):
                bones = _pose_trace_coordinates(
                    sources[name]["joints_camera"][frame_index, side], pinned=False)[0]
                values.append({"x": bones[0], "y": bones[1], "z": bones[2]})
        updates.append(values)
    return figure, updates


def camera_wrist_figure(tracks, side, current_frame, reference=None, window=15,
                        uncalibrated=False, horizontal_fov=60., image_aspect=4 / 3):
    sources = dict(tracks)
    if reference is not None:
        sources["gt"] = reference
    figure = go.Figure()
    source_names = list(sources)
    for name in source_names:
        wrist = _xyz_mm(sources[name]["joints_camera"][:, side, 0])
        figure.add_trace(go.Scatter3d(x=wrist[:, 0], y=wrist[:, 1], z=wrist[:, 2], mode="lines",
            name=LABELS[name], line={"color": COLORS[name], "width": 4 if name != "raw" else 2,
                                     "dash": "dash" if name == "raw" else "solid"},
            opacity=.6 if name == "gt" else .95, connectgaps=False))
    if uncalibrated:
        corners = []
        for depth in (280., 1200.):
            half_x = depth * np.tan(np.deg2rad(horizontal_fov / 2))
            half_y = half_x / image_aspect
            corners.extend([[-half_x, -half_y, depth], [half_x, -half_y, depth],
                            [half_x, half_y, depth], [-half_x, half_y, depth],
                            [-half_x, -half_y, depth], None])
        fx, fy, fz = [], [], []
        for p in corners:
            point = [None, None, None] if p is None else [p[0], p[2], -p[1]]
            for axis, values in enumerate((fx, fy, fz)):
                values.append(point[axis])
        figure.add_trace(go.Scatter3d(x=fx, y=fy, z=fz, mode="lines", name="Approx. 60° FOV frustum",
            line={"color": "#8993a4", "width": 2, "dash": "dot"}, opacity=.45, hoverinfo="skip"))
    stage_name = "refined" if "refined" in tracks else next(reversed(tracks))
    base = _xyz_mm(tracks[stage_name]["joints_camera"][:, side, 0])
    window_index = len(figure.data)
    figure.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines+markers", name="TCN context · ±15 frames",
        line={"color": "rgba(255,210,40,.34)", "width": 17}, marker={"color": "#ffd52a", "size": 3},
        hoverinfo="skip"))
    figure.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="lines", name="TCN context edge",
        line={"color": "#ffe45c", "width": 5}, hoverinfo="skip"))
    figure.add_trace(go.Scatter3d(x=[], y=[], z=[], mode="markers", name="Playhead",
        marker={"color": "#111827", "size": 7, "line": {"color": "white", "width": 2}}))
    figure.update_layout(height=510, margin={"l": 0, "r": 0, "t": 38, "b": 0},
        title="Camera-space wrist trajectory · depth preserved", scene={"aspectmode": "cube",
        "xaxis_title": "Right (mm)", "yaxis_title": "Depth (mm)", "zaxis_title": "Up (mm)"},
        legend={"orientation": "h", "y": 1.12}, uirevision="camera-wrist-ribbon")
    updates = []
    for frame_index in range(len(base)):
        lo, hi = max(0, frame_index - window), min(len(base), frame_index + window + 1)
        ribbon = base[lo:hi]
        updates.append([
            {"x": ribbon[:, 0], "y": ribbon[:, 1], "z": ribbon[:, 2]},
            {"x": ribbon[:, 0], "y": ribbon[:, 1], "z": ribbon[:, 2]},
            {"x": [base[frame_index, 0]], "y": [base[frame_index, 1]], "z": [base[frame_index, 2]]},
        ])
    return figure, updates, [window_index, window_index + 1, window_index + 2]


def diagnostic_figures(tracks, timestamps, side, reference=None):
    angle = go.Figure()
    speed = go.Figure()
    gt_root = reference.get("root_rotation_camera_canonical") if reference is not None else None
    if gt_root is not None:
        gt_root = gt_root[:, side]
        root_names = [name for name in ("raw", "structured_init", "refined") if name in tracks]
        for name in root_names:
            track = tracks[name]
            pred = track.get("root_rotation_camera_canonical")
            if pred is None and "mano_rotations" in track:
                pred = track["mano_rotations"][:, :, 0]
            if pred is None:
                continue
            pred = pred[:, side]
            rel = np.swapaxes(gt_root, -1, -2) @ pred
            error = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
            error[~(np.isfinite(pred).all((1, 2)) & np.isfinite(gt_root).all((1, 2)))] = np.nan
            angle.add_trace(go.Scatter(x=timestamps, y=error, name=LABELS[name],
                line={"color": COLORS[name], "dash": "dash" if name == "raw" else "solid"},
                customdata=np.arange(len(timestamps)), connectgaps=False))
    angle.update_layout(
        height=300, margin={"l": 48, "r": 12, "t": 24, "b": 42},
        title={"text": "Root orientation error · degrees", "x": .02},
        showlegend=True, legend={"orientation": "h", "y": -.22, "x": 0},
        hovermode="x unified",
    )
    angle.update_xaxes(title_text="Time (s)", showgrid=True, gridcolor="#edf0f3")
    angle.update_yaxes(title_text="Degrees", rangemode="tozero",
                       showgrid=True, gridcolor="#edf0f3")
    if len(timestamps):
        angle.add_vline(x=float(timestamps[0]), line_color="#202833", line_width=1)
    if not angle.data:
        angle.add_annotation(
            text="Needs an aligned independent root-rotation reference",
            x=.5, y=.5, xref="paper", yref="paper", showarrow=False,
        )
    speed_names = [name for name in ("raw", "structured_init", "refined") if name in tracks]
    source = {name: tracks[name] for name in speed_names}
    if reference is not None:
        source["gt"] = reference
    for name, track in source.items():
        wrist = track["joints_camera"][:, side, 0]
        speed_values = np.linalg.norm(np.diff(wrist, axis=0), axis=-1) / np.diff(timestamps) * 1000
        speed.add_trace(go.Scatter(x=timestamps[1:], y=speed_values, name=LABELS[name],
                          line={"color": COLORS.get(name, "#111827"),
                                "dash": "dash" if name == "raw" else "solid"},
                          customdata=np.arange(1, len(timestamps)), connectgaps=False))
    speed.update_layout(
        height=300, margin={"l": 48, "r": 12, "t": 24, "b": 42},
        title={"text": "Wrist speed · mm/s", "x": .02},
        showlegend=True, legend={"orientation": "h", "y": -.22, "x": 0},
        hovermode="x unified",
    )
    speed.update_xaxes(title_text="Time (s)", showgrid=True, gridcolor="#edf0f3")
    speed.update_yaxes(title_text="mm/s", rangemode="tozero",
                       showgrid=True, gridcolor="#edf0f3")
    if len(timestamps):
        speed.add_vline(x=float(timestamps[0]), line_color="#202833", line_width=1)
    return angle, speed


def support_states(timestamps, detected, bridged, supported, occluded=None):
    """Create one validated detected/gap-filled/unsupported state per hand and frame."""
    times = np.asarray(timestamps, float)
    masks = [np.asarray(mask, dtype=bool) for mask in (detected, bridged, supported)]
    if any(mask.shape != (len(times), 2) for mask in masks):
        raise ValueError("Support masks must have shape (frames, left/right hands)")
    detected, bridged, supported = masks
    occluded = None if occluded is None else np.asarray(occluded, dtype=bool)
    if occluded is not None:
        if occluded.ndim > 2:
            occluded = np.any(occluded, axis=tuple(range(2, occluded.ndim)))
        if occluded.shape != (len(times), 2):
            raise ValueError("Occlusion mask must have shape (frames, left/right hands)")
    states = []
    for frame in range(len(times)):
        state = {}
        for side, label in enumerate(("left", "right")):
            kind = ("detected" if detected[frame, side] else
                    "gap-filled" if bridged[frame, side] and supported[frame, side]
                    else "unsupported")
            state[label] = {
                "state": kind,
                "occluded": bool(occluded[frame, side]) if occluded is not None else False,
            }
        states.append(state)
    return states


def disentangled_stage_html(video_bytes, right_figure, left_figure, space_figure,
                            right_updates, left_updates, space_updates,
                            right_angle_figure, left_angle_figure,
                            right_speed_figure, left_speed_figure,
                            timestamps, detected, bridged, unsupported, occluded,
                            initial_frame=0):
    """Link video, pose views, per-hand support and readable motion diagnostics."""
    import base64
    from plotly.offline import get_plotlyjs

    encode = lambda obj: json.dumps(obj, cls=PlotlyJSONEncoder, separators=(",", ":"))
    figures = [right_figure.to_plotly_json(), left_figure.to_plotly_json(),
               space_figure.to_plotly_json(), right_angle_figure.to_plotly_json(),
               left_angle_figure.to_plotly_json(), right_speed_figure.to_plotly_json(),
               left_speed_figure.to_plotly_json()]
    # Each scene fits inside its own grid cell; legends stay below the canvas.
    for figure in figures[:3]:
        figure["layout"].update(height=390, autosize=True, title=None,
            margin={"l": 8, "r": 8, "t": 12, "b": 70},
            legend={"orientation": "h", "y": -.08, "yanchor": "top",
                    "x": 0, "font": {"size": 10}})
        figure["layout"]["scene"]["domain"] = {"x": [.06, .94], "y": [.12, 1]}
        for axis in ("xaxis", "yaxis", "zaxis"):
            figure["layout"]["scene"].setdefault(axis, {}).update(
                title={"text": ""}, showgrid=False, zeroline=False,
                showline=False, showticklabels=False, showbackground=False)
        figure["layout"]["scene"]["camera"] = {"eye": {"x": .9, "y": .9, "z": .7}}
    # A light spatial frame keeps free wrist motion legible without numeric clutter.
    for axis, label in (("xaxis", "Right"), ("yaxis", "Depth"), ("zaxis", "Up")):
        figures[2]["layout"]["scene"][axis].update(
            showgrid=True, gridcolor="#edf0f3", title={"text": label, "font": {"size": 10}})
    for figure in figures[3:]:
        figure["layout"].update(height=300, autosize=True,
                                margin={"l": 48, "r": 12, "t": 35, "b": 52})
    times = np.asarray(timestamps, float).tolist()
    support = support_states(times, detected, bridged, ~np.asarray(unsupported, dtype=bool),
                             occluded)
    video = base64.b64encode(video_bytes).decode("ascii")
    figure_data = encode(figures)
    right_data = encode(right_updates)
    left_data = encode(left_updates)
    space_data = encode(space_updates)
    support_data = encode(support)
    time_data = encode(times)
    plotly = get_plotlyjs()
    return f'''<!doctype html><html><head><meta charset="utf-8"><script>{plotly}</script>
<style>
body{{font:13px system-ui;margin:0;color:#202833}} .media{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}
.panel{{position:relative;min-width:0;overflow:hidden;border:1px solid #dce2e8;border-radius:8px;background:white}}
.empty{{position:absolute;top:50%;left:0;right:0;text-align:center;color:#8491a0;font-size:13px;pointer-events:none}}
.panel h3{{font-size:14px;margin:0;padding:12px 16px;background:#f5f7fa;border-bottom:1px solid #e4e8ee}}
.media video{{display:block;width:100%;height:390px;object-fit:contain;background:#101418}} .plot{{height:390px;width:100%;min-width:0}}
.research{{margin-top:16px}} summary{{cursor:pointer;color:#536174;padding:12px 0}}
.controls{{display:flex;gap:8px;align-items:center;margin:4px 0}} .controls input{{flex:1}}
.timeline{{margin:9px 0 16px}} .support-legend{{display:flex;gap:14px;flex-wrap:wrap;margin:8px 0;color:#536174}}
.support-key{{display:flex;align-items:center;gap:5px}} .swatch{{width:13px;height:13px;border-radius:2px}}
.swatch.detected{{background:#22a366}} .swatch.gap-filled{{background:#e8b63e}} .swatch.unsupported{{background:#d94c55}}
.support-lane{{display:grid;grid-template-columns:52px minmax(0,1fr);align-items:center;gap:8px;margin:6px 0}}
.lane-label{{font-weight:600}} .track{{height:15px;display:flex;position:relative;cursor:pointer;border-radius:3px;overflow:visible}}
.cell{{flex:1;min-width:1px}} .detected{{background:#22a366}} .gap-filled{{background:#e8b63e}} .unsupported{{background:#d94c55}}
.occluded{{background-image:repeating-linear-gradient(135deg,transparent 0 3px,#8a58b4 3px 5px)}}
.playhead{{position:absolute;top:-3px;bottom:-3px;width:2px;background:#101418;pointer-events:none}}
.diagnostics{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}}
.diag-card{{min-width:0;border:1px solid #e4e8ee;border-radius:7px;padding:4px}}
.diag-card h4{{font-size:13px;margin:5px 8px;color:#536174}} .diag{{height:300px;min-width:0}}
@media(max-width:640px){{.media{{grid-template-columns:1fr}}.media video,.plot{{height:400px}}.diagnostics{{grid-template-columns:1fr}}}}
</style></head><body>
<div class="media">
<section class="panel"><h3>Video with overlay · both hands</h3><video id="video" controls playsinline preload="metadata" src="data:video/mp4;base64,{video}"></video></section>
<section class="panel"><h3>Right hand · wrist pinned at origin</h3><div id="right" class="plot"></div><div id="right-empty" class="empty" hidden>No supported pose at this frame</div></section>
<section class="panel"><h3>Left hand · wrist pinned at origin</h3><div id="left" class="plot"></div><div id="left-empty" class="empty" hidden>No supported pose at this frame</div></section>
<section class="panel"><h3>Both hands · free wrist movement in camera space</h3><div id="space" class="plot"></div></section>
</div>
<div class="controls"><button id="prev">‹ Prev</button><button id="play">Play</button><button id="pause">Pause</button>
<input id="scrub" type="range" min="0" max="{len(times)-1}" value="{initial_frame}" step="1"><button id="next">Next ›</button>
<output id="readout"></output></div>
<details class="research"><summary>Show support timeline and motion diagnostics</summary>
<div class="timeline"><b>Frame support by hand</b>
<div class="support-legend">
<span class="support-key"><i class="swatch detected"></i>Detected</span>
<span class="support-key"><i class="swatch gap-filled"></i>Gap-filled / reconstructed</span>
<span class="support-key"><i class="swatch unsupported"></i>Unsupported</span>
<span class="support-key"><i class="swatch" style="background:repeating-linear-gradient(135deg,#fff 0 3px,#8a58b4 3px 5px)"></i>Occlusion annotated</span>
</div>
<div class="support-lane"><span class="lane-label">Left</span><div id="support-left" class="track"></div></div>
<div class="support-lane"><span class="lane-label">Right</span><div id="support-right" class="track"></div></div>
</div>
<h3>Motion diagnostics · click a curve to seek the shared playhead</h3>
<p>Wrist speed compares frame-to-frame motion. Root orientation error is shown only when an aligned reference is available.</p>
<div class="diagnostics">
<section class="diag-card"><h4>Left · orientation</h4><div id="angle-left" class="diag"></div></section>
<section class="diag-card"><h4>Right · orientation</h4><div id="angle-right" class="diag"></div></section>
<section class="diag-card"><h4>Left · wrist speed</h4><div id="speed-left" class="diag"></div></section>
<section class="diag-card"><h4>Right · wrist speed</h4><div id="speed-right" class="diag"></div></section>
</div></details>
<script>
const figures={figure_data}, rightUpdates={right_data}, leftUpdates={left_data}, spaceUpdates={space_data};
const states={support_data}, times={time_data}, initial={initial_frame};
const ids=['right','left','space','angle-right','angle-left','speed-right','speed-left'];
Promise.all(ids.map((id,i)=>Plotly.newPlot(id,figures[i].data,figures[i].layout,{{responsive:true,displayModeBar:i<3}}))).then(()=>{{
 document.querySelector('.research').addEventListener('toggle',()=>{{if(document.querySelector('.research').open)ids.slice(3).forEach(id=>Plotly.Plots.resize(document.getElementById(id)))}});
 const video=document.getElementById('video'), slider=document.getElementById('scrub'), readout=document.getElementById('readout');
 let frame=initial, pending=Promise.resolve(); let lastVideoFrame=-1;
 for(const side of ['left','right']){{const bar=document.getElementById('support-'+side);states.forEach((frameState,i)=>{{const s=frameState[side];const el=document.createElement('span');el.className='cell '+s.state+(s.occluded?' occluded':'');el.title=`${{side}} hand · ${{times[i].toFixed(2)}} s · ${{s.state}}${{s.occluded?' · occlusion annotated':''}}`;el.onclick=()=>seek(i);bar.appendChild(el)}});const cursor=document.createElement('i');cursor.className='playhead';bar.appendChild(cursor)}}
 const cursors=['left','right'].map(side=>document.querySelector('#support-'+side+' .playhead'));
 function update(next,seekVideo=false){{frame=Math.max(0,Math.min(Number(next),times.length-1));slider.value=frame;readout.value=`${{frame+1}} / ${{times.length}} · ${{times[frame].toFixed(2)}} s`;
  cursors.forEach(cursor=>cursor.style.left=`${{100*frame/Math.max(1,times.length-1)}}%`);
  if(seekVideo&&Math.abs(video.currentTime-(times[frame]-times[0]))>.005)video.currentTime=Math.max(0,times[frame]-times[0]);
  pending=pending.then(async()=>{{
   for(const [id,values] of [['right',rightUpdates[frame]],['left',leftUpdates[frame]]])
    document.getElementById(id+'-empty').hidden=values.some(v=>v.x.some(x=>typeof x==='number'&&Number.isFinite(x)));
   for(const [id,values] of [['right',rightUpdates[frame]],['left',leftUpdates[frame]],['space',spaceUpdates[frame]]])
    await Plotly.restyle(id,{{x:values.map(v=>v.x),y:values.map(v=>v.y),z:values.map(v=>v.z)}},values.map((_,i)=>i));
   const t=times[frame];for(const id of ids.slice(3))await Plotly.relayout(id,{{'shapes[0].x0':t,'shapes[0].x1':t}});}});
 }}
 function seek(i){{update(i,true)}}
 slider.oninput=()=>seek(slider.value); document.getElementById('prev').onclick=()=>seek(frame-1);document.getElementById('next').onclick=()=>seek(frame+1);
 document.getElementById('play').onclick=()=>video.play();document.getElementById('pause').onclick=()=>video.pause();
 function syncVideo(){{const t=times[0]+video.currentTime;let i=0;while(i+1<times.length&&times[i+1]<=t)i++;if(i!==lastVideoFrame){{lastVideoFrame=i;update(i,false)}}}}
 video.addEventListener('timeupdate',syncVideo);video.addEventListener('seeked',syncVideo);
 setInterval(()=>{{if(!video.paused)syncVideo()}},80);
 ids.slice(3).forEach(id=>document.getElementById(id).on('plotly_click',e=>{{const p=e.points&&e.points[0];if(p)seek(Number(p.customdata??p.pointIndex))}}));
 update(initial,true);
}});
</script></body></html>'''


def pose_sequence_html(figure, frames, times, initial_index=0, video_bytes=None):
    """Render an animated Plotly view, optionally synchronized to an MP4 playback clock."""
    frame_data = json.dumps(frames, cls=PlotlyJSONEncoder, separators=(",", ":"))
    time_data = json.dumps(times, separators=(",", ":"))
    active = min(max(initial_index, 0), len(frames) - 1)
    post_script = r"""
(() => {
  const graph = document.getElementById('{plot_id}');
  const frames = __FRAME_DATA__;
  const times = __TIME_DATA__;
  const slider = document.getElementById('pose-time');
  const readout = document.getElementById('pose-time-readout');
  const playButton = document.getElementById('pose-play');
  const pauseButton = document.getElementById('pose-pause');
  const video = document.getElementById('pose-source-video');
  let index = __ACTIVE_FRAME__;
  const clone = value => value ? JSON.parse(JSON.stringify(value)) : null;
  let camera = clone(graph._fullLayout.scene.camera);
  let playing = false;
  let timer = null;
  let updateQueue = Promise.resolve();

  const copyCamera = () => clone(camera);
  graph.on('plotly_relayout', () => {
    const current = graph._fullLayout.scene.camera;
    if (current) camera = clone(current);
  });

  function showFrame(nextIndex, syncVideo = true) {
    index = Math.min(Math.max(Number(nextIndex), 0), frames.length - 1);
    if (video && syncVideo) {
      const videoTime = Math.max(0, times[index] - times[0]);
      if (Math.abs(video.currentTime - videoTime) > 0.08) video.currentTime = videoTime;
    }
    updateQueue = updateQueue.then(async () => {
      const current = frames[index];
      await Plotly.restyle(graph, {
        x: current.map(trace => trace.x),
        y: current.map(trace => trace.y),
        z: current.map(trace => trace.z)
      }, current.map((_, traceIndex) => traceIndex));
      const savedCamera = copyCamera();
      const visibleCamera = graph._fullLayout.scene.camera;
      if (savedCamera && JSON.stringify(visibleCamera) !== JSON.stringify(savedCamera)) {
        await Plotly.relayout(graph, {'scene.camera': savedCamera});
      }
      camera = clone(graph._fullLayout.scene.camera) || savedCamera;
      slider.value = index;
      readout.textContent = `${times[index].toFixed(2)} s`;
    });
    return updateQueue;
  }

  slider.addEventListener('input', () => showFrame(slider.value));
  if (video) {
    let lastSynced = -1;
    let syncTimer = null;
    const syncFromVideo = () => {
      const target = times[0] + video.currentTime;
      let nearest = 0;
      for (let i = 1; i < times.length && times[i] <= target; i++) nearest = i;
      if (nearest !== lastSynced) {
        lastSynced = nearest;
        showFrame(nearest, false);
      }
    };
    video.addEventListener('timeupdate', syncFromVideo);
    video.addEventListener('seeked', syncFromVideo);
    video.addEventListener('play', () => {
      if (!syncTimer) syncTimer = setInterval(syncFromVideo, 80);
    });
    video.addEventListener('pause', () => {
      if (syncTimer) clearInterval(syncTimer);
      syncTimer = null;
    });
    playButton.addEventListener('click', () => video.play());
    pauseButton.addEventListener('click', () => video.pause());
    video.addEventListener('ended', () => video.pause());
  } else {
    playButton.addEventListener('click', () => {
      if (playing) return;
      playing = true;
      async function advance() {
        if (!playing) return;
        await showFrame((index + 1) % frames.length);
        if (playing) timer = setTimeout(advance, 100);
      }
      advance();
    });
    pauseButton.addEventListener('click', () => {
      playing = false;
      clearTimeout(timer);
    });
  }
  slider.value = index;
  readout.textContent = `${times[index].toFixed(2)} s`;
})();
""".replace("__FRAME_DATA__", frame_data).replace("__TIME_DATA__", time_data)
    post_script = post_script.replace("__ACTIVE_FRAME__", str(active))
    controls = """
<style>
  #pose-controls { display:flex; align-items:center; gap:8px; height:42px; font:14px sans-serif; }
  #pose-controls button { padding:5px 12px; }
  #pose-time { flex:1; min-width:80px; }
  #pose-time-readout { min-width:54px; text-align:right; }
  #pose-media-grid { display:grid; grid-template-columns:1fr 1.15fr; gap:10px; align-items:start; }
  #pose-source-video { width:100%; max-height:540px; background:#101418; }
  #pose-chart-wrap { min-width:0; }
  @media(max-width:850px) { #pose-media-grid { grid-template-columns:1fr; } }
</style>
<div id="pose-controls">
  <button id="pose-play" type="button">Play</button>
  <button id="pose-pause" type="button">Pause</button>
  <input id="pose-time" type="range" min="0" max="__MAX_FRAME__" step="1">
  <output id="pose-time-readout"></output>
</div>
""".replace("__MAX_FRAME__", str(len(frames) - 1))
    chart = figure.to_html(
        full_html=False, include_plotlyjs=True, div_id="pose-sequence-chart",
        config={"responsive": True, "displayModeBar": True}, post_script=post_script,
    )
    if video_bytes is None:
        return controls + chart
    encoded_video = base64.b64encode(video_bytes).decode("ascii")
    media = f'<div id="pose-media-grid"><video id="pose-source-video" controls playsinline preload="metadata" src="data:video/mp4;base64,{encoded_video}"></video><div id="pose-chart-wrap">{chart}</div></div>'
    return controls + media


def trajectory_plot(tracks, side, reference=None, world=False):
    figure = make_subplots(rows=4, cols=1, shared_xaxes=True,
                          subplot_titles=("Wrist x", "Wrist y", "Wrist depth z", "Thumb–index aperture"),
                          vertical_spacing=.08)
    sources = {m: (t["joints_camera"], t["timestamps"]) for m, t in tracks.items()}
    if reference is not None:
        sources["gt"] = (reference["joints_camera"], reference["timestamps"])
    for method, (joints, timestamps) in sources.items():
        hand = joints[:, side] * 1000
        values = [hand[:, 0, i] for i in range(3)]
        values.append(np.linalg.norm(hand[:, 4] - hand[:, 8], axis=-1))
        for row, value in enumerate(values, 1):
            figure.add_trace(go.Scatter(
                x=timestamps, y=value, name=LABELS[method], legendgroup=method, showlegend=row == 1,
                line={"color": COLORS[method]}, connectgaps=False,
            ), row=row, col=1)
            figure.update_yaxes(title_text="mm", row=row, col=1)
    figure.update_xaxes(title_text="Time (s)", row=4, col=1)
    figure.update_layout(height=760, margin={"l": 20, "r": 20, "t": 30, "b": 20})
    return figure


def metric_plot(table, metric, title):
    finite = table[np.isfinite(table[metric])].copy()
    figure = go.Figure(go.Bar(
        x=finite[metric], y=[LABELS[m] for m in finite.method], orientation="h",
        marker_color=[COLORS[m] for m in finite.method], text=finite[metric].round(2),
        textposition="outside", cliponaxis=False,
    ))
    figure.update_layout(height=max(300, 42 * len(finite) + 80), showlegend=False,
                         margin={"l": 10, "r": 70, "t": 10, "b": 20},
                         xaxis={"title": title, "rangemode": "tozero"},
                         yaxis={"autorange": "reversed"})
    return figure
