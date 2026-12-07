"""Shared presentation for dataset and uploaded-video demonstrations."""

import json

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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


def pose_sequence_plot(tracks, sides, relative, reference=None, initial_frame=0, world=False):
    """Build the 3D view and coordinate-only frames for the complete sequence."""
    sources = {method: track["joints_camera"] for method, track in tracks.items()}
    if reference is not None:
        sources["gt"] = reference["joints_camera"]
    timestamps = next(iter(tracks.values()))["timestamps"]
    stride = 3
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


def pose_sequence_html(figure, frames, times, initial_index=0):
    """Render a local Plotly view whose frame updates explicitly preserve its camera."""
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

  function showFrame(nextIndex) {
    index = Math.min(Math.max(Number(nextIndex), 0), frames.length - 1);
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
    return controls + chart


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
