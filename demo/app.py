"""Dataset and recorded-footage demo. Run with python -m streamlit run demo/app.py."""

import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from calibration_ui import render_calibration
from mano_mesh import add_mesh, load_mesh
from views import (
    both_hands_camera_figure,
    diagnostic_figures,
    disentangled_stage_html,
    metric_plot,
    trajectory_plot,
    wrist_pinned_figure,
)

from hand_motion._core.demo.camera_track import convention_check, load_camera_track
from hand_motion._core.demo.demonstration import (
    LABELS,
    METHODS,
    METRICS,
    attach_reference,
    compare_metrics,
    load_run,
    prepare_dataset,
    render_video,
)
from hand_motion._core.demo.state import DESCRIPTIONS, footage_signature, projection_key
from hand_motion._core.demo.video import process_video

ERRORS = (ValueError, TypeError, RuntimeError, OSError, KeyError, subprocess.SubprocessError, cv2.error)


@st.cache_data(show_spinner=False)
def _cached_run(run_path, revision):
    """Cache loaded arrays by run/export revision so frame interactions stay lightweight."""
    return load_run(Path(run_path))


def _run_revision(run):
    run = Path(run)
    paths = [run / "run.json", run / "reference.npz"]
    try:
        metadata = json.loads((run / "run.json").read_text())
        paths += [Path(path) for path in metadata.get("exports", {}).values()]
    except (OSError, ValueError):
        pass
    return tuple((str(path), path.stat().st_mtime_ns if path.exists() else -1) for path in paths)


def dataset_input():
    files = sorted(Path("work/seqs").glob("s*/*.npz"))
    if not files:
        st.info("No dataset recordings found in work/seqs.")
        return None
    subjects = sorted({p.parent.name for p in files})
    with st.container(border=True):
        preset = st.session_state.get("benchmark_recording")
        preset_subject = preset.split("/")[0] if preset else None
        subject = st.selectbox("Subject", subjects, index=subjects.index(preset_subject) if preset_subject in subjects else (subjects.index("s06") if "s06" in subjects else 0))
        recordings = [p for p in files if p.parent.name == subject]
        preset_stem = preset.split("/")[-1] if preset and preset_subject == subject else None
        default_recording = next((i for i, p in enumerate(recordings) if p.stem == preset_stem), 0)
        path = st.selectbox("Recording", recordings, index=default_recording, format_func=lambda p: p.stem)
        st.caption("Uses this subject's held-out fold model and full recording. "
                   "RGB frames and ground truth come from the paired dataset.")
        load = st.button("Load dataset recording", type="primary")
        load = load or st.session_state.pop("benchmark_autoload", False)
    key = f"{subject}/{path.stem}"
    if load:
        bar = st.progress(0., "Loading dataset recording")
        try:
            runs = st.session_state.setdefault("dataset_runs", {})
            if key not in runs:
                runs[key] = str(prepare_dataset(path, progress=lambda f, text: bar.progress(f, text)))
            st.session_state["dataset_run"] = runs[key]
        except ERRORS as error:
            st.error(f"Dataset preparation failed. {error}")
        finally:
            bar.empty()
    run = st.session_state.get("dataset_run")
    if run and json.loads((Path(run) / "run.json").read_text())["source_name"] == key:
        return Path(run)
    st.info("Choose a subject and recording, then select Load dataset recording.")
    return None


def footage_input():
    with st.container(border=True):
        upload = st.file_uploader("Choose a video", type=["mp4", "mov", "mkv", "avi"])
        seconds = st.slider("Process the first (seconds)", 2, 60, 10)
        with st.expander("Camera settings"):
            tracker_file = st.file_uploader("Camera tracker JSON (optional)", type=["json"])
            tracker = None
            if tracker_file:
                try:
                    tracker = load_camera_track(tracker_file.getvalue())
                    st.json(tracker.summary)
                    check = convention_check(tracker_file.getvalue())
                    if check.get("warning"):
                        st.warning(check["warning"])
                    if tracker.placeholder_dropped:
                        st.caption("A likely placeholder first sample was dropped.")
                    if max(tracker.summary["translation_range_m"]) < .02 and tracker.summary["rotation_range_deg"] < 2:
                        st.caption("The camera barely moved; world-frame results will look much like camera-frame results.")
                    st.caption(f"Intrinsics · fx={tracker.K[0,0]:.1f}, fy={tracker.K[1,1]:.1f} · image {tracker.size[0]}×{tracker.size[1]}")
                except (ValueError, TypeError, OSError) as error:
                    st.error(f"Camera tracker rejected. {error}")
            calibration = st.file_uploader("Camera profile JSON (optional)", type=["json"], disabled=tracker_file is not None)
            saved = st.session_state.get("active_camera_profile")
            use_saved = st.checkbox("Use calibrated camera profile", value=True,
                                    disabled=saved is None or calibration is not None or tracker_file is not None)
            if saved:
                st.caption(f"Selected profile · {saved['name']}")
            fov = st.slider("Assumed horizontal field of view (degrees)", 20, 120, 60,
                            disabled=calibration is not None or (saved is not None and use_saved))
            active_source = ("phone tracker" if tracker_file else "uploaded checkerboard profile" if calibration
                             else "saved checkerboard profile" if saved is not None and use_saved
                             else f"assumed {fov}° horizontal FOV")
            st.caption(f"Active intrinsics source · {active_source}")
            confidence = st.slider("Minimum hand confidence", .15, .9, .5, step=.05)
            with st.expander("Advanced tracker settings"):
                sync_offset = st.number_input("Sync offset (s)", min_value=-1., max_value=1., value=0., step=.01)
            st.caption("Create a camera profile under Calibrate camera for measured intrinsics. "
                       "Without one, the 2D overlay is anchored to detected hand boxes and 3D "
                       "depth/placement remains approximate. Higher confidence rejects uncertain hands.")
        with st.expander("Ground truth (optional)"):
            ground_truth = st.file_uploader("Aligned reference NPZ", type=["npz"])
            st.caption("Independent OpenPose-21 ground truth in camera-space metres, matching "
                       "this normalized clip's 30 Hz timestamps. See docs/DEMO.md for the schema.")
            attach = st.button("Attach reference to current result", disabled=ground_truth is None
                               or "video_run" not in st.session_state)
        process = st.button("Process recording", type="primary", disabled=upload is None)
    camera_settings = (calibration.getvalue().decode('utf-8', errors='replace') if calibration
                       else saved if use_saved and not tracker_file else None)
    track_bytes = tracker_file.getvalue() if tracker_file else None
    signature = (footage_signature(upload.getvalue(), seconds, camera_settings, fov, confidence,
                                   track_bytes, sync_offset if tracker_file else 0.)
                 if upload else None)
    if process:
        bar = st.progress(0., "Preparing recording")
        try:
            profile = json.loads(calibration.getvalue()) if calibration else saved if use_saved and not tracker else None
            with tempfile.TemporaryDirectory(prefix="hand-demo-") as temporary:
                source = Path(temporary) / ("upload" + Path(upload.name).suffix.lower())
                source.write_bytes(upload.getvalue())
                result = process_video(
                    source, seconds=seconds, horizontal_fov=fov, camera_profile=profile,
                    camera_track=tracker, sync_offset_s=sync_offset if tracker else 0.,
                    hand_confidence=confidence,
                    progress=lambda f, text: bar.progress(f, text),
                )
            st.session_state["video_run"] = str(result)
            metadata_path = result / "run.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["source_name"] = upload.name
            metadata["request_signature"] = signature
            metadata_path.write_text(json.dumps(metadata, indent=2))
            if ground_truth:
                attach_reference(result, ground_truth)
        except ERRORS as error:
            st.error(f"Processing failed. {error}")
        finally:
            bar.empty()
    if attach:
        try:
            attach_reference(st.session_state["video_run"], ground_truth)
            st.success("Reference attached. Error metrics are now available.")
        except ERRORS as error:
            st.error(f"Reference rejected. {error}")
    if "video_run" not in st.session_state:
        st.info("Upload a short, well-lit clip of one person. The saved models run without retraining.")
        return None
    run = Path(st.session_state["video_run"])
    metadata = json.loads((run / "run.json").read_text())
    if upload and signature != metadata.get("request_signature"):
        st.info(f"Showing the saved result for {metadata.get('source_name', 'the previous recording')}. "
                "Select Process recording to apply the current video and camera settings.")
    return run


def show_metrics(tracks, reference, selected, sides, is_dataset):
    st.caption("Metrics cover the full processed recording. The video playback interval does not change them.")
    subset = st.radio("Evaluation frames", ["detected", "gaps", "common"], horizontal=True,
                      format_func={"detected": "Matched detected frames", "gaps": "Filled gaps",
                                   "common": "All supported frames"}.get)
    summary, detail, coverage = compare_metrics(tracks, reference, subset, sides,
                                               min_detections=50 if is_dataset else 1)
    table = coverage[coverage.method.isin(selected)].copy()
    table["method"] = table.method.map(LABELS)
    if reference is None:
        st.info("No ground truth is attached. Coverage and motion curves are available; "
                "position, aperture and acceleration error require a reference.")
    elif summary.empty:
        st.info("No eligible matched reference frames in this subset. Dataset tracks need "
                "at least 50 original detections per hand.")
    else:
        visible = summary[summary.method.isin(selected)]
        if not visible.empty:
            metric = st.selectbox("Metric to compare", list(METRICS), format_func=METRICS.get)
            if np.isfinite(visible[metric]).any():
                st.plotly_chart(metric_plot(visible, metric, METRICS[metric]), width="stretch")
            else:
                st.info("No valid samples for this metric. Motion errors require consecutive reference frames.")
            st.caption("Lower error is better. These values use the full clip and the selected hands.")
            columns = ["method", metric, "Matched frames"]
            error_label = f"Error ({METRICS[metric].rsplit('(', 1)[1]}"
            st.dataframe(visible[columns].rename(columns={"method": "Method", metric: error_label})
                         .assign(Method=lambda d: d.Method.map(LABELS)).round(2), hide_index=True,
                         width="stretch")
            with st.expander("All primary error metrics"):
                full = visible[["method", "Matched frames", *METRICS]].rename(
                    columns={"method": "Method", **METRICS})
                full["Method"] = full.Method.map(LABELS)
                st.dataframe(full.round(2), hide_index=True, width="stretch")
            st.download_button("Download clip metrics CSV", detail.to_csv(index=False),
                               file_name="clip_metrics.csv", mime="text/csv")
            with st.expander("Additional error metrics"):
                extras = {"fingertip_mpjpe": "Wrist-relative fingertip error (mm)",
                          "acceleration": "Wrist-relative pose acceleration error (mm/s²)",
                          "world_acceleration": "World-oriented pose acceleration error (mm/s²)",
                          "bone_error": "Bone length error (mm)", "depth_mm": "Wrist depth error (mm)",
                          "wrist_speed_ratio": "Wrist speed / GT speed"}
                keys = [k for k in extras if k in visible]
                advanced = visible[["method", *keys]].rename(columns={"method": "Method", **extras})
                advanced["Method"] = advanced.Method.map(LABELS)
                st.dataframe(advanced.round(3), hide_index=True, width="stretch")
                if "rotations" in reference:
                    st.caption("World-oriented pose errors rotate wrist-relative vectors using dataset "
                               "camera rotations for evaluation only. They do not measure absolute world wrist position.")
        else:
            st.info("The selected methods have no error values for this frame subset. "
                    "Raw WiLoR has no filled-gap or all-supported-frame comparison; "
                    "select matched detected frames or another method.")
        st.caption("Errors use fixed common support across every computed method. Toggling a method "
                   "does not change the comparison frames. Hands contribute equally. Temporal errors "
                   "require consecutive valid frames. Raw WiLoR is compared on detected frames only.")
    st.write("**Coverage · full recording**")
    st.dataframe(table.rename(columns={"method": "Method", "hand": "Hand"}).round(2),
                 hide_index=True, width="stretch")


def show_study(selected):
    source = Path("work/cross_subject/summary.csv")
    if not source.exists():
        st.info("The saved cross-subject study summary is unavailable.")
        return
    st.caption("Frozen three-fold dataset results · nine subjects · equal subject means. "
               "These aggregate results are separate from the currently displayed recording.")
    table = pd.read_csv(source)
    table = table[(table.subset == "detected") & table.method.isin(selected)]
    table = table.set_index("method").reindex([m for m in selected if m in set(table.method)]).reset_index()
    if table.empty:
        st.info("These selected methods are intermediate stages without saved aggregate study results. "
                "Use Clip metrics to inspect them, or select a baseline or final method.")
        return
    metric = st.selectbox("Study metric", list(METRICS), format_func=METRICS.get)
    st.plotly_chart(metric_plot(table, metric, METRICS[metric]), width="stretch")
    error_label = f"Mean error ({METRICS[metric].rsplit('(', 1)[1]}"
    table = table[["method", metric]].rename(columns={"method": "Method", metric: error_label})
    table["Method"] = table.Method.map(LABELS)
    st.dataframe(table.round(2), hide_index=True, width="stretch")
    st.caption("The saved study includes nine methods. Fixed-shape and shape-plus-rotation "
               "intermediates are available for clip inspection and are not in that saved aggregate. "
               "Prior subject exposure and one seed per fold are documented in docs/METHODOLOGY.md.")


def show_result(run):
    metadata, tracks, reference = _cached_run(str(run), _run_revision(run))
    st.subheader(metadata.get("source_name", "Recording"))
    st.caption(f"{metadata.get('model_label', 'Deployment model')} · "
               f"{metadata['frames'] / 30:.1f} seconds · camera coordinates")
    with st.expander("What does each method do?"):
        st.write("The final pipeline combines structured stabilization with learned orientation "
                 "and wrist corrections. Other entries are baselines, intermediate stages or component comparisons.")
        st.dataframe({"Method": [LABELS[m] for m in METHODS],
                      "Purpose": [DESCRIPTIONS[m] for m in METHODS]}, hide_index=True, width="stretch")
    if metadata.get("source_fps", 30) < 25:
        st.warning("Low source frame rate: resampling repeats frames and cannot restore missing motion detail.")
    if not metadata.get("camera_calibrated"):
        st.caption("Camera settings are approximate. Absolute depth and placement are approximate.")
    usable = tracks["raw"]["valid"].any(axis=1)
    first_usable = int(np.flatnonzero(usable)[0]) if usable.any() else 0
    available = [m for m in LABELS if m != "gt" and m in tracks]
    key = f"methods_{run.name}"
    if key not in st.session_state:
        st.session_state[key] = [m for m in ("raw", "structured_init", "refined") if m in available]
    provenance = st.columns([4, 1])
    model_label = metadata.get("model_label", "Deployment model")
    provenance[0].markdown(f"`{model_label} · Policy status: verified at inference`" if metadata.get("policy") else
                           f"`{model_label} · Reference-free trajectory` ")
    with provenance[1].popover("Provenance"):
        st.write("**Model route**", model_label)
        policy_path = Path(metadata["policy"]) if metadata.get("policy") else None
        st.write("**Policy**", str(policy_path) if policy_path else "No dataset policy")
        if policy_path and policy_path.is_file():
            policy = json.loads(policy_path.read_text())
            st.write("**Policy file SHA-256**", hashlib.sha256(policy_path.read_bytes()).hexdigest())
            st.write("**Recorded weights**", "SHA-256 manifest present" if policy.get("sha256") else "No manifest")
            stages = policy.get("stages", {})
            if stages:
                st.write("**Selected epochs**", " · ".join(f"{name}: {info.get('epoch', '—')}" for name, info in stages.items()))
        st.write("**Ground truth**", "Attached" if reference is not None else "Not supplied")
        fallback = bool(metadata.get("wrist_fallback", False))
        st.write("**Wrist stage**", "Initializer fallback" if fallback else "Trained refinement" if "wrist_refined" in tracks or "refined" in tracks else "Initializer")
        st.caption("Fold assignment is resolved from the recording's held-out split before inference.")

    with st.expander("Compare all methods and diagnostics"):
        st.caption("Start with the three principal stages. Additional smoothing and control variants are available here.")
        all_button, core_button = st.columns(2)
        if all_button.button("Select all available methods"):
            st.session_state[key] = available
        if core_button.button("Reset to three principal methods"):
            st.session_state[key] = [m for m in ("raw", "structured_init", "refined") if m in available]
        selected = st.multiselect("Visible methods", available, format_func=LABELS.get, key=key)
    if not selected:
        selected = ["raw"] if "raw" in available else available[:1]
    sides = (0, 1)
    visible = {m: tracks[m] for m in selected}
    visible_gt = reference
    views = ["Visual disentanglement", "Trajectories", "Metrics", "Study", "Export trajectories"]
    view_key = f"result_view_{run.name}"
    view = st.segmented_control("Inspection workspace", views, default=views[0], key=view_key)
    if view == "Visual disentanglement":
        render_synchronized_stage(run, metadata, tracks, reference, first_usable)
    elif view == "Trajectories":
        side = st.selectbox("Trajectory hand", list(sides), format_func={0: "Left", 1: "Right"}.get)
        st.plotly_chart(trajectory_plot(visible, side, visible_gt), width="stretch")
        st.caption("Gaps indicate unsupported frames. A smoother curve alone does not establish improved accuracy.")
    elif view == "Metrics":
        show_metrics(tracks, reference, selected, sides, metadata.get("mode") == "dataset")
    elif view == "Study":
        show_study(selected)
    elif view == "Export trajectories":
        show_export(run, metadata, tracks, selected)

def render_synchronized_stage(run, metadata, tracks, reference, first_usable):
    @st.fragment
    def stage():
        available = set(tracks)
        layers = ["Layer 0 · Raw WiLoR", "Layer 1 · Structured Initialiser",
                  "Layer 2 · Learned Orientation", "Layer 3 · Learned Wrist"]
        step = st.segmented_control("Pipeline layering", layers, default=layers[-1],
                                    key=f"pipeline_layer_{run.name}")
        level = layers.index(step) if step in layers else 3
        layer_sets = [
            ["raw"],
            ["structured_init"],
            ["orientation_refined"],
            ["refined"],
        ]
        stage_methods = [name for name in layer_sets[level] if name in available]
        if level >= 2 and "orientation_refined" not in available:
            st.caption("This run has no separate orientation-only export; the available pipeline stages are shown.")
        if level >= 3 and "refined" not in available and "wrist_refined" in available:
            stage_methods.append("wrist_refined")
        with st.expander("Compare methods and show research vectors"):
            choices = [name for name in ("raw", "structured_init", "orientation_refined", "wrist_refined", "refined") if name in available]
            visible_names = st.multiselect("Visible 3D traces", choices, default=stage_methods,
                                          format_func=LABELS.get, key=f"clean_layer_traces_{run.name}_{level}")
            stage_methods = visible_names or stage_methods
        show_vectors = st.checkbox("Show subtle pose guides", value=True,
                                   key=f"subtle_pose_guides_{run.name}",
                                   help="Muted blue: wrist-to-fingertip vectors; purple: palm normal; gold: thumb-index aperture.")
        if not stage_methods:
            st.warning("No pipeline stage is available for this run.")
            return
        show_reference = st.checkbox("Show ARCTIC ground truth", value=False,
                                     disabled=reference is None, key=f"clean_stage_gt_{run.name}")
        active_reference = reference if show_reference else None
        show_hand_crop_inset = st.checkbox(
            "Show 2× hand-crop inset", value=False, key=f"hand_crop_inset_{run.name}",
            help="Adds a zoomed crop of the first visible hand in the projected video's upper-right corner.",
        )
        surface = st.toggle("MANO surface", value=False, key=f"mano_surface_{run.name}",
                            help="Reconstructs the selected method's surface from its exported MANO parameters. Playback uses cached meshes at 10 fps.")
        duration = metadata["frames"] / 30
        start_default = min(first_usable / 30, max(0., duration - .1))
        default_interval = (start_default, min(duration, start_default + 10.))
        interval = st.slider("Playback range", 0., duration, default_interval,
                             step=1 / 30, format="%.2f s", key=f"stage_range_{run.name}")
        start = min(metadata["frames"] - 1, round(interval[0] * 30))
        stop = min(metadata["frames"], max(start + 1, round(interval[1] * 30)))
        video_method = st.selectbox("2D video layer", stage_methods, format_func=LABELS.get)
        token = projection_key(run, [video_method], show_reference, start, stop, (0, 1),
                               show_hand_crop_inset)
        identity = f"{run}:{token}"
        auto_render = st.session_state.pop(f"stage_autorender_{run.name}", False)
        render_clicked = st.button("Prepare synchronized video", type="primary", key=f"render_stage_{run.name}")
        if auto_render or render_clicked:
            try:
                with st.spinner("Rendering projected video"):
                    video_path = render_video(run, tracks, [video_method], show_reference,
                                              start, stop, sides=(0, 1),
                                              show_hand_crop_inset=show_hand_crop_inset)
                st.session_state[f"stage_video_{run.name}"] = (identity, str(video_path))
            except ERRORS as error:
                st.error(f"Projected video could not be rendered: {error}")
        rendered = st.session_state.get(f"stage_video_{run.name}")
        if rendered and rendered[0] == identity:
            sample_stride = 3 if surface else (1 if stop - start <= 300 else 3)
            local_indices = np.arange(0, stop - start, sample_stride)
            stage_tracks = {name: {key: value[start:stop] if isinstance(value, np.ndarray)
                                   and value.ndim and value.shape[0] == metadata["frames"] else value
                                   for key, value in tracks[name].items()}
                            for name in stage_methods}
            for track in stage_tracks.values():
                for key, value in track.items():
                    if isinstance(value, np.ndarray) and value.ndim and value.shape[0] == stop - start:
                        track[key] = value[local_indices]
            animation_reference = ({key: value[start:stop] if isinstance(value, np.ndarray)
                                    and value.ndim and value.shape[0] == metadata["frames"] else value
                                    for key, value in active_reference.items()}
                                   if active_reference is not None else None)
            if animation_reference is not None:
                for key, value in animation_reference.items():
                    if isinstance(value, np.ndarray) and value.ndim and value.shape[0] == stop - start:
                        animation_reference[key] = value[local_indices]
            timestamps = next(iter(stage_tracks.values()))["timestamps"]
            right_figure, right_updates = wrist_pinned_figure(
                stage_tracks, 0, 1, animation_reference, show_vectors=show_vectors)
            left_figure, left_updates = wrist_pinned_figure(
                stage_tracks, 0, 0, animation_reference, show_vectors=show_vectors)
            space_figure, space_updates = both_hands_camera_figure(
                stage_tracks, 0, animation_reference)
            if surface:
                mesh_method = stage_methods[-1]
                mesh_track = stage_tracks[mesh_method]
                if not {"mano_rotations", "betas"}.issubset(mesh_track):
                    st.info("This stage has no exported MANO parameters. Showing joint links; select Structured Initialiser or a learned stage for the surface.")
                else:
                    try:
                        with st.spinner("Preparing MANO surfaces"):
                            vertices, faces = load_mesh(mesh_track)
                        for figure, updates, sides, pinned in (
                                (right_figure, right_updates, (1,), True),
                                (left_figure, left_updates, (0,), True),
                                (space_figure, space_updates, (0, 1), False)):
                            add_mesh(figure, updates, vertices, faces, mesh_track,
                                     mesh_method, sides, pinned)
                        st.caption("MANO surface · 778 vertices per hand · 10 fps preview; video and trajectory exports retain their original frame rate.")
                    except ERRORS as error:
                        st.warning(f"MANO surface unavailable; showing joint links. {error}")
            diagnostic_tracks = {name: tracks[name] for name in
                                 ("raw", "structured_init", "const_rot_control", "orientation_refined", "refined")
                                 if name in tracks}
            diagnostic_tracks = {
                name: {key: value[start:stop] if isinstance(value, np.ndarray) and value.ndim
                       and value.shape[0] == metadata["frames"] else value
                       for key, value in track.items()}
                for name, track in diagnostic_tracks.items()
            }
            for track in diagnostic_tracks.values():
                for key, value in track.items():
                    if isinstance(value, np.ndarray) and value.ndim and value.shape[0] == stop - start:
                        track[key] = value[local_indices]
            right_angle, right_speed = diagnostic_figures(
                diagnostic_tracks, timestamps, 1, animation_reference)
            left_angle, left_speed = diagnostic_figures(
                diagnostic_tracks, timestamps, 0, animation_reference)
            detected = tracks["raw"].get(
                "available", tracks["raw"]["valid"])[start:stop][local_indices]
            final_method = "refined" if "refined" in stage_tracks else stage_methods[-1]
            final_track = stage_tracks[final_method]
            supported = np.asarray(final_track["valid"], bool)
            bridged = np.asarray(
                final_track.get("reconstructed", np.zeros_like(final_track["valid"])), bool)
            unsupported = ~supported
            external = None
            if active_reference is not None:
                evidence = []
                for value_key, known_key in (("object_occlusion", "object_occlusion_known"),
                                             ("hand_occlusion", "hand_occlusion_known")):
                    if value_key in active_reference:
                        mask = np.asarray(active_reference[value_key], bool)
                        known = np.asarray(
                            active_reference.get(known_key, np.ones_like(mask)), bool)
                        evidence.append(np.any(mask & known, axis=tuple(range(2, mask.ndim)))
                                        if mask.ndim > 2 else mask & known)
                if evidence:
                    external = np.logical_or.reduce(evidence)
                elif "physical_occlusion" in active_reference:
                    external = np.asarray(active_reference["physical_occlusion"], bool)
                    if external.ndim > 2:
                        external = np.any(external, axis=tuple(range(2, external.ndim)))
            components.html(disentangled_stage_html(
                Path(rendered[1]).read_bytes(), right_figure, left_figure, space_figure,
                right_updates, left_updates, space_updates,
                right_angle, left_angle, right_speed, left_speed,
                timestamps, detected, bridged, unsupported,
                external[start:stop][local_indices] if external is not None else None,
                0), height=1600, scrolling=True)
            if not metadata.get("camera_calibrated"):
                fov = metadata.get("assumed_horizontal_fov_degrees", 60.)
                st.caption(f"Approximate {fov:g}° FOV. Wrist-relative vectors are available for motion inspection; absolute camera depth is approximate.")
            policy_path = Path(metadata["policy"]) if metadata.get("policy") else None
            guard_active = False
            if policy_path and policy_path.is_file():
                policy = json.loads(policy_path.read_text())
                guard_active = bool(policy.get("stages", {}).get("wrist", {}).get("initialization_selected"))
            if level == 3 and guard_active:
                st.warning("Validation Guard Active: Retained Layer 1 Wrist")
            st.caption("The video, both wrist-pinned pose views, the two-hand camera-space view, and diagnostic plots share one playhead.")
            if sample_stride > 1:
                st.caption("Long ranges sample the visualization at 10 frames/s for browser responsiveness; the exported trajectory and source video remain full-rate.")
        else:
            st.info("Choose a pipeline layer and prepare the projected video to load the synchronized visual stage.")
    stage()

def show_export(run, metadata, tracks, selected):
    st.write("Offline camera-space trajectories · metres · preserve unsupported NaN intervals.")
    chosen = st.multiselect("Bundle methods", selected, default=selected, format_func=LABELS.get,
                            key=f"export_{run.name}")
    if not chosen:
        st.info("Choose at least one method to prepare an export.")
        return
    method = st.selectbox("Trajectory method", chosen, format_func=LABELS.get,
                          key=f"export_method_{run.name}")
    side = st.radio("Bout hand", [0, 1], horizontal=True,
                    format_func={0: "Left", 1: "Right"}.get, key=f"bout_side_{run.name}")
    track = tracks[method]
    valid = np.asarray(track["valid"][:, side], bool)
    reconstructed = np.asarray(track.get("reconstructed", np.zeros_like(track["valid"]))[:, side], bool)
    edges = np.diff(np.r_[False, valid, False].astype(int))
    intervals = [(int(a), int(b - 1)) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]
    timestamps = np.asarray(track["timestamps"], float)
    bouts = [{"Bout": i + 1, "Start": a, "End": b,
              "Start (s)": timestamps[a], "End (s)": timestamps[b],
              "Frames": b - a + 1, "Bridged": int(reconstructed[a:b + 1].sum())}
             for i, (a, b) in enumerate(intervals)]
    st.caption(f"Preview: joints_camera {track['joints_camera'].shape} · timestamps {track['timestamps'].shape} · valid {track['valid'].shape}")
    if not bouts:
        st.info("This hand has no supported bouts to hand off.")
        return
    st.dataframe(bouts, hide_index=True, width="stretch")
    labels = [f"Bout {row['Bout']} · {row['Start (s)']:.2f}–{row['End (s)']:.2f} s · {row['Frames']} frames · {row['Bridged']} bridged"
              for row in bouts]
    selected_bout = st.selectbox("Select a contiguous motion bout", range(len(bouts)),
                                 format_func=lambda i: labels[i], key=f"selected_bout_{run.name}")
    bout = bouts[selected_bout]
    start_frame, end_frame = bout["Start"], bout["End"] + 1
    st.button("Inspect this bout in the visual studio", key=f"inspect_bout_{run.name}",
              on_click=_jump_to_bout, args=(run.name, start_frame, end_frame,
                                            metadata["frames"],))
    payload = {}
    for name, value in track.items():
        if isinstance(value, np.ndarray) and value.ndim and value.shape[0] == metadata["frames"]:
            payload[name] = value[start_frame:end_frame]
        else:
            payload[name] = value
    archive = io.BytesIO()
    np.savez_compressed(archive, **payload)
    filename = f"{method}_bout_{selected_bout + 1:02d}_{start_frame:05d}-{end_frame - 1:05d}.npz"
    st.download_button("Download selected bout · trajectory NPZ", archive.getvalue(),
                       file_name=filename, mime="application/octet-stream")
    snippet = f"""import numpy as np

with np.load(\"{filename}\", allow_pickle=False) as trajectory:
    joints = trajectory[\"joints_camera\"]  # (frames, 2, 21, 3), metres
    timestamps = trajectory[\"timestamps\"]
    valid = trajectory[\"valid\"]
    reconstructed = trajectory[\"reconstructed\"]
    # Keep NaN gaps; process each contiguous valid interval independently.
"""
    st.code(snippet, language="python")


def _jump_to_bout(run_name, start_frame, end_frame, total_frames):
    st.session_state[f"result_view_{run_name}"] = "Visual disentanglement"
    st.session_state[f"stage_range_{run_name}"] = (start_frame / 30,
                                                    min(total_frames, end_frame) / 30)
    st.session_state[f"stage_autorender_{run_name}"] = True


def main():
    st.set_page_config(page_title="Hand Motion Studio", page_icon="✋", layout="wide")
    st.title("Hand Motion Studio")
    st.caption("Research evidence and hand-motion demonstration · offline camera-space trajectories")
    mode = st.segmented_control("Workspace", ["Benchmark Explorer", "Demonstration Studio"],
                                default="Benchmark Explorer", key="workspace_mode")
    if mode == "Benchmark Explorer":
        st.subheader("ARCTIC held-out validation")
        st.caption("Pinned stories open representative cases; every recording is routed through its unique held-out fold.")
        presets = st.columns(3)
        options = [
            ("Orientation Correction · s06", "s06/notebook_grab_01"),
            ("Heavy Occlusion · s06", "s06/box_use_04"),
            ("Fold 3 Wrist Guard · s07", "s07/mixer_use_01"),
        ]
        evidence = [
            "Strongest s06 orientation case: 13.3° → 8.1° root error; fixed-rotation control is 10.8°.",
            "Highest held-out occlusion rate: 810 occluded side-frames plus 46 bridged frames in gaps ≤10.",
            "Fold 3 selected the wrist initializer guard; this clip's refined wrist speed ratio is 0.935× GT.",
        ]
        for col, (label, value), note in zip(presets, options, evidence):
            if col.button(label, use_container_width=True):
                st.session_state["benchmark_recording"] = value
                st.session_state["benchmark_autoload"] = True
            col.caption(note)
        run = dataset_input()
    else:
        footage_tab, calibration_tab = st.tabs(["Custom footage", "Calibrate camera"])
        with footage_tab:
            run = footage_input()
        with calibration_tab:
            render_calibration()
    if run:
        show_result(run)


if __name__ == "__main__":
    main()
