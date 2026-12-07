"""Dataset and recorded-footage demo. Run with python -m streamlit run demo/app.py."""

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
from views import metric_plot, pose_sequence_html, pose_sequence_plot, trajectory_plot

from hand_motion._core.demo.camera_track import convention_check, load_camera_track
from hand_motion._core.demo.demonstration import (
    LABELS,
    METHODS,
    METRICS,
    attach_reference,
    compare_metrics,
    draw_projection,
    load_run,
    prepare_dataset,
    read_frame,
    render_video,
    rgb_color,
)
from hand_motion._core.demo.state import DESCRIPTIONS, footage_signature, projection_key
from hand_motion._core.demo.video import process_video

ERRORS = (ValueError, TypeError, RuntimeError, OSError, KeyError, subprocess.SubprocessError, cv2.error)


def dataset_input():
    files = sorted(Path("work/seqs").glob("s*/*.npz"))
    if not files:
        st.sidebar.info("No dataset recordings found in work/seqs.")
        return None
    subjects = sorted({p.parent.name for p in files})
    with st.sidebar:
        subject = st.selectbox("Subject", subjects, index=subjects.index("s06") if "s06" in subjects else 0)
        recordings = [p for p in files if p.parent.name == subject]
        path = st.selectbox("Recording", recordings, format_func=lambda p: p.stem)
        st.caption("Uses this subject's held-out fold model and full recording. "
                   "RGB frames and ground truth come from the paired dataset.")
        load = st.button("Load dataset recording", type="primary")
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
    with st.sidebar:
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
    metadata, tracks, reference = load_run(run)
    world_available = bool(metadata.get("camera_pose_available") and "joints_world" in next(iter(tracks.values())))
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
    available = [m for m in METHODS if m in tracks]
    key = f"methods_{run.name}"
    if key not in st.session_state:
        st.session_state[key] = [m for m in ("raw", "stabilized", "refined") if m in available]
    with st.sidebar:
        st.subheader("Comparison methods")
        all_button, core_button = st.columns(2)
        if all_button.button("All methods"):
            st.session_state[key] = available
        if core_button.button("Core methods"):
            st.session_state[key] = [m for m in ("raw", "stabilized", "refined") if m in available]
        selected = st.multiselect("Visible methods", available, format_func=LABELS.get, key=key)
        hand = st.radio("Hands", ["Both", "Left", "Right"], horizontal=True)
        show_gt = st.checkbox("Show ground truth", value=reference is not None, disabled=reference is None,
                              key=f"gt_{run.name}_{reference is not None}")
        coordinate_frame = st.radio("Frame", ["Camera", "World"], horizontal=True,
                                    disabled=not world_available, key=f"frame_mode_{run.name}")
    if not selected:
        st.info("Select at least one comparison method.")
        return
    sides = (0, 1) if hand == "Both" else (0,) if hand == "Left" else (1,)
    visible = {m: tracks[m] for m in selected}
    visible_gt = reference if show_gt else None
    if world_available and coordinate_frame == "World":
        visible = {m: {**tracks[m], "joints_camera": tracks[m]["joints_world"]} for m in selected}
        if visible_gt is not None:
            pose = next(iter(tracks.values()))["camera_to_world"]
            reference_joints = visible_gt["joints_camera"]
            world_reference = np.full_like(reference_joints, np.nan, dtype=float)
            pose_valid = np.isfinite(pose).all((1, 2))
            for side in range(2):
                world_reference[pose_valid, side] = (
                    np.einsum("nij,nkj->nki", pose[pose_valid, :3, :3],
                              reference_joints[pose_valid, side])
                    + pose[pose_valid, None, :3, 3]
                )
            visible_gt = {**visible_gt, "joints_camera": world_reference}
        st.caption("World frame uses the phone's own tracking. Its accuracy is not verified.")
    inspect, trajectory, metrics, study, downloads = st.tabs(
        ["Video & 3D", "Trajectories", "Clip metrics", "Study results", "Export"])
    with inspect:
        st.write("**Projected-video playback**")
        method = st.selectbox("Video method", selected, index=len(selected) - 1, format_func=LABELS.get)
        comparison = st.selectbox("Compare video with", [None, *[m for m in selected if m != method]],
                                  index=1 if len(selected) > 1 else 0,
                                  format_func=lambda m: LABELS.get(m, "Single panel"))
        duration = metadata["frames"] / 30
        start_seconds = min(round(first_usable / 30, 1), duration)
        seconds = st.slider("Video range (seconds)", 0., duration,
                            (start_seconds, min(duration, start_seconds + 10)), step=.1, format="%.1f s")
        interval = (min(metadata["frames"], round(seconds[0] * 30)),
                    min(metadata["frames"], round(seconds[1] * 30)))
        video_methods = [comparison, method] if comparison else [method]
        identity = f"{run}:{projection_key(run, video_methods, show_gt, *interval, sides)}"
        if st.button("Render projected video", type="primary", disabled=interval[0] == interval[1]):
            bar = st.progress(0., "Rendering projected video")
            try:
                video = render_video(run, tracks, video_methods, show_gt, *interval,
                                     progress=lambda f, text: bar.progress(f, text), sides=sides)
                st.session_state["projection_video"] = (identity, str(video))
            except ERRORS as error:
                st.error(f"Video rendering failed. {error}")
            finally:
                bar.empty()
        rendered = st.session_state.get("projection_video")
        if rendered and rendered[0] == identity:
            st.video(rendered[1])
            st.download_button("Download projected video", Path(rendered[1]).read_bytes(),
                               file_name="joint_projection.mp4", mime="video/mp4")
        elif rendered:
            st.caption("The video settings or reference changed. Render again to update playback.")
        st.caption("Comparison panels share the same video timeline. Ground truth is pink when enabled.")
        st.write("**Frame inspection · independent of video playback**")
        frame = st.slider("2D inspection frame", 0, metadata["frames"] - 1, first_usable,
                          key=f"frame_{run.name}")
        st.caption(f"Inspection time · {tracks['raw']['timestamps'][frame]:.2f} s")
        try:
            image = read_frame(run, metadata, frame)
            anchor_to_boxes = not metadata.get("camera_calibrated", False)
            for column, name in zip(st.columns(2 if comparison else 1),
                                    [comparison, method] if comparison else [method]):
                panel = image
                boxes = (tracks[name]["detection_boxes"][frame, list(sides)]
                         if "detection_boxes" in tracks[name] else None)
                if visible_gt is not None:
                    panel = draw_projection(
                        panel, visible_gt["joints_camera"][frame, list(sides)],
                        np.asarray(metadata["K"]), rgb_color("gt"), boxes,
                        anchor_to_boxes,
                    )
                panel = draw_projection(
                    panel, tracks[name]["joints_camera"][frame, list(sides)],
                    np.asarray(metadata["K"]), rgb_color(name), boxes, anchor_to_boxes,
                )
                column.image(panel, caption=LABELS[name], width="stretch")
        except ERRORS as error:
            st.info(str(error))
        relative = st.checkbox("Centre each hand on its wrist", value=False)
        if not any(np.isfinite(t["joints_camera"][frame, list(sides)]).all((1, 2)).any()
                   for t in visible.values()):
            st.info("None of the selected methods has a complete hand output at this frame. "
                    "Move the inspection slider or choose a different hand.")
        figure, sequence_frames, sequence_times, sequence_initial = pose_sequence_plot(
            visible, sides, relative, visible_gt, first_usable,
            world=world_available and coordinate_frame == "World",
        )
        components.html(
            pose_sequence_html(figure, sequence_frames, sequence_times, sequence_initial),
            height=560, scrolling=False,
        )
        st.caption("Use the 3D time slider or Play/Pause to inspect the full sequence. "
                   "Drag to rotate, scroll to zoom, click a legend entry to toggle a method. "
                   "Left hands use diamond markers; right hands use circles. The 2D frame slider "
                   "and projected-video playback are independent.")
    with trajectory:
        side = st.selectbox("Trajectory hand", list(sides), format_func={0: "Left", 1: "Right"}.get)
        st.plotly_chart(trajectory_plot(visible, side, visible_gt, world=world_available and coordinate_frame == "World"), width="stretch")
        st.caption("Gaps indicate unsupported frames. A smoother curve alone does not establish improved accuracy.")
    with metrics:
        show_metrics(tracks, reference, selected, sides, metadata.get("mode") == "dataset")
    with study:
        show_study(selected)
    with downloads:
        st.write("Full trajectories contain both hands, timestamps and validity masks in camera-space metres.")
        for name in selected:
            st.download_button(f"Download {LABELS[name]}", Path(metadata["exports"][name]).read_bytes(),
                               file_name=f"{name}_trajectory.npz", mime="application/octet-stream")
        st.download_button("Download run details", (run / "run.json").read_bytes(),
                           file_name="run.json", mime="application/json")
        st.caption(f"Local output folder · {run}")


def main():
    st.set_page_config(page_title="Hand Motion Studio", page_icon="✋", layout="wide")
    st.title("Hand Motion Studio")
    st.write("Compare the refinement ladder on your dataset or your own recorded footage.")
    page = st.sidebar.radio("Workflow", ["Dataset demonstration", "Your footage", "Calibrate camera"])
    if page == "Calibrate camera":
        render_calibration()
        return
    run = dataset_input() if page == "Dataset demonstration" else footage_input()
    if run:
        show_result(run)


if __name__ == "__main__":
    main()
