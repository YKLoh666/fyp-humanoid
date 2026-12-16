"""Optional browser-camera workflow; camera images stay in the current session."""

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from hand_motion._core.demo.calibration import (
    MAX_VIEWS,
    MIN_VIEWS,
    calibrate_camera,
    checkerboard_svg,
    detect_board,
    is_duplicate,
)

camera_capture = components.declare_component(
    "calibration_camera", path=str(Path(__file__).parent / "camera_component"))


def render_calibration():
    st.subheader("Calibrate your camera")
    st.write("Print the checkerboard, capture varied views, then save a camera profile.")
    with st.expander("1 · Prepare the board and camera", expanded=True):
        st.write("Print the board on flat paper at 100% scale, with a white border. "
                 "Attach it to a rigid flat surface. Use the same camera, lens, zoom and crop "
                 "that you will use for the hand recording.")
        a, b, c = st.columns(3)
        columns = a.number_input("Inner corner columns", 4, 12, 9)
        rows = b.number_input("Inner corner rows", 3, 9, 6)
        square = c.number_input("Square side (mm)", 5., 50., 25.)
        st.caption(f"{columns} × {rows} inner corners means {columns + 1} × {rows + 1} squares. "
                   "Check the printed square size with a ruler. Large boards may need larger paper.")
        st.download_button("Download printable checkerboard", checkerboard_svg(columns, rows, square),
                           file_name="checkerboard.svg", mime="image/svg+xml")
        st.caption("Configure your phone as a webcam first, then choose it under Camera source. "
                   "The browser must be on localhost or HTTPS. A phone camera's separate photo "
                   "or video app may use a different crop from its webcam stream.")
    settings = (columns, rows, square)
    if st.session_state.get("board_settings") != settings:
        st.session_state["board_settings"] = settings
        st.session_state["board_views"] = []
        st.session_state.pop("board_fit", None)
        st.session_state.pop("board_source", None)
    samples = st.session_state["board_views"]
    st.write("**2 · Collect board views**")
    st.caption("Show the whole board. Move it left, right, up and down; tilt it in both "
               "directions and vary its distance. Keep each capture sharp.")
    capture = camera_capture(key="board_camera", default=None)
    if capture and capture.get("id") != st.session_state.get("board_last_capture"):
        st.session_state["board_last_capture"] = capture["id"]
        try:
            encoded = capture["image"].split(",", 1)[1]
            image = cv2.imdecode(np.frombuffer(base64.b64decode(encoded, validate=True), np.uint8),
                                 cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("The browser capture could not be decoded")
            size = (image.shape[1], image.shape[0])
            source = (capture["device"], *size)
            previous_source = st.session_state.get("board_source")
            if samples and previous_source != source:
                raise ValueError("Camera or resolution changed. Clear the views and start again.")
            if len(samples) >= MAX_VIEWS:
                raise ValueError(f"Already collected {MAX_VIEWS} views. Calculate the profile or remove a view.")
            corners, preview = detect_board(image, columns, rows)
            if is_duplicate(corners, [s["corners"] for s in samples], size):
                raise ValueError("This view is too similar. Move or tilt the board more.")
            samples.append({"corners": corners, "preview": preview})
            st.session_state["board_source"] = source
            st.session_state["board_camera_name"] = capture.get("camera", "My camera")
            st.session_state.pop("board_fit", None)
            st.session_state["board_feedback"] = (True, f"View {len(samples)} accepted.")
        except (ValueError, KeyError, IndexError, cv2.error) as error:
            st.session_state["board_feedback"] = (False, str(error))
    feedback = st.session_state.get("board_feedback")
    if feedback:
        (st.success if feedback[0] else st.info)(feedback[1])
    st.progress(min(len(samples) / MIN_VIEWS, 1.),
                f"{len(samples)} accepted views · collect at least {MIN_VIEWS}")
    if samples and st.session_state.get("board_source"):
        width, height = st.session_state["board_source"][1:]
        centres = np.asarray([np.asarray(s["corners"]).reshape(-1, 2).mean(axis=0)
                              for s in samples]) / [width, height]
        occupied = {(min(2, int(y * 3)), min(2, int(x * 3))) for x, y in centres}
        st.write("**Spatial coverage · move the board toward unfilled cells**")
        for row, y in enumerate((0, 1, 2)):
            grid = st.columns(3)
            for col, x in enumerate((0, 1, 2)):
                cell = grid[col]
                cell.markdown(("🟩" if (y, x) in occupied else "⬜") +
                              f"  {'Top' if y == 0 else 'Centre' if y == 1 else 'Bottom'} · "
                              f"{'Left' if x == 0 else 'Centre' if x == 1 else 'Right'}")
        st.caption(f"{len(occupied)}/9 image regions represented. Include tilted views in both directions as well as varied board distances.")
    if samples:
        st.image(samples[-1]["preview"], caption="Last accepted view · detected corners", width=360)
        remove, clear = st.columns(2)
        if remove.button("Remove last view"):
            samples.pop()
            st.session_state.pop("board_fit", None)
            st.session_state.pop("board_feedback", None)
            st.rerun()
        if clear.button("Clear views"):
            st.session_state["board_views"] = []
            st.session_state.pop("board_source", None)
            st.session_state.pop("board_fit", None)
            st.session_state.pop("board_feedback", None)
            st.rerun()
    st.write("**3 · Calculate and save**")
    name = st.text_input("Profile name", value="My camera", key="camera_profile_name")
    if st.button("Calculate camera profile", disabled=len(samples) < MIN_VIEWS, type="primary"):
        try:
            with st.spinner("Fitting camera parameters"):
                profile = calibrate_camera(
                    [s["corners"] for s in samples], st.session_state["board_source"][1:],
                    columns, rows, square, name)
            profile["camera_source"] = st.session_state.get("board_camera_name", "")
            st.session_state["board_fit"] = profile
        except (ValueError, cv2.error) as error:
            st.error(str(error))
    profile = st.session_state.get("board_fit")
    if profile:
        fit = profile["calibration"]
        error = fit["rms_pixels"]
        st.metric("Reprojection fit error", f"{error:.2f} pixels",
                  "Usable" if error < 1 else "Review" if error <= 3 else "Rejected",
                  border=True)
        st.caption("This measures how closely the fitted camera reprojects the board corners. "
                   "It does not measure hand-tracking or depth accuracy.")
        if fit["status"] == "review":
            st.warning("Fit error is above 1 pixel. Check for blur, a bent board or weak view "
                       "diversity before using this profile.")
        st.download_button("Download camera profile", json.dumps(profile, indent=2),
                           file_name="camera_profile.json", mime="application/json")
        if st.button("Use this profile for recordings"):
            st.session_state["active_camera_profile"] = profile
            st.success("Profile selected. Switch to Your footage to use it.")
        with st.expander("Inspect view errors"):
            st.dataframe({"View": list(range(1, len(samples) + 1)),
                          "Fit RMS (pixels)": fit["per_view_rms_pixels"]}, hide_index=True)
