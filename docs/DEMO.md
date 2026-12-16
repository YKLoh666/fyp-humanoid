# Recorded-footage demonstration

The Streamlit app compares the complete refinement ladder on ARCTIC recordings or your own footage. Dataset demonstrations use each subject's held-out cross-subject fold model. Your footage uses the deployment model in `work/study/models/`. It does not train a model. Demo outputs go into `work/demo/`, separately from research results.

## Start the app

Run from the repository root in the existing project environment.

```bash
uv pip install --python .venv/bin/python -r demo/requirements.txt
.venv/bin/python -m streamlit run demo/app.py --server.address 127.0.0.1
```

Open the local URL printed in the terminal, normally `http://localhost:8501`. Keep that terminal running. Press Ctrl+C to stop the app. This starts a local demonstration server. Publishing it online is a separate deployment task.

The existing environment must already contain WiLoR-mini and its weights, the project package, PyTorch and the licensed MANO model used for training. FFmpeg and ffprobe must be available on PATH. The saved policy verifies the original source files, model weights and selected parameters before inference. This adapter does not modify those files. The current manifest contains local absolute paths and is intended for this checkout. Moving to another machine requires a separately packaged deployment bundle with validated assets and paths.

## Demonstrate a dataset recording

Choose **Dataset demonstration**, select a subject and recording, and press **Load dataset recording**. The app reuses its frozen WiLoR predictions from `work/seqs/`, loads the original RGB frames and GT, and applies all eleven methods to the full sequence. It automatically selects the unique fold where this recording was held out, with that fold's saved settings and weights. It verifies the frozen manifests before processing. A loaded recording is reused within the current session; it does not rerun on every slider change.

The original canonical split labels remain attached to the paired files, while model selection follows the cross-subject fold assignments. The app does not change either split. Missing RGB frames prevent projected-video rendering, but the numerical exports and 3D inspection remain available.

## Record and process your own clip

Select **Your footage**.

1. Record one person with their hands visible, in good light, at 30 fps or higher. Start with 5–10 seconds. Include opening and closing the fingers, changing hand orientation and moving the wrist. A steady camera makes the wrist motion easier to interpret. Keep the camera's zoom and image stabilization settings consistent with any calibration.
2. Upload the clip. Select how many seconds to process, starting from the beginning, and set the minimum hand-detection confidence. Higher values reject more uncertain detections but may omit occluded hands. The app supports up to 60 seconds per run.
3. Optionally select a profile created with **Calibrate camera** or upload a camera profile as JSON. If unavailable, use an approximate horizontal field of view. The default 60 degrees is an assumption, not a measured property of your camera.
4. Select **Process recording**. WiLoR runs on each frame, then the structured initializer and the two learned correction stages process the complete clip. GPU acceleration is recommended. This is an offline method with future-frame context, not a live webcam method.
5. Use the shared comparison viewer described below to play joint projections, inspect 3D pose and compare the wrist/aperture trajectories.
6. Download the final trajectory archive for a downstream consumer. Also retain the original archive and run details for a reproducible comparison.

The app selects the highest-confidence left and right hand separately in each frame, above the selected detector threshold, as the dataset builder does. It does not track person identity or reject high-confidence temporal outliers. Use footage of one person to avoid switching between people. An undetected hand stays unsupported except for bounded interior interpolation permitted by the existing model.

## Methods, projected video and interactive 3D

The sidebar's **All methods** and **Core methods** buttons and individual **Visible methods** selector control the displayed methods. Every new run computes the video ladder once: original WiLoR, gap filling, Savitzky–Golay, One Euro, fixed hand shape, shape plus rotation smoothing, the structured MANO initializer, learned hand orientation, learned wrist movement and their combined refinement. The training-fitted `const_rot_control` is a research control and is not offered in the app. Method names and colours are consistent across views.

In **Video & 3D**, select a primary method and an optional comparison method, choose a range in seconds and press **Render projected video**. The H.264 video contains one or two synchronized panels with projected joints and timestamps. Ground truth appears in pink when available and enabled. The generated video can be played, scrubbed and downloaded. It is cached for the exact selection, interval, hand filter and reference version. Changing settings or replacing a reference hides stale playback and prompts a new render. Rendering another selection does not rerun WiLoR or model inference.

The synchronized viewer's **Show 2× hand-crop inset** option is off by default. When enabled, it adds a zoomed crop of the first visible hand in the upper-right of the projected video. Ground-truth fingertip comparison guides remain independent of this inset.

The animated 3D view has its time slider and Play/Pause controls together for the complete sequence. It samples playback at 10 Hz for responsive rendering; use the **2D inspection frame** slider to inspect any source frame. The 3D camera stays interactive during playback: drag to rotate, scroll to zoom and click legend entries to toggle methods. Wrist-relative centering is optional and starts disabled, retaining camera-space placement by default. Camera coordinates are displayed as right/depth/up for intuitive viewing; exported coordinates stay x right, y down, z forward. The 2D inspection slider is independent of the projected video's playback clock. Left and right hands use different joint markers. **Hands** filters video overlays, 3D views and clip metrics; trajectory exports retain both hands.

With measured camera intrinsics, 2D overlays use the calibrated pinhole projection. Without calibration, predicted 2D hand overlays are fitted to WiLoR's per-frame detected hand boxes to improve image alignment; this display adjustment does not calibrate the camera, and inferred 3D depth and placement remain approximate.

Expand **Show support timeline and motion diagnostics** for separate left/right support lanes. Green means detected, amber means gap-filled/reconstructed, and red means unsupported; purple hatching marks available external-occlusion annotations. Hover a segment for its time and state, or click it to seek. Orientation-error and wrist-speed plots are separated by hand. Orientation error requires an aligned independent root-rotation reference; wrist speed is frame-to-frame movement, not an accuracy score. Click a diagnostic curve to seek the shared playhead.

Gap support currently uses a fixed maximum of ten consecutive missing frames, bounded by detections; leading, trailing and longer gaps stay unsupported. A per-recording or adaptive threshold is possible, but it changes which predicted frames are considered valid and can conceal long occlusions or sharp motion. Treat it as an experimental setting that needs a clear cap, visible support masks, and evaluation against independent references before using it for quantitative comparisons.

**Trajectories** shows wrist x/y/z and thumb–index aperture. The aperture error metric additionally compares thumb distances to all four opposing fingertips, following the study evaluator.

**What does each method do?** explains the eleven variants and distinguishes baselines, intermediate stages, component comparisons and the final pipeline. If a selected hand has no complete prediction at the inspected frame, the viewer says so rather than silently showing an empty prediction.

## Metrics in both modes

**Clip metrics** uses the same `motion_metrics` implementation as the research evaluator. It reports wrist-relative joint-position error, aperture error, palm-relative fingertip error, camera-space wrist-position error, wrist-velocity error and wrist-acceleration error. Additional metrics include pose acceleration, fingertip position, bone length, depth and wrist-speed preservation. Each error names its units. Coverage remains available without GT.

The primary chart and compact table show the selected metric, with matched frame counts. Expand **All primary error metrics** for the complete table. Unavailable subsets, missing consecutive samples and intermediate methods without saved study aggregates have explicit explanations. Uploaded-footage results preserve the original filename. If you change the video, duration or active camera settings, the app identifies the displayed result as the previous saved result until you process the new inputs.

Comparisons use common output support across all computed methods, independently of which methods are currently visible. The default uses detected frames shared by every method. Filled gaps and all supported frames can be inspected separately; raw WiLoR has no gap comparison. Hands contribute equally, and dataset tracks require at least 50 original detections per hand, matching the study. Temporal derivatives keep the full original timeline and require consecutive valid samples. Own-footage references use whatever complete matching frames are available rather than the study's 50-detection eligibility cutoff. The metrics cover the full processed clip, not only the selected playback interval.

When dataset camera rotations are supplied, an additional world-oriented pose acceleration metric rotates wrist-relative vectors for evaluation only. It does not measure absolute world wrist translation or use GT rotations for prediction.

**Study results** displays the saved nine-subject, equal-subject, three-fold results from `work/cross_subject/summary.csv`. This is a separate aggregate from the current clip, and it is labeled accordingly. The saved study contains nine methods. Fixed-shape and shape-plus-rotation intermediates were not included in that aggregate and appear only in recomputed clip comparisons. The methodology retains the prior-subject-exposure and single-seed limitations.

### Optional reference for your footage

Under **Ground truth (optional)** upload an independently measured reference archive, either before processing or using **Attach reference to current result**. The latter does not rerun WiLoR. The reference must match the processed upright clip, its camera coordinate frame, its normalized 30 Hz timestamps and its selected duration exactly. No fitted rotation, translation, scale or temporal alignment is applied to manufacture agreement. Validate the physical alignment yourself; metadata and timestamp checks cannot prove that the reference is independent or accurate.

| Key | Required content |
| --- | --- |
| `joints_camera` | `T × 2 × 21 × 3`, left then right, OpenPose-21 joints in camera-space metres; missing hands may be NaN |
| `timestamps` | `T`, exactly `0, 1/30, 2/30, …` for the normalized processed clip |
| `meta` | Scalar JSON string declaring `unit: "metre"`, `coordinates: "camera"`, `joint_order: "openpose21"` |

An uploaded reference is copied to the run's `reference.npz`; clip metrics and GT overlays then become available. Without a reference, the app reports coverage and motion curves without accuracy errors. This reference is used for evaluation and display only, never model input or training.

## Camera calibration and timing

### Guided browser calibration

Select **Calibrate camera** in the sidebar. Download and print the checkerboard at 100% scale, check its square size with a ruler and mount it on a flat rigid surface. The default has 9 × 6 interior corners, which means 10 × 7 squares. Its 25 mm squares and border fit landscape A4 paper at actual size. Keep the white border visible.

Enable the browser camera and allow access. Use **Camera source** to choose a physical or virtual webcam. A phone must already be configured to appear as a webcam on the browser's computer. No phone-specific driver or network-camera URL is built into this app. The actual capture dimensions are displayed; the browser may choose a resolution close to the request.

Capture at least 12 distinct views, up to 40. Show the whole board, place it at different image locations, tilt it in both directions and vary its distance. The app draws detected corners and rejects missed, tiny and near-duplicate board views. Keep the same source and resolution throughout a collection. If they change, clear the views and start again.

Select **Calculate camera profile**. The fit checks spatial coverage, recovered parameter plausibility and board-tilt diversity. It displays the reprojection RMS and individual view errors. A fit above 1 pixel receives a review message; a fit above 3 pixels is rejected. These are demo heuristics, not a calibration standard or proof of depth accuracy. Repeat with sharper, more varied views if needed.

Download the JSON and/or select **Use this profile for recordings**, then switch back to **Your footage**. Captured checkerboard pictures and corner arrays stay in the Streamlit session; only a downloaded profile is saved by the browser. An active profile survives page navigation in that session. Save the JSON to reuse it after restarting the app.

Browser camera access requires a secure context: localhost or HTTPS. A plain HTTP LAN address opened on a phone generally will not provide camera access. Using a phone configured as a webcam in a desktop browser at localhost avoids that issue. The app does not configure HTTPS or expose itself to the network automatically. See [browser camera requirements](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia).

Calibrate the same image stream you plan to record. A phone's native video app can use a different lens, stabilization crop or zoom from its virtual-webcam driver, even at the same resolution. A matching aspect ratio alone does not establish compatibility. The app rejects profile/video aspect-ratio mismatches and rescales K for matching resolutions, but cannot detect every crop or lens change.

### Profile format and distortion correction

An optional calibration file has this structure. Replace the example values with your own calibration in pixels for the original, upright video image.

```json
{"K": [[1100, 0, 640], [0, 1100, 360], [0, 0, 1]]}
```

The guided profile additionally contains `image_size: [width, height]`, OpenCV `distortion` coefficients, a camera name, board specification and fit diagnostics. The app applies lens-distortion correction to the video before WiLoR inference and uses the corrected clip for overlays with the same K. A legacy K-only file assumes negligible or already-corrected distortion. The OpenCV pinhole fit estimates k1, k2, p1 and p2 while fixing k3 to zero; fisheye calibration is not supported. Electronic stabilization, variable zoom or changing crops may make a single K insufficient. The fit follows [OpenCV camera calibration](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html).

FFmpeg uses presentation timestamps to resample the clip to the model's 30 Hz and limits the longest image dimension to 960 pixels. Orientation metadata is applied before inference. Output timestamps start at zero on this normalized clip. Output frame indices identify its frames, rather than the original camera's frame numbers. Low-frame-rate inputs repeat frames when resampled and cannot recover missing motion detail. Prefer genuine 30 Hz or higher recordings for the demonstration.

Without calibration, finger configuration and the relative appearance of movement remain inspectable, but inferred camera-space depth and placement are approximate. Even calibrated monocular estimates retain model errors. The model does not recover camera movement relative to the world. For world or robot coordinates, supply a separate camera-to-world or camera-to-robot transform. A fixed camera keeps the output in a consistent camera frame without requiring a moving-camera tracker.

## What would live processing require?

The browser capture in the calibration workflow sends individual checkerboard pictures. Live hand refinement is not implemented by this change.

The TCN uses 15 future frames, which alone requires 0.5 seconds of look-ahead at 30 Hz. The structured initializer additionally estimates shape from the whole recording and smooths the full supported spans. The wrist stage subtracts its mean correction over each full span. Their future dependence exceeds the network's 15-frame context, so a 0.5-second buffer alone cannot reproduce offline outputs.

A possible demonstration extension is a rolling-window approximation. For example, keep a few seconds of recent frames, reserve 15 frames of look-ahead and emit earlier predictions with a visible delay. Shape would need an initial estimate that is frozen or updated gradually. Smoothing and wrist anchoring would be local to the window and could change at boundaries. This would need separate measurements of end-to-end latency, sustainable frame rate, boundary jumps and motion fidelity before being called a usable live method. This proposal has not been implemented or evaluated and does not inherit the offline accuracy numbers.

A strictly causal refiner would use only present and past inputs. It would require redesigned initialization, one-sided smoothing and causal model training/evaluation, making it a separate research extension.

If “online approximation” means automatically estimating intrinsics during ordinary hand footage, an assumed field of view already provides a rough fallback. Reliable board-free self-calibration needs additional assumptions or models. Monocular hand size, depth and focal length can compensate for each other; the current WiLoR/refiner does not independently identify a changing camera's true intrinsics. A short guided calibration is the practical option when physical wrist placement matters.

## Outputs and interpretation

Each own-footage run creates a new folder under `work/demo/` containing the normalized `clip.mp4`, `prediction_inputs.npz`, `run.json` and eleven method-specific trajectory folders. Dataset runs use `work/demo/dataset/` and reference the existing RGB frames rather than copying them. Their `reference.npz` contains GT and any evaluation camera rotations. Generated `projection_*.mp4` videos stay inside the corresponding run. Prediction inputs are a demo-specific cache of joints, confidence, MANO pose/shape, crop rotations, K and timestamps. They are not ARCTIC paired archives and are not input to the research evaluation CLI. An unsuccessful run may leave an incomplete folder for diagnosis.

The trajectory archives use the [handoff schema](TRAJECTORIES.md). Always use `valid` and `reconstructed` masks. Unsupported positions are NaN. Preserve time gaps when passing trajectories to a retargeter. Rotation and MANO fields accompany the structured and final exports.

The demonstration establishes that the saved pipeline can process footage without GT and produce usable-format trajectories. Accuracy claims require an independent matching reference. There are no position-error, acceleration-error or aperture-error scores without it. A visually smoother wrist can also reflect suppressed intended motion. Aperture and fingertip errors are motion-input proxies and do not measure physical grasp success.

Use a few predetermined clips that show both strengths and failures for the presentation. Show pose, aperture and wrist together, and keep the ARCTIC results as the quantitative evidence. Physical grasp success and retargeting quality require their own downstream evaluation.

To process a clip without Streamlit, use the same adapter directly.

```bash
.venv/bin/python -m hand_motion.cli video data/demo_clips/handover.mp4 --seconds 5
# With measured calibration
.venv/bin/python -m hand_motion.cli video my_clip.mp4 --seconds 10 --intrinsics camera.json
```

All generated demonstration data is isolated under `work/demo/`. Stop the app before deleting that folder if you no longer need its outputs. Existing paper results remain in `work/study/` and `work/cross_subject/`.


## Camera tracker (optional)

For footage mode, upload the phone camera-tracker JSON exported for the same clip. The JSON must include one constant set of pinhole intrinsics and camera poses. The tracker supplies the video intrinsics and enables additive world-frame arrays after refinement. A tracker cannot be combined with an uploaded or saved checkerboard camera profile. The advanced sync offset shifts tracker timestamps relative to video time; both clocks are otherwise assumed to start at zero.

The phone's pose convention is inferred from its map points and may vary across phone or app versions. Intrinsics are treated as distortion-free and constant. Cropping or video stabilisation can break alignment. World output inherits tracker drift and scale error and is unverified; it has an arbitrary origin and heading, with +Y up. Tracking loss produces NaN values without extrapolation. Camera-frame outputs and their metrics remain available.

### Optional MANO surface preview

In the synchronized 2×2 stage, enable **MANO surface** to replace the selected method's joint links with a shaded hand surface. The panel order stays video, right wrist-pinned hand, left wrist-pinned hand, and both hands in camera space. Research guides remain independently optional.

The surface uses exported `mano_rotations`, `betas` and `joints_camera`, plus the local `MANO_RIGHT.pkl` model. It mirrors the canonical model for the left hand and anchors each mesh to the exported wrist. Unsupported frames remain empty. Ground truth remains a skeleton reference; no surface is inferred from reference joints. Stages without MANO parameters retain joint links with an explanatory notice.

Meshes are decoded in batches and cached; browser scrubbing only updates vertex coordinates. Surface previews sample at 10 fps to limit browser payload and rendering cost, while source video and NPZ exports keep their original frame rate. Each hand has 778 vertices and 1,538 triangles, so surfaces cost more to transfer and render than skeletons. Disable **MANO surface** for lighter playback.
