# Hand motion library

`hand_motion` is the runtime interface for turning RGB video into a hand-joint sequence. It is intended to be called by Python applications that need camera-relative hand-motion sequences. Dataset construction, model training, tuning, and research evaluation remain in `hand_motion._core` and are not part of this interface.

## Basic use

```python
from hand_motion import HandMotionEstimator

sequence = HandMotionEstimator().estimate(
    "input.mp4",
    intrinsics=[
        [900.0, 0.0, 640.0],
        [0.0, 900.0, 360.0],
        [0.0, 0.0, 1.0],
    ],
)

application.inspect_hand_motion(sequence.joints_camera)
```

With no settings, the estimator uses WiLoR-mini, the local frozen `refined` model under `work/study/`, a 0.5 hand-detection confidence threshold, a 10-second clip limit, 30 Hz processing, and a 960-pixel maximum image dimension. If intrinsics are omitted, it uses a 60-degree horizontal field-of-view assumption. For real camera input, pass measured intrinsics or a supported camera profile.

The result contains `(frames, left/right, 21 joints, xyz)` camera-relative joint positions in metres, plus timestamps, confidence, detection availability, and validity masks. Joint order is OpenPose-21: wrist followed by thumb, index, middle, ring, and little finger. `sequence.wrist_camera` returns the wrist track. Call `sequence.save("hand_sequence.npz")` to save a pickle-free file for another stage.

## Retrieve a precomputed ARCTIC sequence

When the ARCTIC WiLoR prediction dataset has already been built, retrieve a recording
without opening its RGB frames or running WiLoR again. Configure refinement as for video
input; the API writes the result to disk and returns its path, so the full trajectory
does not have to remain in memory:

```python
from hand_motion import (
    EstimatorSettings,
    HandMotionEstimator,
    JointSequence,
    RefinementSettings,
)

estimator = HandMotionEstimator(
    EstimatorSettings(refinement=RefinementSettings(method="refined"))
)
path = estimator.retrieve_arctic(
    "s06",
    "espressomachine_use_01",
    output_dir="runs/arctic_sequences",
    # Optional. Defaults to $WORK_DIR/seqs (normally work/seqs).
    cache_dir="work/seqs",
)

# Load the arrays only when the application is ready to use them.
sequence = JointSequence.load(path)
application.inspect_hand_motion(sequence.joints_camera)
```

`retrieve_arctic(subject, sequence, *, output_dir, cache_dir=None)` reads the prepared
recording cache at `<cache_dir>/<subject>/<sequence>.npz`, applies the estimator's
configured method and model bundle, and writes
`<output_dir>/<method>/<subject>_<sequence>.npz`. The returned value is a `Path`;
`JointSequence.load(path)` gives the same typed result as video estimation. Set
`ARCTIC_ROOT`, `MANO_DIR`, and `WORK_DIR` when the dataset, MANO assets, or default cache
are outside the repository. The input must be a built paired ARCTIC recording cache
(normally `work/seqs`), not the lower-level WiLoR detection pickle files in `work/dets`.
Recordings absent from the prepared cache cannot be retrieved this way.

## Configure stages

Each stage has its own settings object. Omitted settings use the defaults above.

```python
from pathlib import Path

from hand_motion import (
    CameraSettings,
    DetectionSettings,
    EstimatorSettings,
    HandMotionEstimator,
    ModelBundle,
    MotionConfig,
    RefinementSettings,
    VideoSettings,
)

K = [
    [900.0, 0.0, 640.0],
    [0.0, 900.0, 360.0],
    [0.0, 0.0, 1.0],
]
settings = EstimatorSettings(
    camera=CameraSettings(horizontal_fov_degrees=72.0),
    video=VideoSettings(duration_seconds=20, target_fps=30, max_dimension=1280),
    detection=DetectionSettings(confidence_threshold=0.65, model_dtype="float16"),
    refinement=RefinementSettings(
        method="refined",
        model_bundle=ModelBundle(
            policy_path=Path("models/hand/policy.json"),
            parameters_path=Path("models/hand/parameters.json"),
        ),
        motion=MotionConfig(wrist_xy_smooth=10.0, wrist_depth_smooth=50.0),
    ),
)

estimator = HandMotionEstimator(settings)
sequence = estimator.estimate("input.mp4", intrinsics=K, output_dir="runs/session-1")
```

`CameraSettings` accepts a 3-by-3 intrinsic matrix, a supported OpenCV pinhole profile, or an assumed horizontal field of view. Supply intrinsics/profile per `estimate` call to handle different cameras with one estimator. Do not supply both.

`VideoSettings` controls clip duration, output frame rate, and image size. The current learned models require 30 Hz. `DetectionSettings` controls the confidence cutoff and default WiLoR numeric type. `RefinementSettings.method` chooses among the supported trajectory methods, including `raw`, `structured_init`, `orientation_refined`, `wrist_refined`, and `refined`. `const_rot_control` is a training-fitted research control and is not part of the video app's method selector. `motion` overrides the structured initializer settings. Learned methods require settings compatible with their frozen checkpoints; the pipeline reports an error if the requested motion settings do not match. The legacy method names `stabilized` and `calibrated` are accepted as aliases and normalized to the new names.

`ModelBundle` selects a different frozen refinement model and its matching tuning parameters. Both files must belong together: the policy manifest checks the parameter file and model hashes. If omitted, paths default to `work/study/models/policy.json` and `work/study/tuning/parameters.json`. Set `HAND_MOTION_MODEL_DIR` to change that default root. Methods that do not use learned refinement can run without a model bundle.

The optional `detector` argument to `HandMotionEstimator` lets an application supply its own pose detector. It can implement `infer_frame(rgb, confidence)` or be a callable with those arguments. It must return a list of detections in the WiLoR-compatible format (`box`, `conf`, `is_right`, `kp3d`, `cam`, `global_orient`, `hand_pose`, and `betas`). A different model with another output format needs a small adapter that converts its results to this representation.

## Output coordinates and persistence

Joint positions use camera axes: x right, y down, z forward. Intrinsics describe lens projection; they do not provide camera position or orientation in the world. If the camera moves, this output moves with it. Stable world-coordinate wrist motion requires per-frame camera poses from a separate tracking or SLAM system and a transform applied by the caller.

By default, intermediate video and prediction files are written to a temporary directory and removed after the `JointSequence` is loaded into memory. Set `output_dir` on `estimate` to keep the normalized clip, input predictions, and method exports for inspection. The returned sequence remains the same in either mode.

