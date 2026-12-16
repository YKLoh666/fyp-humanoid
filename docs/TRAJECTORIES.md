# Trajectory handoff

The refiner exports one compressed NumPy archive per recording and method. The hand axis is ordered left, right. Use the validity masks to decide which frames to send to a consumer and keep the timestamp gaps intact. A single recording can contain valid, interpolated and unsupported frames.

## Produce an export

```bash
.venv/bin/python -m hand_motion.cli refine \
  --sequences work/seqs/s06/box_grab_01.npz --split test \
  --methods refined --output work/study/refined
```

This writes `work/study/refined/refined/s06_box_grab_01.npz`. Omit the single-file `--sequences` argument and use `--split all` to export the paired corpus. `--sequence subject/recording` can select one recording inside a directory.

Refinement can read a compatible prediction archive with ground-truth and visibility fields removed. The supplied dataset-builder CLI creates ARCTIC pairs, and its archive loader expects the corresponding subject and frame metadata. For your own recorded footage, use the separate [video adapter and Streamlit demo](DEMO.md). That adapter constructs a GT-free recording directly and exports the same trajectory schema without assigning a video to an ARCTIC split.

## Prediction archive inputs

The structure below is the input to `refine`. It differs from the trajectory output. For the current adapter, the recording subject must belong to the configured split. Metadata contains `subject`, `seq` (or `sequence`), `split` and `ioi_offset`. Store it as a scalar JSON string in `meta`. Use `unit: "metre"`, `coordinate_system: "camera"` and retain the original crop rotation strength in `config.crop_alpha` if it differs from 1. The ARCTIC metadata on disk, when present, must agree with the stored offset.

| Key | Shape | Meaning |
| --- | --- | --- |
| `frame_indices`, `annotation_indices` | `T` each | Contiguous RGB IDs and their matching annotation IDs. The difference is the subject offset. |
| `K` | `3 × 3` | Intrinsic matrix in the cropped image coordinate system |
| `timestamps` | `T` | Optional timestamps. If absent, offsets from the first frame are divided by 30. |
| `{side}_pred_cam` | `T × 21 × 3` | WiLoR OpenPose-21 coordinates converted to the camera frame |
| `{side}_pred_conf` | `T` | Hand detection confidence |
| `{side}_pred_global_orient` | `T × 3` | WiLoR root axis-angle before camera crop correction |
| `{side}_pred_hand_pose` | `T × 15 × 3` | WiLoR finger joint axis-angles |
| `{side}_pred_betas` | `T × 10` | Predicted MANO shape |
| `{side}_pred_box` | `T × 4` | Detection box `[x1, y1, x2, y2]` used for crop-to-camera conversion |

Supply separate prediction fields for `left` and `right`. MANO methods require the rotation, shape and crop conversion inputs to reproduce the observed camera-relative joints. Missing detections may use NaN values. Paired archives add `{side}_gt_cam` for evaluation.

## Export schema

Let `T` count source frames. The product uses metres and camera axes with **x right, y down and z forward**. Wrist subtraction preserves camera orientation. Egocentric camera motion therefore remains relevant when using successive camera-facing coordinates. Demo footage processed with an optional camera tracker also includes phone-estimated world-frame arrays; other exports require a consumer-supplied transform.

| Array | Shape | Description |
| --- | --- | --- |
| `joints_camera` | `T × 2 × 21 × 3` | Refined camera-space OpenPose-21 joints |
| `joints_relative` | `T × 2 × 21 × 3` | The same joints with each hand's wrist subtracted |
| `wrist_camera` | `T × 2 × 3` | Camera-space wrist translation |
| `joints_raw_camera` | `T × 2 × 21 × 3` | Original estimator coordinates |
| `confidence` | `T × 2` | Input confidence for each hand |
| `available` | `T × 2` | An original detection exists, with finite joints and positive wrist depth |
| `valid` | `T × 2` | Refined output is supported |
| `reconstructed` | `T × 2` | Supported frame without a detection. This is bounded interpolation. |
| `frame_indices` | `T` | Source RGB IDs for ARCTIC; normalized clip frame IDs for demo videos |
| `timestamps` | `T` | Seconds along the recording at 30 Hz |
| `mano_rotations` | `T × 2 × 16 × 3 × 3` | Canonical-right MANO rotation matrices, with camera orientation folded into the root |
| `wrist_rotation_camera` | `T × 2 × 3 × 3` | Camera-space wrist rotation for the original handedness |
| `betas` | `T × 2 × 10` | Refined MANO shape coefficients |
| `meta` | scalar string | JSON including export schema, method, units, axes, joint order and motion settings |
| `joints_world`, `joints_raw_world` | `T × 2 × 21 × 3` | Optional tracker-world joints; demo footage only |
| `wrist_world` | `T × 2 × 3` | Optional tracker-world wrist position |
| `joints_relative_world` | `T × 2 × 21 × 3` | Optional wrist-relative joints rotated into tracker world axes |
| `wrist_rotation_world` | `T × 2 × 3 × 3` | Optional tracker-world wrist orientation |
| `camera_to_world` | `T × 4 × 4` | Optional camera pose in tracker world, OpenCV camera axes |
| `camera_valid`, `valid_world` | `T`, `T × 2` | Optional pose coverage and world-output validity |

Indices are wrist 0, thumb 1–4, index 5–8, middle 9–12, ring 13–16 and little finger 17–20. The fingertip indices are `4, 8, 12, 16, 20`. The last three numerical arrays containing MANO parameters are present for `shape`, `articulation`, `structured_init`, `const_rot_control`, `orientation_refined`, `wrist_refined` and `refined`. The other methods export joints and masks. Earlier exports use the same numeric layout and masks and may omit the schema, frame-rate, joint-order and axes metadata fields.

Unsupported refined joints, wrists and parameters are NaN. Raw coordinates and confidence retain their estimator values. Interior gaps of up to ten frames are eligible for interpolation. Leading, trailing and longer gaps remain unsupported. Never convert unsupported values into zero pose targets. For bimanual operations, intersect the two hand masks and split the result into contiguous spans.

## Read one hand trajectory

Run this with the project Python environment, passing the path to an export as the first argument. It constructs wrist-to-fingertip vectors for valid spans, which are suitable inputs to a consumer that uses those vectors. For an observed-only consumer, intersect `valid` with `available`.

```python
import json
import sys

import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as trajectory:
    metadata = json.loads(trajectory["meta"].item())
    side = metadata["hand_order"].index("right")
    valid = trajectory["valid"][:, side]
    joints = trajectory["joints_relative"][:, side]
    timestamps = trajectory["timestamps"]

tips = [4, 8, 12, 16, 20]
edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
for start, stop in edges.reshape(-1, 2):
    time = timestamps[start:stop]
    wrist_to_tip = joints[start:stop, tips] - joints[start:stop, :1]
    print(f"{time[0]:.3f}–{time[-1]:.3f} s, vector shape {wrist_to_tip.shape}")
```

## Downstream evaluation

When a target hand is available, choose one fixed solver, robot model and coordinate mapping before running comparisons. Apply the same solver to ground truth, raw WiLoR, the fixed-rotation control and the refined tracks on matching contiguous support. Use the robot trajectory generated from ground-truth human motion as the comparison reference. Useful outputs include attainable fingertip-vector error, robot-joint motion error and joint-limit saturation. An experiment with this setup measures the effect of the input on the solver. Physical grasp or contact success requires separate measurements.

Absolute depth still has a measurable bias in the current evaluation. Prefer local vectors for consumers concerned with finger configuration and explicitly validate camera-to-robot translation if the consumer uses it.
