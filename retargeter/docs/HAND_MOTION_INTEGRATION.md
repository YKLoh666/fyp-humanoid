# Plan: from a video of a person to the robot doing it (hand_motion + retargeter)

Status: plan, 2026-12-07. Nothing below is built yet.

- **hand_motion** is the `origin/refactored` branch ([docs/LIBRARY.md](https://github.com/YKLoh666/fyp-humanoid/blob/refactored/docs/LIBRARY.md)).
- **The retargeter pipeline** is the `retargeter` branch, in this folder.

## 1. What the finished prototype does

A user records a person doing a two-handed task with a bottle on a table. For example:

1. The right hand picks the bottle up, carries it and puts it down.
2. The left hand picks it up.

The prototype turns that video into the same task done by two Unitree Dex5 hands on H2 wrists, in MuJoCo physics.

### What the user gives

| Input | How | Required |
|---|---|---|
| Video | 5-60 s, one person, both hands visible, fixed camera (tripod), at least 30 fps | yes |
| Camera profile | once per camera: the checkerboard calibration in the hand_motion demo app (JSON) | recommended. Without it, a 60° field of view is assumed and depth is approximate. |
| Table | the same printed checkerboard lying flat on the table, visible in the first second | yes. It gives "up" and the table height. |
| Bottle | a known one (`ketchup`, `ycb_mustard_bottle`, `ycb_bleach_cleanser`, `ycb_windex_bottle`) or its shape and size, e.g. `oval:height=0.19,width=0.095,depth=0.058` | yes |

The user does not mark where the bottle is: it is fitted from the hand that first touches it.

### One command

```bash
python -m from_video clip.mp4 --camera my_phone.json \
    --bottle oval:height=0.19,width=0.095,depth=0.058 --output output/demos/clip01
```

`--hands hands.npz` takes a hand sequence that `hand_motion` already produced (for example on a GPU machine) and skips that step.

### What comes out (`output/demos/clip01/`)

| File | What it is |
|---|---|
| `hands_camera.npz` | `hand_motion`'s result |
| `hands_world.npz` | both hands in the table's world frame (z up, metres), gaps filled |
| `right/`, `left/` | the robot commands per frame: `q_ref_sequence.npy` (16 Dex5 joints), `q_wrist_ref_sequence.npy` (3 H2 wrist joints), `robot_base_pose.npy` |
| `bottle/` | the bottle's mesh |
| `object.npy` | the bottle's pose per frame, derived from the hands |
| `reference.json` | when each hand holds it, carries it and puts it down |
| `demos.json`, `chain_config.yaml` | the clip as a chain of one-hand windows (`python -m simulation.demos chain`) and the config that trains it |
| `preview.mp4` | the input video with the detected joints, next to the robot doing it in MuJoCo |
| `report.json` | coverage, retargeting fit, and the success rate in physics over 20 seeds (mass, friction, start error) |

### Four levels of result

1. **Replay** (minutes, no training). The robot repeats the person's motion. The pure replay usually drops the bottle at the first lift, because the retargeted grasp is 1-2 cm looser than the person's.
2. **Grip rule** (minutes). The same replay, with a squeeze when the fingers touch the bottle.
3. **The clip's own policies** (6-10 hours on a rented machine). The clip is cut into consecutive one-hand windows (`simulation.demos.chain_windows`): in each, one hand has the bottle and the other replays the person's. A window is a handover's receiving side, a pickup, a carry, a turn or a put-down. Each window is a skill of a chain (`rl/train_chain.py`), warm-started from the v2 policy of its hand. Each skill trains from the previous skills' end states, so the handovers are trained across. The chain is tested on the 16 test bottles against levels 1-2 (`rl/evaluate_chain.py --bottles test`).

A general policy was tried before level 3 and dropped (2026-12-07). The policies were trained on many people's recordings so that a new video would need no training (`configs/general_carry_sac.yaml`, `rl/train_general.py`). The v2 policies, which learned s01, carried 0% of the other 6 people's segments. They also carried 0% of s01's own segments with the video-estimated hands, where the wrist is a median 6.4 cm off. After 100k steps, the general policy still succeeded on 0% of the other people's segments, and its success on s01 fell from 74% to 10%. The code stays (`rl/train_general.py`, `rl/evaluate_general.py`, `rl/finetune_demo.py`) for future work.

**The skills the policies are to cover** (decided 2026-12-07):

| Skill | Stage | Data (ARCTIC ketchup, exact hands) |
|---|---|---|
| One hand picks the bottle up from the table, carries it and puts it down upright; or picks it up before the other hand joins | a clip's `carry` and `pickup` windows | 25 segments in the grab recordings |
| One hand holds the bottle while it is turned or tipped up to 180°, as when pouring | any window (its `tilt`) | 37 phases (10 grab, 27 use); most start right after a handover, with the bottle in the air |
| One hand passes the bottle to the other in the air | the boundary between two windows; the receiver's is a `receive` window | 48 handovers (13 grab, 35 use) |

Not covered: holding or carrying with both hands, putting down with both hands, opening the cap, squeezing. `chain_windows` refuses a clip with a two-hand hold (both hands over 40 frames) or a two-hand carry. Clips for the prototype should therefore show only one-hand handling and handovers.

ARCTIC clips (2026-12-07; `output/clips/`, estimated hands):

| Clip | Windows | Turn | Handovers |
|---|---|---|---|
| s10 grab_01 33-280 (test person) | right pickup, left receive (puts down), right carry | 61°, 75° | 1 |
| s07 grab_01 26-323 | right carry, left pickup, right receive | 74°, 103° | 1 |
| s05 grab_01 269-676 (test person) | left pickup, then 4 receives | 180°, 125° | 4 |

In the windows with the largest turns, the video estimate loses the hand most often. The 103°, 141° and 170° windows of s07, s04 and s01 have 1, 4 and 11 interpolated frames. A clip window may have up to 12 such frames (`--max-unreliable`).

Before the general policies, every policy learned one demonstration (ketchup_grab_01), and a new video needed its own training run of several hours. On ketchup_grab_01, the v2 chain reaches 59% of full skill 1-2 chains on 16 unseen test bottles.

## 2. The two halves today

### hand_motion (refactored branch)

`HandMotionEstimator().estimate(video, intrinsics=K)` returns a `JointSequence`:

- `joints_camera`, shaped (frames, 2, 21, 3):
  - hand order (left, right);
  - OpenPose-21 joints (wrist, then thumb, index, middle, ring and little finger);
  - metres, in camera axes (x right, y down, z forward).
- `valid`, `available`, `confidence`, `timestamps`, `frame_indices` and `meta`.

The defaults are:

- WiLoR-mini, followed by the frozen `refined` model;
- 30 Hz;
- 10 s clips (`VideoSettings.duration_seconds` raises this; the app allows 60 s).

`sequence.save(path)` writes these arrays to an npz file that loads without pickle. The library needs WiLoR-mini, PyTorch, MANO, ffmpeg and preferably a GPU, so it runs in its own environment.

### Our pipeline (`retargeter/`)

| Stage | Code | Needs | Gives |
|---|---|---|---|
| 1. Retarget | `retargeter/arctic_to_dex5.py` | `right_gt_world` and `left_gt_world`: (T, 21, 3), OpenPose-21, world frame with z up, metres, 30 fps, no missing frames | for each hand: `q_ref` (T, 16), `q_wrist_ref` (T, 3) and the Dex5 base pose. On ketchup_grab_01 the worst fingertip's median error is 4.5 mm (right) and 6.3 mm (left). |
| 2. Robot | `retargeter/dex5_hand.py`, `retargeter/h2_wrist.py` | URDFs in `assets/robots` | the Dex5-1P hands on H2 3-DoF wrists. The forearm is a free (mocap) body: no arm or body is simulated. |
| 3. Scene | `simulation/arctic_grab.py`, `arctic_object.py`, `bottles.py` | the bottle mesh, and its rest pose on the block | the MuJoCo scene. The ketchup's rest pose was fitted from the right hand at frames 41-45 (`arctic_ketchup.fit_rest_pose`). |
| 4. Reference | `simulation/arctic_reference.py` | the bottle's pose in every frame (ARCTIC `object.npy`) and the hands | labels for when the person holds, rests or carries the bottle; success means the robot's bottle follows the person's |
| 5. RL | `environment/arctic_sequence_env.py`, `rl/chain.py`, `rl/train_chain.py` | a chain config whose skill windows are picked by hand (31-96 right, 96-150 left) | residual SAC policies, one per skill, trained on Vast.ai |
| 6. Evaluation | `rl/evaluate_chain.py` | the trained chain | the chain against replay and grip rule. v2 on 16 test bottles: chain 59% (v1 47%), skill 1 70%, skill 2 84% of the episodes that reached it. |

The two halves already share a format on ARCTIC data. `data/ketchup_grab_01.npz` was made by hand_motion's ARCTIC builder (`meta`: subject s01, pipeline hash 84db2a2188). Besides the ground truth it holds:

- `*_pred_world`: raw WiLoR predictions in the world frame. The mean joint error is 50 mm (right) and 56 mm (left); they are valid in 86% and 85% of frames.
- `cam_R`, `cam_T` and `K`: the egocentric camera's pose for every frame (world to camera). `cam_to_world` from hand_motion's `geometry.py` reproduces `*_gt_world` from `*_gt_cam` to within 0.001 mm.

So for ARCTIC clips, the world frame is already solved. The gaps are the library's output format and the user's own footage.

## 3. The gap

| Our pipeline needs | hand_motion gives | Work |
|---|---|---|
| OpenPose-21 | OpenPose-21 | none |
| 30 fps | 30 Hz | none |
| world frame: z up, the table known | camera axes; they move if the camera moves | camera-to-world transform (B3) |
| a finite value in every frame | validity masks; gaps where a hand is hidden | gap filling and trimming (B4) |
| separate `right_*` and `left_*` arrays | `joints_camera[:, 0]` = left, `[:, 1]` = right | adapter (B2, B5) |
| the bottle's pose in every frame | none | bottle track from the hands (B7) |
| a bottle mesh | none | the user's choice or size (B6) |
| skill windows | none | automatic split (B9) |

## 4. What to build

| | What | Where | Done when |
|---|---|---|---|
| B1 | (done) Choose which keypoints the retargeter reads (`load_sequence(path, keys=...)`, CLI `--keypoints pred_world`); the default stays `gt_world` | `retargeter/arctic_to_dex5.py` | `*_pred_world` of ketchup_grab_01 retargets; the existing tests pass |
| B2 | Read a `JointSequence` npz (no pickle): split left and right, keep masks and timestamps, check the shapes | `from_video/hands.py` | a library-saved file loads; wrong shapes are refused with a clear message |
| B3 | World frame. (a, done: `cam_to_world`) Per-frame extrinsics: ARCTIC `cam_R`/`cam_T`, later SLAM. (b) A fixed camera: the checkerboard on the table, found with the demo's `detect_board` and placed with `cv2.solvePnP`; the board plane is the table top, z up | `from_video/world.py` | (a) reproduces `*_gt_world` from `*_gt_cam`; (b) on a test clip, a bottle standing on the table is at table height ±1 cm |
| B4 | (done: `fill_gaps`) Gaps: interpolate gaps of 5 frames or fewer, trim to the span where both hands are tracked, report coverage. Stop with a message when a hand is missing for longer during a grasp | `from_video/clean.py` | ketchup_grab_01's refined output passes; a clip with a long gap is refused |
| B5 | Write `hands_world.npz` (`right_world`, `left_world`, fps, source and method in `meta`), read with `--keypoints world` | `from_video/hands.py` | it retargets |
| B6 | The bottle: a known id from `assets/bottles/bottles.json`, or a family and size through `bottles.profile_bottle`, written to the output folder | `from_video/bottle.py` | the generated bottle's size matches what was asked; it stands upright in the scene |
| B7 | The bottle's track from the hands. Rest pose: `fit_rest_pose`, generalised to any bottle, any frames and the table height (the frames are found as the hand's still contact just before its first lift). In each frame: rigid in the gripping hand's palm frame from grasp onset (2 or more fingertips within 2.5 cm of the surface and the hand moving) until put down (base back at the table, hand opening), then upright on the table; at a handover it follows the hand that keeps gripping. Written as ARCTIC `object.npy` (T, 7). `build_reference` also gets a sequence path and an object config (today it reads the ketchup's) | `from_video/object_track.py`, `simulation/arctic_reference.py` | on ketchup_grab_01 with ground-truth hands, the track's error against ARCTIC's recorded pose while carried is reported, and the hold and carry labels match the recorded ones |
| B8 | Build the scene from a demo folder: the retargeted hands, the bottle, its rest pose and the table height (today `--object ketchup\|laptop` fixes these) | `simulation/arctic_grab.py` | the replay of a demo folder plays in the viewer and writes a video |
| B9 | **Done 2026-12-07.** Windows: the clip as consecutive one-hand windows (`simulation.demos.chain_windows`). The clip's `demos.json` and `chain_config.yaml` are written by `python -m simulation.demos chain --pair NPZ OBJECT --span A B` (or `--demo` for a recording of the demo set) | `simulation/demos.py` | s01 26-244 gives v2's 31-96 and then the left hand's carry. s05's windows change hands at every handover. Two-hand holds are refused (tested) |
| B10 | The one command: B2-B9, then replay and grip rule over seeds 80-99, `preview.mp4` and `report.json`. `--fine-tune` also writes the clip's chain config, and `--pack-training` writes a Vast.ai bundle (`scripts/pack_training_bundle.sh`; train with `scripts/run_clips.sh`) | `from_video/__main__.py` | it runs end to end on one own clip |
| B11 | Later: a "Robot" tab in hand_motion's Streamlit app (choose the bottle, show `preview.mp4`, download the robot commands) | refactored branch `demo/` | after phase 5 |

## 5. Phases and checks

The ARCTIC clip comes first, because it has ground truth for both the hands and the bottle. Each source of error can then be measured on its own before own footage is used.

| Phase | Builds | Run | Shows |
|---|---|---|---|
| P0 | B1 | retarget `*_pred_world` (raw WiLoR) of ketchup_grab_01, then replay, grip rule and the v2 chain, with ARCTIC's bottle pose | what about 5 cm of hand error does, before writing anything else |
| P1 | B2-B5 | run hand_motion `refined` on the ketchup_grab_01 video (654 frames = 21.8 s, so `duration_seconds` ≥ 22), using the cross-subject fold model with s01 held out; then the same evaluation | the gain from refinement over raw WiLoR |
| P2 | B6-B8 | P1 with the bottle tracked from the hands instead of ARCTIC's pose | the full video-only pipeline on a clip with ground truth |
| P3 | B9-B10 | 2-3 own clips with the board and a bottle we have a mesh for (a ketchup or mustard bottle) | the prototype on real footage: replay, grip rule, preview video |
| P4 | none | the clip chains (level 3) on Vast.ai: the ARCTIC clips above, then the own clips; tested on the test bottles, seeds 80-99 | the policy level on ARCTIC (estimated vs exact hands) and on own footage |
| P5 | B11 | move into `src/retargeter/` on the refactored branch (section 6) | one project |

The results table for P0-P2 is evaluated with `rl/evaluate_chain.py --bottles test` on the 16 test bottles:

| Hand source | Bottle pose | Fingertip error vs ground-truth hands | Replay | Grip rule | v2 skill 1 | v2 chain |
|---|---|---|---|---|---|---|
| ground truth | ARCTIC | 0 | (existing) | (existing) | 70% | 59% |
| raw WiLoR | ARCTIC | | | | | |
| hand_motion refined | ARCTIC | | | | | |
| hand_motion refined | from the hands | | | | | |

## 6. Where the code lives

**Now:** a new package `retargeter/from_video/` on the `retargeter` branch, plus the small changes in B1, B7 and B8.

- hand_motion stays in its own environment (WiLoR, MANO, GPU).
- The contract between the two halves is the `JointSequence` npz written by `sequence.save`.
- If `hand_motion` is installed in the same environment, `from_video` can call `HandMotionEstimator` directly; otherwise it reads the npz (`--hands`).

**Later (P5):** the refactored branch reserves `src/retargeter/` for this pipeline. Today our modules:

- import `retargeter`, `simulation`, `environment` and `rl` as top-level packages;
- find `assets/`, `data/` and `output/` from `PROJECT_ROOT`.

Moving them means renaming imports and paths, so the layout below is a proposal to agree on first:

```text
src/retargeter/
  kinematics/    # today's retargeter/: arctic_to_dex5, dex5_hand, h2_wrist
  simulation/
  environment/
  rl/
  from_video/
assets/          # robots and bottles
work/            # ARCTIC data and outputs (ignored by Git, as hand_motion's work/)
```

## 7. Risks and open questions

- **Hand error.** Raw WiLoR is about 5 cm off per joint; fingertip contact needs about 1 cm. These help:
  - refinement;
  - the object-relative replay (`anchor_hands`);
  - the policy's ±6 cm hand shift;
  - a bottle tracked from the same hands, so hand and bottle are wrong together, not apart.

  P0 and P1 measure how much this costs.
- **Occlusion.** The bottle hides the fingers exactly while they grip, so gaps fall at the moments that matter.
- **One demonstration per policy.** The trained policies follow ketchup_grab_01's skills. They are not expected to carry a different motion without a new training run.
- **Free forearm.** Arm reach and the H2's balance are not checked, as today.
- **Scope.** One person, one bottle standing on a table, a fixed camera for own footage.
- **Licences.** ARCTIC data, MANO and the WiLoR weights are not redistributed. The YCB scans are CC BY 4.0.
- **Open questions for the hand_motion side:**
  - Which ARCTIC fold model holds out s01?
  - Can `meta` record the method and the model hashes, so `report.json` can name them?
  - Should the checkerboard pose (B3b) live in `hand_motion`, next to its calibration code?
