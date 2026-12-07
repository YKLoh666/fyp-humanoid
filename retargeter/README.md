# FYP Humanoid

**Layout (since 2026-12-07).** This folder, `c:\fyp-humanoid\retargeter`, is the project folder: run every
command in this README from here. The retargeting code is the package `retargeter/` inside it, so imports
stay `from retargeter...`, `from rl...`, `from simulation...`.

- **Pipeline code and data:** `retargeter/`, `simulation/`, `environment/`, `rl/`, `tests/`,
  `configs/`, `scripts/`, `assets/`, `data/`, `output/`.
- **`recycle_bin/`:** files the current pipeline does not use, each at the path it would have here:
  - the old G1/ManiSkill starter code;
  - the whole earlier OakInk bottle experiment, described in the first three sections below:
    - the `tactile/` package;
    - the OakInk environment (`environment/dex5_residual_grasp_env.py`);
    - `simulation/dex5_grasp_eval.py`, `dex5_grasp_environment.py` and `grasp_protocol.py`;
    - its training and evaluation commands (`rl/train_oakink_residual.py`, formerly `python -m rl.train_sac`,
      and `rl/evaluate_residual.py`);
    - its configs, tests, docs and outputs;
  - logs and downloaded archives.

  `recycle_bin/MANIFEST.md` lists every item, where it was and why it was moved.
- **Still in use from that experiment:** `simulation/dex5_physics_scene.py`, `h2_wrist_preview.py` and
  `mujoco_dex5_qref_test.py`. They build the Dex5 hands on their H2 wrists in the ARCTIC scene.
- **In the top folder:** `.git`, `.gitignore`, `.vscode` and the FYP report.

> **The first three sections (tactile observations, the residual SAC layer on the OakInk grasp, and the Dex5
> physics grasp evaluation) describe code that is now in `recycle_bin/`.** To run their commands, first move
> the OakInk items listed in `recycle_bin/MANIFEST.md` back.

## Standalone Dex5 Tactile Observations

The `tactile` package reads real MuJoCo finger-object contacts and produces
raw, processed, proprioceptive, object, and flattened observations. It has no
dependency on Gymnasium, Stable-Baselines3, SAC, TD3, DDPG, a policy, a reward,
or any other reinforcement-learning code.

Run the tactile demonstration on the reference grasp from the repository root:

```powershell
D:/Python313/python.exe .\examples\test_dex5_tactile.py --q-ref-path configs\reference_grasp\q_ref_sequence.npy
```

Add `--viewer` to display the grasp and MuJoCo contact forces. Add
`--tactile-debug` to print per-finger tactile values. Tactile artifacts default
to `output/dex5_tactile/`:

- `tactile_observations.csv`: expanded human-readable values per physics step
- `tactile_observations.npz`: fixed-size numerical arrays and feature names
- `tactile_summary.json`: aggregate statistics, mapping, and reproducibility data
- `raw_contacts.jsonl`: optional, only with `--tactile-raw-contacts`

The existing evaluator can enable the same interface directly:

```powershell
D:/Python313/python.exe -m simulation.dex5_grasp_eval `
  --tactile-output-dir output\dex5_tactile
```

Tactile collection is optional and does not participate in grasp success,
failure, control, or retargeting.

### Reused Simulation APIs

`Dex5TactileSensor.from_scene(scene)` reuses the resolved IDs and ordering from
`Dex5PhysicsScene`:

- `hand_geom_fingers` and `hand_geom_ids` for finger collision geometry
- `object_geom_ids` for the four bottle collision geoms
- `floor_geom_id` and `support_geom_id` for environment exclusion
- `qpos_addresses`, `dof_addresses`, and `actuator_ids` for robot state
- `kinematics.command_joint_names` and `command_indices` for 16-joint order
- `ControllerTelemetry` for applied targets and torques
- the same `mj_contactForce` convention used by `ContactMetrics`

Only active finger-object contacts are tactile contacts. Bottle-floor,
bottle-support, hand self-contact, palm contact, and unrelated environment
contacts do not enter the tactile values. Releasing the bottle support requires
no sensor reconfiguration.

The generated Dex5 geom mapping is resolved by name at startup and printed by
the demonstration:

```text
thumb:  dex5_collision_1  ... dex5_collision_4
index:  dex5_collision_5  ... dex5_collision_8
middle: dex5_collision_9  ... dex5_collision_12
ring:   dex5_collision_13 ... dex5_collision_16
little: dex5_collision_17 ... dex5_collision_20
```

`dex5_collision_0` is the palm and is deliberately excluded. Bottle geoms are
`bottle_body`, `bottle_shoulder`, `bottle_neck`, and `bottle_cap`. Names are
resolved to model-specific IDs, so callers must not assume that the IDs shown
in one run remain valid after model recompilation.

### Raw Contacts And Force Convention

`RawContactObservation` retains, per MuJoCo contact point:

- contact index and both geom IDs/names
- resolved finger and finger/object geom identities
- world and object-frame position
- world and object-frame normal
- six-component MuJoCo contact-frame force/torque
- world and object-frame linear force
- normal, tangential, and total force magnitudes
- sliding friction coefficient, friction ratio, friction margin, and penetration

MuJoCo's first contact-frame axis is the contact normal; axes two and three
span the tangent plane. `mj_contactForce` supplies force components in that
frame. The implementation uses:

```text
Fn = max(force_contact[0], 0)
Ft = norm(force_contact[1:3])
Ftotal = hypot(Fn, Ft)
```

The world normal is oriented from the finger toward the object. World force is
the force acting on the object. Object-frame positions subtract the object
origin and rotate by the transpose of the object's world rotation; normals and
forces use the same rotation without translation.

For multiple contacts on one finger, scalar force magnitudes are summed. This
avoids signed-vector cancellation. Position and normal aggregates are weighted
by per-contact total-force magnitude. The friction metrics are:

```text
friction_ratio = Ft / (Fn + epsilon)
friction_margin = mu * Fn - Ft
```

Per-finger friction margin is the sum of contact margins. Positive margin is a
simplified Coulomb-limit indicator, not proof that physical slipping cannot
occur. Negative margin similarly indicates that the simplified limit is
exceeded, not a direct real tactile measurement.

### Processed Observation

Each finger contributes eight compact values in this fixed order:

```text
contact
normal_force
tangential_force
friction_ratio
friction_margin
contact_position_object.x
contact_position_object.y
contact_position_object.z
```

Five fingers therefore contribute 40 values. Fourteen global values append
contact counts, force totals, maximum friction ratio, slip score/state, object
linear/angular velocity, and displacement. The tactile vector is exactly 54
values.

`Dex5Proprioception` uses the retargeter's 16 command-joint order, not global
MuJoCo qpos order. It contains `q`, `q_dot`, `q_ref`, `q_error`, and torque, for
80 values. Object state contains position, WXYZ quaternion, linear velocity,
angular velocity, and displacement, for 14 values. The complete flattened
observation is therefore:

```text
54 tactile + 80 proprioception + 14 object = 148 values
```

The fixed arrays in `tactile_observations.npz` are:

```text
simulation_time              (T,)
frame                        (T,)
phase                        (T,)
tactile                      (T, 54)
proprioception               (T, 80)
object                       (T, 14)
combined                     (T, 148)
tactile_feature_names        (54,)
proprioception_feature_names (80,)
object_feature_names         (14,)
combined_feature_names       (148,)
```

Raw SI values are never automatically normalized. Use
`TactileObservationNormalizer` with explicit named ranges when normalized
values are required.

### Slip Indicator

The slip result is explicitly a simulation-level indicator, not a claim of a
physical tactile slip sensor. While finger-object contact exists, `slip_score`
is the maximum normalized value of four quantities:

- object linear speed relative to the hand base,
- object angular speed relative to the hand base,
- displacement of the object in the hand-base frame since sensor reset,
- the used fraction of the friction limit, `sum(Ft) / sum(mu * Fn)` over all
  finger contacts.

Motion is measured relative to the hand (`dex5_base`), so an object that is
lifted together with the hand is not reported as slipping. The same relative
values fill the object velocity and displacement entries of the 14 global
tactile values; the separate 14-value object state stays in the world frame.
Configurable CLI thresholds are:

- `--slip-speed-threshold`
- `--slip-angular-speed-threshold`
- `--slip-friction-ratio-threshold`
- `--slip-displacement-threshold`

`slip_detected` is true when this score reaches one. With no finger-object
contact, slip score and state are zero/false.

### Residual Policy Boundary

The tactile interface is reused directly by the optional Gymnasium/SAC residual
layer in `environment/dex5_residual_grasp_env.py`. It preserves the nominal
Dex5 q_ref sequence and uses the existing PD controller:

```python
action = policy(observation)             # action in [-1, 1]^16
delta_q = action * delta_q_scale
q_target = clip(q_ref + delta_q, joint_lower, joint_upper)
# q_target is passed to the existing torque PD controller.
```

The policy does not create an absolute hand pose, command torque directly,
observe true object mass/friction, change initial geometry, drive the optional
H2 wrist (it follows its own reference), or alter existing grasp success conditions. See
[docs/residual_rl_interface.md](docs/residual_rl_interface.md) for verified
dimensions, joint ordering, reward, termination, and artifact details.

### Unified Randomized Tactile Environment

`simulation/dex5_grasp_environment.py` now provides the reusable episode
boundary used by randomized evaluation. `Dex5GraspEnvironment` owns exactly
one fresh `Dex5PhysicsScene`, one `Dex5TactileSensor`, and one
`TactileLogger`. It provides:

```python
environment.reset(q_ref=q_ref)
observation = environment.get_observation(q_ref=q_ref)
observation = environment.step(None, q_ref=q_ref, kp=8.0, kd=0.3)
```

The current `step` is intentionally baseline-only: `None` or a zero action
uses `q_target = q_ref` and the existing torque PD controller. A nonzero
residual action raises `NotImplementedError`; no RL policy, reward, or training
implementation has been added.

`RLReadyObservation` exposes both a structured view and the established fixed
numeric vector:

```text
observation.tactile         raw contacts plus processed per-finger/global values
observation.proprioception  q, q_dot, q_ref, q_error, torque in 16-joint command order
observation.retargeting     named q_ref/q_error view with source frame identity
observation.object          object pose, motion, and displacement
observation.controller      optional explicitly named full-joint PD telemetry
observation.vector          fixed 148-value numeric representation
```

The named retargeting view is already contained in proprioception and therefore
does not duplicate the numerical vector. The current dimensions are:

```text
54 tactile + 80 proprioception + 14 object = 148 combined values
retargeting view = 32 values (q_ref + q_error), already included in 80
```

Every vector is checked for finite values. The fixed five-finger representation
uses zeros when a finger has no bottle contact. Only Dex5 finger-to-bottle
contacts enter tactile data; bottle-support and bottle-floor contacts remain
excluded before and after support release.

The MuJoCo physics timestep remains `0.001 s`. Tactile/proprioceptive sampling
is controlled by `--tactile-observation-interval`, measured in physics steps.
For example, `--tactile-observation-interval 20` preserves 1 kHz physics while
recording a 50 Hz RL-ready trajectory.

## Residual SAC RL Layer

> The RL work now focuses on ARCTIC grasps: see
> [ARCTIC Grasp Residual RL](#arctic-grasp-residual-rl). This section describes
> the earlier OakInk bottle experiment; its code is in `recycle_bin/` (training is now `rl.train_oakink_residual`).

The project includes an optional Gymnasium/SB3 residual-control layer. It wraps
the saved q-ref sequence, MuJoCo scene, tactile
reader, randomization sampler, support-release logic, base lift, and strict
grasp evaluator. The baseline evaluator remains available independently and
does not construct an SAC model.

The policy path is:

```text
fixed Dex5 q_ref
  + tactile/proprioception/object observations
  -> SAC action in [-1, 1]^16
  -> delta_q = s * delta_q_prev + (1 - s) * action * delta_q_scale
     (s = residual_smoothing; s = 0 gives delta_q = action * delta_q_scale)
  -> q_target = clip(q_ref + delta_q, URDF command-joint limits)
  -> existing torque PD controller
  -> Dex5 MuJoCo physics and real contact forces
```

The verified right-Dex5 command order is the existing retargeter order:

```text
Yaw_11R, Roll_12R, Pitch_13R, Pitch_14R,
Roll_21R, Pitch_22R, Pitch_23R,
Roll_31R, Pitch_32R, Pitch_33R,
Roll_41R, Pitch_42R, Pitch_43R,
Roll_51R, Pitch_52R, Pitch_53R
```

`q_ref` and residuals use radians. MuJoCo remains at `0.001 s`; the default
control decimation is 20, giving a 50 Hz RL step. The default residual scale is
`0.08 rad` per command joint.

`configs/residual_sac.yaml` sets `residual_smoothing: 0.97` (a time constant of
about 0.7 s). The reference grasp keeps 10 of 12 test successes with a constant
+0.02 rad offset on every joint, but only 3 of 12 when the joint targets jitter
randomly by 0.004 rad (std) at every control step: the jitter knocks off its
second finger contact, and the grasp check runs on every 1 ms physics step. Unfiltered SAC exploration therefore dropped the bottle in almost
every training episode; with the filter, exploration noise of the size SAC
settles to keeps most baseline successes. A zero action leaves the residual at
zero, so the baseline is unchanged.

### RL Observation

The default flat observation is fixed and finite:

```text
54 tactile
48 robot state: q, q_dot, torque
32 retargeting: q_ref, q_error
14 object state
148 total values
```

With `residual_smoothing > 0` the residual currently applied (16 values, in
action units) is appended, giving 164 values, so the policy can see the filter
state. Dict mode adds it as a `residual` group.

Dict mode supports the ablations `include_tactile`,
`include_proprioception`, `include_retargeting`, `include_object`, and optional
controller telemetry. The policy does not receive true randomized mass or
friction. Raw contact records remain available to the logger separately from
the fixed vector.

### Reward And Safety

`info["reward_terms"]` exposes every configured term at each control step.
Positive terms encourage safe multi-finger/thumb contact, useful force,
stability, actual upward lift, and stable-lift success. Negative terms penalize
slip, unwanted pre-lift motion, tracking error, residual magnitude/change,
torque, joint-limit proximity, excessive force, penetration, physical failure,
and time-limit truncation.

Success is decided by the shared grasp protocol in
[simulation/grasp_protocol.py](simulation/grasp_protocol.py), the same for the
baseline and the residual policy. `configs/residual_sac.yaml` sets two contact
rules:

- `thresholds.min_fingers: 3`: during the lift and the 5 s hold the thumb and
  at least two other fingers must touch the bottle (the default is 2).
- `contact_grace_period: 0.05`: a contact problem (too few contacts or
  fingers, no thumb, too little normal force) counts only once it has lasted
  longer than 50 ms. With the default of 0, a single 1 ms physics sample with
  a finger off the bottle ends the episode.

Lift height, hold time, slip, rotation, drift, penetration and floor limits are
unchanged. On test seeds 80-99 with friction and mass randomized, the previous
reference grasp (s16118) succeeded on 17/20 under these rules and on 15/20
under the original ones; the two extra successes had only lost a finger contact
for less than 50 ms. Requiring 4 fingers gave 0/20 for that grasp, because its
ring and little fingers were not both touching when the grasp is checked before
the lift.

### Reference Grasp

`configs/reference_grasp/` holds the grasp the baseline replays and the policy
corrects: OakInk `bottle/S16002/b1b3be1664/s16147`. It was chosen by
re-running the 52 grasps that passed the Stage 2 search under the rule above on
training seeds (`output/grasp_search/grasp_rerank_3fingers_50ms.csv`, then
`grasp_rerank_top_40seeds.csv` for the best candidates):

- all five fingers touch the bottle 96% of the lift and hold;
- 50/50 training-seed successes, 18/20 on test seeds 80-99 (fails on 195-197 g
  bottles);
- smallest fingertip retargeting error of the five-finger grasps (2.1 mm).

It grips much harder than the previous grasp (about 23 N against 4 N, with the
finger motors at their torque limit about half the time), because the retargeted
human fingers wrap tightly around the bottle. The previous grasp (s16118: thumb,
index, ring and little touching, the middle finger never) is kept in
`configs/reference_grasp_s16118/`. `output/baseline_sweep_s16147/` maps where
the new grasp fails: from about 200 g at friction up to 0.6, and below friction
0.15 at any weight tested.

### Train SAC

Use a saved baseline q-ref sequence to guarantee fair comparison and avoid
retargeting again during training:

```powershell
# Integration smoke run; 20 steps is not a trained grasp policy.
D:/Python313/python.exe -m rl.train_oakink_residual `
  --config configs\residual_sac.yaml `
  --q-ref-path output\baseline_tactile_5\q_ref_sequence.npy `
  --output-dir output\rl\residual_sac_smoke `
  --total-timesteps 20 `
  --simplified
```

For a real-scene run, omit `--simplified` and begin with the fixed curriculum:

```powershell
D:/Python313/python.exe -m rl.train_oakink_residual `
  --config configs\residual_sac.yaml `
  --q-ref-path output\baseline_tactile_5\q_ref_sequence.npy `
  --output-dir output\rl\residual_sac_fixed_seed_0 `
  --curriculum-stage fixed
```

The curriculum stages are `fixed`, `friction`, `mass`, and `friction_mass`.
Important SAC parameters, control decimation, residual scale, reward weights,
and randomization ranges live in [configs/residual_sac.yaml](configs/residual_sac.yaml).

The SAC settings make training start from the baseline rather than from noise:

- `zero_initial_residual: true` zeroes the policy's output layer, so the
  untrained policy outputs exactly zero residual.
- `initial_log_std: -2.0` starts the exploration noise at a standard deviation
  of about 0.14 (before tanh), not Stable-Baselines3's default of about 1.
- `warmup_actions: policy` takes the first `learning_starts` steps from that
  policy instead of uniform random actions.
- `ent_coef: auto_0.01` starts the entropy coefficient at 0.01 instead of 1.0,
  so the entropy bonus does not outweigh the per-step reward at the start.
- `gamma: 0.995`: the success bonus arrives 500-700 control steps into an
  episode, which a discount of 0.99 almost ignores.
- `actor_learning_starts` (default 0, off) holds the actor's learning rate at
  zero for that many steps so only the critic learns at first (critic burn-in,
  as in Johannink et al., "Residual Reinforcement Learning for Robot Control",
  ICRA 2019). Without it, Adam moves the zeroed output layer by about one
  learning rate per step in the direction of an untrained critic's gradient,
  and in a 6,000-step check the residual reached its 0.08 rad limit within
  about 1,000 updates.

These options default to the previous behaviour, so earlier experiments load
and evaluate unchanged.
Training saves `sac_final.zip`, `VecNormalize` statistics, q-ref hash/config,
TensorBoard events, reward terms, and episode metrics.

### Evaluate Baseline Versus Residual RL

Use test seeds distinct from training. Both controllers receive the same q-ref,
geometry, sampled physical conditions, success criteria, and reset seeds:

```powershell
D:/Python313/python.exe -m rl.evaluate_residual `
  --experiment-dir output\rl\residual_sac_fixed_seed_0 `
  --controller both `
  --seeds 80-99
```

The evaluator writes baseline and residual summaries plus
`paired_comparison.csv`, which records equal q-ref hash, friction, and mass
checks for each paired seed. Inspect one rollout in the viewer with:

```powershell
D:/Python313/python.exe -m rl.evaluate_residual `
  --experiment-dir output\rl\residual_sac_fixed_seed_0 `
  --controller residual_rl `
  --seeds 80 `
  --viewer `
  --save-episodes
```

### Validate Before Training

```powershell
D:/Python313/python.exe -m unittest tests.test_dex5_residual_grasp_env -v
D:/Python313/python.exe -m unittest discover -s tests -v
```

The residual environment checks action bounds, zero-residual baseline behavior,
finite observations, fixed dimensions, reset/termination semantics,
randomization reproducibility, joint-limit clipping, reward breakdown, and
episode artifact logging before a training run is started.

Run all tactile tests with:

```powershell
D:/Python313/python.exe -m unittest tests.test_dex5_tactile -v
```

## Dex5 Physics Grasp Evaluation

The end-to-end evaluator replays a saved Dex5 `q_ref` sequence (T, 16),
drives the Dex5 through MuJoCo torque actuators, and tests whether a dynamic
bottle remains grasped after its temporary support is removed. The default
sequence is the reference grasp `configs/reference_grasp/q_ref_sequence.npy`
(an OakInk grasp retargeted before the MANO retargeter was replaced; its
source is in `configs/reference_grasp/source.txt`). Any (T, 16) sequence works,
for example one written by `retargeter.arctic_to_dex5`.

Run the complete headless evaluation from the repository root:

```powershell
D:/Python313/python.exe -m simulation.dex5_grasp_eval
D:/Python313/python.exe -m simulation.dex5_grasp_eval --q-ref-path output\keypoints\ketchup_grab_01\right\q_ref_sequence.npy
```

Open the passive MuJoCo viewer with contact points and contact forces enabled:

```powershell
D:/Python313/python.exe -m simulation.dex5_grasp_eval --viewer
```

A one-row sequence is a single static grasp pose: the evaluator closes the hand
with a smooth open-to-`q_ref` target ramp. Longer sequences are replayed frame
by frame. In both cases every finger target comes from:

```text
16-element q_ref
  -> full 20-joint target, including passive DIP coupling
  -> torque-limited PD control
  -> MuJoCo contact dynamics
```

### Dex5 Hand Orientation

The production right-Dex5 scene applies this WXYZ hand-base quaternion:

```text
(0.5, -0.5, -0.5, -0.5)
```

The installed right URDF places the neutral thumb chain principally along the
Dex5 root `$+X$` axis. The scene transform maps that axis to world `$+Z$`, so
the thumb faces upward. It maps the root `$+Z$` palm normal to world `$+Y$`,
which continues to face the bottle side of the setup.

This orientation is applied to the MuJoCo `dex5_base` body by
`SceneConfig.hand_quaternion`; it is independent of the q_ref sequence and
the finger joint conventions. The bottle remains at its
unchanged world pose `(0.01, 0.035, 0.01)`. The default hand position is
`(-0.080, 0.005, 0.018)` so the bottle preserves its original Dex5-local grasp
offset `(-0.008, 0.090, 0.030)` after the required $180^\circ$ roll about the
palm normal. No approach phase or object repositioning is added.

### Optional Unitree H2 Wrist

`SceneConfig(wrist=True)` (CLI `--wrist`) mounts the Dex5 on a Unitree H2
3-DOF wrist, taken from the H2 description on the `origin/robosuite` branch
(commit `a77d28a`). The scene picks the wrist that matches the hand: the right
Dex5 gets `right_wrist_*`, the left Dex5 (`--side left`, or `urdf_path` set to
the left URDF) gets `left_wrist_*`. The chains, inertias and mounts live in
`retargeter/h2_wrist.py` (`H2_RIGHT_WRIST`, `H2_LEFT_WRIST`, `h2_wrist_model(side)`).
The meshes are in `assets/robots/H2-wrist/{R,L}/meshes` (see `SOURCE.txt` there).

| Joint (`<side>_wrist_...`) | Axis | Range (rad) | Motor limit (N m) | Hand motion |
|---|---|---|---|---|
| `roll_joint` | forearm x | ±2.618 | 60 | pronation / supination |
| `pitch_joint` | y (palm normal) | ±0.576 | 10 | radial / ulnar deviation |
| `yaw_joint` | z (thumb side) | ±1.22 | 10 | flexion / extension |

- The mount puts the Dex5 fingers along the forearm (thumb up, palm medial),
  with the centre of the Dex5 wrist boss on the centre of the yaw-link flange.
  Both sides use the quaternion `(0.5, -0.5, -0.5, -0.5)`.
  - **Right:** `mount_xyz = (0.0943, 0.01365, 0.0230)`.
  - **Left:** `mount_xyz = (0.0976, -0.01365, 0.02285)`. The left chain mirrors the
    right one, and the left Dex5's palm normal is -z, so the palm faces -y. Its
    flange sits 3.3 mm further out, as H2's own `left_hand_joint` does.
  - The branch's own `*_dex5_mount_joint` (rpy `∓pi/2 0 0`) pointed the fingers
    along wrist -z and is not used.
- A forearm stub, with no elbow, carries the chain. It is placed so that at wrist
  angles of zero the Dex5 base lands exactly at `hand_position` /
  `hand_quaternion`, so the bottle placement and grasp geometry do not change.
- The wrist joints have torque-limited PD motors with gravity compensation
  (`wrist_kp`, `wrist_kd`, `wrist_gravity_compensation`).
- Wrist geoms collide only with the bottle. Their contacts are reported as
  `ContactMetrics.wrist_contacts` and are not counted as grasp contacts.
- The wrist and hand weigh about 3 kg, so a movable base needs
  `base_lift_force_limit: 60.0`. The CLI picks this automatically with `--wrist`.
- With `wrist=False` (the default) the scene is unchanged:
  `tests/data/scene_baseline.npz` checks this.

**Wrist retargeting.** Hand-keypoint data has no forearm. `retargeter.arctic_to_dex5`
lets the forearm move freely, as an arm would carry it. It splits every
retargeted Dex5 base pose into a forearm pose and three wrist angles within the
joint limits (`retargeter/h2_wrist.py`, `decompose_hand_poses`), so the hand
always reaches its rotation. Of all exact splits it picks the one with the
smoothest forearm motion, with the wrist near mid-range: the forearm takes the
slow turns and the wrist the quick ones. Output: `q_wrist_ref_sequence.npy`
(T, 3) and `forearm_pose.npy` (T, 4, 4), next to `q_ref_sequence.npy`.

The bottle scene here keeps its forearm fixed. With `--wrist` the evaluator
reads a (T, 3) wrist file beside the q_ref sequence or from
`--q-wrist-ref-path`. Without one the wrist holds at zero, the pose the bottle
placement was tuned for. The ARCTIC wrist angles assume a moving forearm, so
they belong with `forearm_pose.npy` (as in `simulation/arctic_grab.py`) rather
than with this fixed-forearm scene.

To inspect the assembly:

```powershell
python -m simulation.h2_wrist_preview --measure          # re-derive the mount from the meshes
python -m simulation.h2_wrist_preview --snapshot output\wrist\preview.png --q-wrist 0.6 0.4 0.8
python -m simulation.h2_wrist_preview --viewer --sweep   # one joint at a time
python -m simulation.h2_wrist_preview --side left --viewer --sweep   # the left hand on the left wrist
```

In the residual RL environment the wrist follows `q_wrist_ref` with its own
PD controller, on the same ramp/replay schedule as `q_ref`. The policy's action,
observation and reward are unchanged (`scene_config.wrist`,
`retargeting.q_wrist_ref_path` in `configs/residual_sac.yaml`).

### Physical protocol

The production grasp-lift scene adds one optional prismatic degree of freedom:
`dex5_base_lift_joint`. It is a world-Z slide joint on an unrotated lift
carriage that carries the existing Dex5 base (and, with `wrist=True`, the H2
wrist that holds it); it is not an arm or a second robot. The evaluator enables this base lift by default and drives its
MuJoCo motor with force-limited, gravity-compensated PD control. The target is
zero through `GRASPING`, ramps at `--base-lift-speed` only after a valid grasp,
and remains at the configured height during `HOLDING`.

The controller writes motor forces to `data.ctrl`; it never writes finger,
hand-base, or bottle `qpos` during an episode. The bottle is a free body with
mass, inertia, friction, gravity, and collision geometry. Its free-joint pose
is initialized once and never updated after reset.

A broad static support keeps the bottle stationary while a static grasp
closes. Once the unchanged contact, finger, thumb, force, distance,
penetration, and retarget-loss requirements establish a valid grasp, the
support geom's collision mask is disabled. The bottle is not repositioned,
attached, welded, or made to follow the hand.

The evaluator then follows an explicit state machine:

```text
GRASPING -> LIFTING -> HOLDING -> SUCCESS
```

At the `GRASPING -> LIFTING` transition, the live MuJoCo bottle-body world Z
position is recorded as `z_reference`. The bottle must physically reach:

```text
bottle_z - z_reference >= 0.10 m
```

before `HOLDING` can begin. At that instant, the live bottle position and
orientation become the hold drift references. Success then requires five
continuous simulation seconds satisfying all existing hold conditions. Any
temporary violation resets the continuous timer and hold drift reference; it
does not erase the immutable pre-lift `z_reference`.

The base lift target itself must also be physically reached within
`--base-lift-completion-tolerance` before `HOLDING` starts. The bottle reaches
the lift threshold only if finger-object contact and friction carry it upward;
the evaluator never moves the bottle directly.

The default criteria are:

- At least two Dex5-bottle contacts from at least two fingers
- Thumb contact
- Minimum normal force
- Bounded bottle linear and angular velocity
- Bounded translation and orientation drift during the stable interval
- Bounded bottle-to-hand distance
- No floor or support contact
- No excessive penetration
- Retarget loss below its configured threshold
- Actual bottle lift of at least `0.10 m` from the pre-lift reference height
- Continuous valid post-lift hold of at least `5.0 s`

These are the defaults of this stand-alone evaluator. The residual RL layer
uses the shared protocol with the contact rules set in
`configs/residual_sac.yaml` (3 fingers, 50 ms grace); see "Reward And Safety".

Joint tracking error, actuator saturation, joint-limit contact, normal and
tangential force, per-finger contacts, bottle pose and velocity, and contact
locations are recorded. Tracking error caused by the bottle physically
blocking a finger is reported as a warning rather than invalidating an
otherwise stable grasp.

Outputs are written to `output/dex5_grasp_eval/` by default:

- `q_ref_sequence.npy`: retargeted 16-joint commands
- `grasp_metrics.csv`: time-series physics and controller metrics
- `grasp_summary.json`: configuration, thresholds, final status, and reason

Useful experiment controls include:

```powershell
D:/Python313/python.exe -m simulation.dex5_grasp_eval `
  --q-ref-path configs\reference_grasp\q_ref_sequence.npy `
  --bottle-position 0.01 0.035 0.01 `
  --bottle-radius 0.024 `
  --bottle-height 0.12 `
  --bottle-mass 0.06 `
  --friction 1.2 0.02 0.001 `
  --timestep 0.001 `
  --kp 8.0 `
  --kd 0.3 `
  --torque-limit 0.1 `
  --movable-base `
  --base-lift-height 0.12 `
  --base-lift-speed 0.02 `
  --base-lift-kp 400 `
  --base-lift-kd 30 `
  --base-lift-force-limit 20 `
  --minimum-lift-height 0.10 `
  --lift-timeout 7.0 `
  --hold-duration 5.0 `
  --hold-timeout 10.0 `
  --max-linear-speed 0.05 `
  --max-penetration 0.008 `
  --output-dir output\experiment_01
```

Use `--simplified` only for controller and model-loading diagnostics. Research
results should use the default STL collision meshes.

Use `--fixed-base` only for fixed-base diagnostics; it is incompatible with the
grasp-lift success task because the evaluator requires the physical base lift
DOF. The old kinematic base-qpos lift demo is still not used: the new lift is a
single MuJoCo slide motor and can be resisted by contacts. If the bottle slips,
falls, loses the grasp, or remains below the 10 cm threshold, the evaluator
reports the corresponding physical failure rather than manufacturing success.

`grasp_summary.json` now reports grasp completion, lift start, measured base
lift completion, `phase_reached`, maximum bottle lift height, lift threshold
state/time, continuous hold duration, contact/force minima,
motion/drift/penetration maxima, retarget loss, and floor/support contact flags.

### Randomized Multi-Trial Robustness Evaluation

The evaluator can test the same retargeted grasp under independently sampled
physical conditions. The q_ref sequence is loaded once before the trial loop,
and the exact same `q_ref_sequence.npy` is reused for every trial. Each trial creates a fresh MuJoCo model and data instance.

The following remain fixed for all trials:

- Dex5 hand position and quaternion
- Bottle position, quaternion, geometry, and dimensions
- Relative hand-bottle grasp configuration
- Retargeted q-ref sequence
- Controller gains, base-lift motion, timestep, replay timing, and success criteria

Only the selected physical parameters change. Friction randomization samples
the first sliding coefficient once per trial and installs explicit Dex5-link to
bottle contact pairs. Torsional/rolling friction and floor/support friction
remain at their baseline values. Bottle mass is sampled once per trial and
distributed across the existing compound bottle geometry at scene compilation.

Batch trials run headless. Use `--viewer` only with `--trials 1`.

Randomized evaluation is now tactile-enabled by default. For every trial it
creates a fresh MuJoCo model/data scene, a fresh tactile sensor, and a fresh
logger; the initial hand/bottle geometry is checked against the configured
baseline before execution. The q_ref sequence is loaded
once outside the trial loop, and the same frame sequence and SHA-256 identity
are recorded for every condition. Only the sampled finger-bottle sliding
friction and bottle mass vary during a trial.

```powershell
# Inspect one reproducibly sampled friction-and-mass condition in MuJoCo.
D:/Python313/python.exe -m simulation.dex5_grasp_eval `
  --trials 1 --seed 42 --randomization friction,mass `
  --friction-min 0.5 --friction-max 1.2 `
  --mass-min 0.05 --mass-max 0.10 `
  --viewer
```

```powershell
# Deterministic baseline: current scene configuration, no sampling.
D:/Python313/python.exe -m simulation.dex5_grasp_eval `
  --trials 1 --seed 42 --randomization none `
  --output-dir output\baseline_grasp

# Friction only: mass remains 0.060 kg.
D:/Python313/python.exe -m simulation.dex5_grasp_eval `
  --trials 100 --seed 42 --randomization friction `
  --friction-min 0.5 --friction-max 1.2 `
  --output-dir output\friction_robustness

# Mass only: sliding friction remains the baseline 1.2.
D:/Python313/python.exe -m simulation.dex5_grasp_eval `
  --trials 100 --seed 42 --randomization mass `
  --mass-min 0.05 --mass-max 0.10 `
  --output-dir output\mass_robustness

# Friction and mass together. Start with five trials when tuning.
D:/Python313/python.exe -m simulation.dex5_grasp_eval `
  --trials 5 --seed 42 --randomization friction,mass `
  --friction-min 0.5 --friction-max 1.2 `
  --mass-min 0.05 --mass-max 0.10 `
  --tactile-observation-interval 20 `
  --output-dir output\randomized_grasp_5
```

Use `--tactile-output-dir` to choose a dedicated unified experiment root. It
also remains compatible with the single-trial tactile flow:

```powershell
D:/Python313/python.exe -m simulation.dex5_grasp_eval `
  --trials 5 --seed 42 --randomization friction,mass `
  --friction-min 0.5 --friction-max 1.2 `
  --mass-min 0.05 --mass-max 0.10 `
  --tactile-observation-interval 20 `
  --tactile-output-dir output\randomized_tactile_rl_ready_5
```

The resulting experiment is organized as:

```text
output/randomized_tactile_rl_ready_5/
  q_ref_sequence.npy
  randomized_grasp_trials.csv
  randomized_grasp_summary.json
  trials.csv
  experiment_summary.json
  randomized_grasp_bins.csv
  trials/
    trial_0001/
      grasp_metrics.csv
      grasp_summary.json
      q_ref_sequence.npy
      tactile_observations.csv
      tactile_observations.npz
      tactile_summary.json
      raw_contacts.jsonl             # only with --tactile-raw-contacts
    trial_0002/
      ...
```

`randomized_grasp_trials.csv` / `trials.csv` contains one complete result row
per episode, including global seed, trial index, sampled friction/mass,
success/failure, hold/lift metrics, force/slip/object/controller extrema,
initial geometry, q-ref hash, tactile sample count, dimensions, finite-value
status, and each tactile artifact path. `experiment_summary.json` records the
same seed, ranges, success/failure rate, failure distribution, fixed geometry,
observation dimensions, sampling rate, and q-ref identity.

Batch output contains:

- `q_ref_sequence.npy`: one fixed sequence reused by all trials
- `randomized_grasp_trials.csv`: one physical-condition/result row per trial
- `randomized_grasp_summary.json`: seed, sampled plan, fixed geometry, success
  rate, failure counts, tactile observation contract, and binned analysis
- `randomized_grasp_bins.csv`: friction and mass range success rates

Per-trial `grasp_metrics.csv`, `grasp_summary.json`, and tactile trajectories
are saved automatically for randomized runs. `--save-trial-details` remains
accepted for compatibility. Repeating the same command with the same `--seed`
reuses the identical sampled condition plan; each trial records that seed plus
its fixed geometry and q-ref SHA-256 for verification.

Run the focused physics tests with:

```powershell
D:/Python313/python.exe -m unittest tests.test_dex5_physics_scene -v
```

## ARCTIC Object Grabs

The ARCTIC objects in `data/<object>` (laptop, ketchup) become articulated
MuJoCo objects (`simulation/arctic_object.py`). Each has a body `<object>`
(bottom part, free joint) and a body `<object>_lid` on the hinge `<object>_hinge`.
The hinge axis is -z through the object origin, and 0 = closed, as ARCTIC
articulates it. Each part collides with the convex hull of its mesh, and the
texture comes from `material.jpg`. The masses are assumptions, because ARCTIC
has none: 0.6 kg for the laptop and 0.25 kg for the ketchup.

The exported sequences have no object pose, so each resting pose is fitted:

- **Laptop** (`simulation/arctic_laptop.py`): fitted to the outline in the
  head-camera photo `data/00022.jpg` (IoU 0.977), lying flat. The lid logo
  fixes which edge has the hinge. The pose agrees with the hands, which close
  on the two short ends at frames 42-46.
- **Ketchup** (`simulation/arctic_ketchup.py`): stands on the same wooden block
  as the laptop, top at z = 0.9425 m. Both sequences share the ARCTIC world
  frame: the hands' rest poses at frame 0 agree to 2 cm. The position and yaw
  come from the right hand resting on the bottle at frames 41-45. In that pose
  the thumb, index, middle and ring tips sit 9-12 mm from the surface and no
  keypoint is inside the bottle. The open flip cap in `data/00021.jpg` decides
  between the two near-symmetric yaws. Rendered from that photo's camera, the
  bottle lands within about 1 cm of the photographed one.

```powershell
D:/Python313/python.exe -m simulation.arctic_object --object ketchup --viewer       # object on its pedestal
D:/Python313/python.exe -m simulation.arctic_object --object laptop --write output\laptop_model
D:/Python313/python.exe -m simulation.arctic_object --object ketchup --compare-image data\00021.jpg
```

`simulation/arctic_grab.py` has both Dex5 hands, each on its H2 wrist, grab the
object. It uses the sequences written by `retargeter.arctic_to_dex5`.
Each forearm is a mocap body placed so that the Dex5 base lands on the human palm.
The wrist and finger joints are simulated with torque-limited PD, and the object
moves only through contact.

```powershell
D:/Python313/python.exe -m retargeter.arctic_to_dex5 data\ketchup_grab_01.npz
D:/Python313/python.exe -m simulation.arctic_grab --object ketchup --viewer
D:/Python313/python.exe -m simulation.arctic_grab --object laptop --video output\laptop_grab\laptop_grab_01.mp4 --compare
```

A pure replay leaves the robot grasp 1-2 cm looser than the human one, and the
object slips out. `--grip` closes a hand's flexion joints further while that
hand's human fingertips are within 2.5 cm of the simulated object. `--squeeze`
moves the palms closer together, for two-handed grasps. The finger PD is
stiffer than in the bottle experiments: kp 20 and 0.3 N m instead of 8 and
0.1 N m, still below the URDF's 0.93 N m. Each object's defaults are in
`GRAB_SETTINGS`:

| Object | grip | squeeze | What the replay follows |
|---|---|---|---|
| laptop | 1.0 rad | 2 cm | two-hand lift (27 cm), held off the pedestal frames 48-87 |
| ketchup | 0.6 rad | 0 | right-hand lift with the person's tilt (7.5 cm), frames 51-68 |

The laptop uses the retargeter's precision output (a fingertip pinch). The
ketchup uses the power output (`output\keypoints\ketchup_grab_01_power`),
because the bottle is held against the palm.

Both are open-loop replays. Once the simulated object comes to rest slightly
off from the real one, later regrasps miss. The laptop is turned and held on
edge, and the ketchup is handed to the left hand around frame 96 and knocked
over. `--compare` writes each ARCTIC photo of the sequence beside the simulation
seen from that frame's head camera. Results go to `output\<object>_grab`
(`grab_summary.json`, `object_trajectory.npz`).

## ARCTIC Grasp Residual RL

Replaying a retargeted ARCTIC grasp open loop often does not hold the object.
The residual policy corrects the replay so that the grasp succeeds, and so that
the object stays steady in the hand while it is carried. The task is the first
ketchup grasp of `ketchup_grab_01` (right hand):

- `environment/arctic_grasp_env.py`: `ArcticGraspEnv`, one hand of `simulation/arctic_grab.py`.
- `rl/train_grasp.py`: training.
- `rl/evaluate_grasp.py`: comparison with the baselines.
- `configs/arctic_grasp_sac.yaml`: the configuration.

### Task

An episode covers sequence frames 34-74 (1.3 s):

- the approach;
- the grasp, with the first contacts near frame 42;
- the carry, frames 49-70, while the person's hand rises 16 cm and turns 25°;
- the start of the set-down.

A frame is a carrying frame when the retargeted hand is at least 3 cm above
its grasp height.

Each reset samples what the simulation does not know:

- bottle mass, 0.15-0.35 kg (the model assumes 0.25 kg);
- friction, 0.8-1.4;
- ±5 mm and ±10° of error in the fitted rest pose of the bottle.

The test seeds are 80-99. Training draws its episodes from the training seed's
random stream (seeds 0-2 here).

Outcomes:

- **Lost**: during the carry, the bottle's pose in the hand drifts more than
  6 cm from its pose when carrying began, or the bottle falls (drops 3 cm below
  its rest height). The episode ends.
- **Success**: not lost, off the pedestal in every carrying frame, and lifted by
  at least 70% of the retargeted hand's rise.
- **Stability**, over the carrying frames:
  - **held fraction**: the share of frames in which the bottle stays within
    3 cm and 25° of its in-hand pose when carrying began;
  - mean drift;
  - maximum rotation in the hand;
  - **swing**: the tilt of the bottle's long axis (least principal inertia),
    without the spin about it;
  - slip speed;
  - fingers in contact.

### Action and observation

The policy acts once per frame (30 Hz) with 19 values in [-1, 1], filtered by
`s = 0.5` per frame. A zero action gives exactly the baseline.

```text
finger_residual = s * previous + (1 - s) * 0.5 rad * a[:16]    -> q_ref + residual, clipped to the URDF limits
hand_offset     = s * previous + (1 - s) * 0.06 m  * a[16:19]  -> hand target moved in its own (retargeted) frame
```

The hand shift is needed because finger corrections alone cannot rescue this
grasp. Closing every finger by a further 0.3-0.8 rad never carried the bottle,
even at the URDF's full 0.93 N m and kp 40: the best lift was 37% of the
hand's rise. The retargeted grip sits where the person held the bottle, high
on it, and the Dex5 is about 35% larger than the person's hand, so the bottle
pivots out of that grip when the hand rises and turns. Gripping 4-6 cm lower
carries it (`test_a_lower_firmer_grip_can_succeed`). The shift is a
correction to the arm's target, which the H2 arm would execute.

The observation has 92 values:

- q, q_dot, q_ref and the filtered residual (16 each);
- the hand shift;
- the normal force on each finger and on the palm;
- the bottle's pose and slip velocity in the hand;
- its drift and rotation since carrying began;
- the phase, the hand's rise and whether it is carrying.

The randomised mass and friction are not observed.

**The slip input was 0 until 2026-12-04.** A bug made the slip velocity
observation always 0: `previous_relative` was updated before the observation
was built. The sequence environment had the same bug.

- Every policy in this README was trained that way: the first grasp, the
  sequence and the left pickup. These policies could still see the bottle's
  pose and drift in the hand, but not how fast it was slipping.
- Their runs' `config.json` has no `observe_slip` key, so they load with
  `observe_slip: false` and evaluate exactly as before. Re-running them
  reproduced the saved episodes.
- New runs observe the slip (`observe_slip: true`, the default).
- `--resume` keeps the setting the run was trained with.

### Reward

Per frame, in `GraspRewardWeights`:

| Term | Weight | When |
|---|---|---|
| carry | +1 | carrying frame, not lost, off the pedestal |
| follow | +1 × min(1, bottle rise / hand rise) | carrying frame |
| held | +1 | carrying frame held firmly (as in the held fraction) |
| drift | -0.2 per cm | carrying frame |
| rotation_drift | -2 per rad | carrying frame |
| contact | +0.1 × thumb touching × min(1, other fingers touching / 2) | before carrying |
| action, action_change | -0.02, -0.05 × mean square | every frame |
| success | +20 | at the end |
| lost | -10 | when lost |

Reward v1 had no `held` term and a rotation weight of 1. Its policies learned
to lift the bottle, but let it swing 19-55° in the grip. Raising finger torque
to the URDF's 0.93 N m did not reduce that swing (rotation 28-52° either way),
so it is not a torque limit. The bottle swings out of a loose grip at
lift-off, and v1 paid nothing for holding it still. v2 pays for holding it.

### Train and evaluate

SAC settings:

- starts from the baseline: zero-initialised residual, `initial_log_std -1.5`,
  warm-up steps taken by that policy (see `ResidualSAC` in `rl/train_sac.py`);
- 256-256 networks, gamma 0.98, observation normalisation;
- 200k steps: the v2 runs trained 100k steps, then continued with `--resume`.

```powershell
D:/Python313/python.exe -m rl.train_grasp --seed 0                       # output/rl/ketchup_grasp_held_seed_0
D:/Python313/python.exe -m rl.train_grasp --seed 0 --resume --total-timesteps 300000   # continue a run
D:/Python313/python.exe -m rl.select_grasp_checkpoint --experiment-dir output/rl/ketchup_grasp_held_seed_0
D:/Python313/python.exe -m rl.evaluate_grasp --experiment-dir output/rl/ketchup_grasp_held_seed_0 --checkpoint selected --seeds 80-99 --video 83
D:/Python313/python.exe -m rl.view_grasp                          # MuJoCo viewer: the policy on seed 83, 3x slow, looping
D:/Python313/python.exe -m rl.view_grasp --controller replay      # the baseline on the same episode (or grip_rule)
```

The deterministic policy (the mean action, which is what the evaluation uses)
changes a lot from one checkpoint to the next, even while the training
episodes (stochastic actions) improve steadily:

- one run's deterministic policy succeeded on 100% of the validation seeds at
  100k steps and on 85% at 200k;
- one gradient update apart (the 60k step checkpoint and the final model of
  the same run) moved test success by 5-10 points.

So `rl.select_grasp_checkpoint` evaluates every saved checkpoint on the
validation episode seeds, `seeds.validation` (60-79). These are inside the
training range and disjoint from the test seeds. The score is success rate
plus mean held fraction. The result goes to `model/selected_checkpoint.json`
and `model/checkpoint_selection.csv`, and `--checkpoint selected` evaluates
that checkpoint. The test seeds are never used to choose.

`--resume` continues from `sac_final.zip` and its `vecnormalize.pkl`. The replay
buffer is not saved, so it is refilled with `learning_starts` steps of the
current policy before the updates resume. The training logs are appended to.

The evaluation runs three controllers on the same seeds, with the same mass,
friction and pose error:

- `replay`: the retargeted grasp, zero residual;
- `grip_rule`: the hand-tuned contact-aware grip of `simulation/arctic_grab.py`, 0.6 rad;
- `residual_rl`: the trained policy, deterministic.

It writes `evaluation/episodes.csv` and `summary.json`. The summary also gives
stability over successful episodes only: the baselines barely lift the bottle,
so its rotation in their hands says nothing about stability. `--video SEED`
writes `evaluation/<controller>_seed<SEED>.mp4`: the person's side and the
hand's side, at 3x slow motion.

### Results (test seeds 80-99)

Each RL row is the mean over three training seeds (0, 1, 2), with the
per-seed values in brackets. All runs are deterministic, 20 episodes per
controller.

- **Lift**: bottle rise ÷ retargeted hand rise. It can exceed 1, because the
  hand shift can raise the hand.
- **Held**: the held fraction.
- **Rotation** and **swing**: the maximum in-hand rotation and swing during
  the carry.

| Controller | Success | Lift | Held | Drift (cm) | Rotation (°) | Swing (°) | Slip (cm/s) |
|---|---|---|---|---|---|---|---|
| replay (retargeted, open loop) | 0% | 0.02 | 0.10 | 3.2 | 8 | 7 | 61 |
| grip rule (0.6 rad) | 0% | 0.29 | 0.43 | 3.4 | 15 | 2 | 43 |
| RL v1: no held reward, 60k, chosen on validation | 73% (80/75/65) | 1.16 | 0.47 (0.49/0.38/0.54) | 2.3 | 56 (45/85/37) | 38 | 31 |
| RL v2: last checkpoint, 200k | 78% (65/70/100) | 0.88 | 0.51 (0.41/0.75/0.37) | 2.0 | 40 | 29 | 35 |
| **RL v2: chosen on validation** | **95% (100/95/90)** | 0.91 | **0.90 (0.98/0.85/0.87)** | **1.4** | **24 (17/31/23)** | **17** | **26** |

The v2 checkpoints chosen on the validation seeds are 100k, 160k and 180k
steps. On its successful episodes, v2 holds the bottle firmly for 93% of the
carry, with 1.3 cm drift, 23° rotation and 16° swing. v1 on its successful
episodes: 49%, 2.1 cm, 52° and 38°.

The baselines' small rotation is not stability. They never lift the bottle,
and it stays upright on the pedestal while the hand slides up it, which gives
3.2-3.4 cm of drift. Both baselines lose it. Videos of seed 83:

- `output/rl/ketchup_grasp_held_seed_0/evaluation_selected/{replay,grip_rule,residual_rl}_seed83.mp4`;
- `comparison_seed83.png` in the same folder.

In the videos, the replay and the grip rule drop the bottle at frames 52-53.
The policy grips about 6 cm lower and carries it through the person's 25°
turn.

What the policy does, and what is left:

- **The hand shift is large.** During the carry it measures 6-9 cm in all.
  In two of the three runs it sits near its ±6 cm bound on two axes, and v1
  saturated all three. A real arm can execute that, but it shows how far the
  person's grip is from one that suits the larger Dex5. A retargeter that
  chooses the grip height for the robot hand would need less correction.
- **The approach nudges the bottle.** On the way in, the shifted hand tips the
  bottle a few degrees before the fingers close.
- **Results vary across seeds and checkpoints.** At equal steps (60k), v2
  succeeded less often than v1 on the validation seeds: 5-75% against 80-90%.
  The gain comes from the held reward and longer training together, with the
  checkpoint chosen on held-out seeds.
- **One grasp, one object, simulated physics.** The bottle's mass and friction
  are assumed, the finger torque is limited to 0.3 N m, and the arm is a
  mocap-driven forearm, not the H2 arm's dynamics.

## ARCTIC Sequence Residual RL

The grasp task above covers 1.3 s of the 21.8 s ketchup_grab_01 recording. The
sequence task covers all of it, with both hands. The policy must keep the bottle
until the person's final release and withdraw, holding it firmly and never
losing it.

- `environment/arctic_sequence_env.py`: `ArcticSequenceEnv`.
- `simulation/arctic_reference.py`: the recorded bottle motion.
- `configs/arctic_sequence_sac.yaml`: the configuration.
- The scripts are the same as for the grasp task; the config's `task: sequence` selects this one.

### The person's bottle

ARCTIC records the bottle's pose in every frame:

- File: `data/ketchup/ketchup_grab_01.object.npy`, from ARCTIC's `raw_seqs`.
- Format: (654, 7) values per frame: the cap angle, an axis-angle rotation and a translation in mm, in the same world frame as the npz.
- Alignment: it lines up with the npz at offset 0. During holds the person's three closest fingertips sit 8.7 mm from the surface, about a finger pad's radius. Shifting by ±2 frames changes that by under 0.4 mm.
- Agreement: its frame-0 pose is 1.9 cm and 2.4° from the rest pose fitted from the hands in `simulation/arctic_ketchup.py`.

It also corrects two values the scene had assumed:

- **Block height.** The block top is at z = 0.9526 m, not the 0.9425 m taken from the laptop scene.
- **Cap angle.** The cap is open at 2.40 rad, not 2.6.

`python -m simulation.arctic_reference` prints the labels derived from it:

| Carried (frames) | Holding hands | Max rise | Max tilt |
|---|---|---|---|
| 41-82 | right | 21.9 cm | 27° |
| 100-230 | left, right joins 182-211, left again: regrasps in the air | 21.4 cm | 169° (upside down) |
| 249-315 | both, then right | 28.1 cm | 18° |
| 321-384 | right and left | 15.8 cm | 69° |
| 401-463 | mostly right | 10.0 cm | 137° |
| 503-569 | both | 11.0 cm | 106° |

The person first touches the bottle at frame 41 and makes the final release at
frame 589. Episodes run from frame 31 to 653.

### Task

**Action.** 38 values, 19 per hand, as in the grasp task: 16 finger residuals
(±0.5 rad) and a hand shift (±6 cm), filtered with s = 0.5. A zero action
replays the retargeted motion. The replay, and the grip rule, both lose the
bottle on the first lift, at frame 52-54.

**Observation.** 207 values:

- per hand:
  - q, q_dot, q_ref and the residual;
  - the shift;
  - the finger and palm forces;
  - the bottle's pose and slip in that hand (always 0 in the runs reported here; see the slip note in "ARCTIC Grasp Residual RL");
  - gravity in the hand frame;
- the bottle's tracking error and velocity;
- a preview of the person's next frames: who holds the bottle and whether it rests, at +0, +5 and +10 frames, and the recorded bottle's motion over the next 5 and 10 frames;
- the phase.

**Following the person's bottle.** I checked what a "stable carry" looks like
against the recording, and it changed the definition:

- **Position.** The trained single-grasp policies carry the bottle 11-15 cm away
  from the person's. Most of that is their own hand shift: with the shift
  subtracted, it is 4.5-6 cm. A shifted hand either takes the bottle where it
  stands or pushes it along by its shift before carrying it. So while a robot
  hand grips the bottle, the recorded position may be moved anywhere along
  that hand's shift: on the segment from the allowance when the grip began to
  the full shift. When no hand grips it, the allowance from the last grip is
  kept, so a dropped or knocked bottle still shows. (The first 350k training
  steps subtracted the full shift as soon as a grip began, even before the
  bottle had moved. Touching the bottle with a shifted hand then cost up to
  8 cm of error at once; see the training history below.)
- **Orientation.** A bottle glued to the person's palm, or to the retargeted
  Dex5 base, deviates from the recorded one by up to 17-56° per carry. The
  person turns it within their own hand, which a firm grip cannot copy. So
  orientation is not part of "following". It only counts as a loss beyond 90°,
  when the bottle has flipped or tipped over.

**Outcomes per frame.**

- **Following:** position error at most 7 cm.
- **Lost** (the episode ends):
  - error beyond 12 cm;
  - rotation beyond 90°;
  - the bottle fell off the block;
  - or **left behind**: the person has lifted theirs 4 cm, but the robot's has
    stayed on the block for 10 frames.
- **Held firmly** (carrying frames): following, and in a gripping hand the
  bottle has moved at most 3 cm / 25° since that grip began.

**Success.** Not lost until frame 653, and at the end the bottle is following,
upright on the block (within 15°), and touched by no robot hand.

**Reward.**

| Term | Weight |
|---|---|
| follow | +1 per frame |
| held | +1 per frame |
| position error | -0.2 per cm |
| rotation error | -1 per rad |
| end of each of the person's carries, still following | +5 |
| thumb-and-finger contact before the first carry | +0.1 |
| action, action change | -0.02, -0.05 |
| success | +20 |
| lost | -10 |

### Training

**Curriculum.** Episodes first end at the rest after the first carry (frame
91). The end moves to the next rest (239, 318, 392, 483, then 653) once 60% of
the last 50 episodes from the start have succeeded up to the current one. From
700k steps, no stage is longer than 35 frames; see the training history. 50%
of resets (30% for the first 350k steps) start at frame 93 or 497 instead, the
only frames before a carry where the bottle stands untouched, once they are
inside the horizon. The stage is saved in `training/curriculum.json`.

**SAC settings.**
- gamma 0.99, which looks about 3 s ahead;
- a 300k buffer storing each observation once;
- one environment per run: each process holds torch, MuJoCo and the two-hand
  scene, about 1.4 GB, so 3 seeds with 4 subprocess environments each ran out
  of memory on this PC;
- 900k steps per seed, at 9-20 steps/s with 3 seeds in parallel (about 30 h
  of training, spread over two days by three restarts).

```powershell
D:/Python313/python.exe -m simulation.arctic_reference          # the recorded motion and its labels
D:/Python313/python.exe -m rl.train_grasp --config configs/arctic_sequence_sac.yaml --seed 0
D:/Python313/python.exe -m rl.select_grasp_checkpoint --experiment-dir output/rl/ketchup_sequence_seed_0
D:/Python313/python.exe -m rl.evaluate_grasp --experiment-dir output/rl/ketchup_sequence_seed_0 --checkpoint selected --video 83
D:/Python313/python.exe -m rl.view_grasp --experiment-dir output/rl/ketchup_sequence_seed_0   # the person's bottle as a green ghost
```

For the sequence, the checkpoint score also adds the fraction of the sequence
survived, because success is rare early in training.

### Training history

**Steps 0-350k.** All three seeds learned stage 0, the right hand's first
carry (frames 31-91). On validation seeds they reach 100% success, with mean
error 1.2-1.6 cm. They then stayed at 0% in stage 1 for 200-320k steps. In
every episode the bottle was lost at frames 96-105, including episodes
started at frame 93.

**Diagnosis.**
- The person's left hand takes the bottle at frame 100 and lifts it at about
  60 cm/s (11 cm by frame 110). The robot has about 0.2 s to hold it before
  the 12 cm limit.
- The replay's left hand touches the bottle, slides off, and leaves it
  behind.
- The policies had learned to keep the left hand away: shift saturated at
  about (0, -6, +6) cm, never touching the bottle.
- A grid over constant left-hand shifts and finger closures found only 3 of
  625 that carry the bottle to frame 135. All of them use about (-6, -3, 0) cm
  and close the fingers. So the pickup is possible, but narrow.
- The old position error subtracted the full shift as soon as a grip began.
  A shifted hand that touched the still-standing bottle therefore cost up to
  8 cm of error at once. That rewarded keeping the hand away.

**Fixes, then resumed at 350k.**
- The position error now uses the segment rule described under "Following
  the person's bottle".
- `--resume` falls back to the newest step checkpoint (the runs were killed
  at 377k by a Windows Update restart). Log rows written after that
  checkpoint are moved to `training/*_after_<steps>.csv`.
- `--reset-hand left` set only the left hand's actions back to the initial
  policy: zero residual, initial noise. With the left hand zeroed, the
  350k policies still pass stage 0 on every validation seed.
- 50% mid-sequence starts. Each resume is recorded in `training/resumes.json`.

```powershell
D:/Python313/python.exe -m rl.train_grasp --config configs/arctic_sequence_sac.yaml --seed 0 --resume --reset-hand left
```

**Steps 350k-700k.**
- The left hand now grips the bottle, and in some episodes lifts it. On the
  test seeds, the 700k policy of seed 2 lifts it by a median 6% of the
  person's lift before it is lost, at most 72%.
- At frame 110-112, when the person's lift peaks at about 60 cm/s, the bottle
  is still lost. It either falls behind by more than 12 cm or tips past 90°.
- Stage 1 stayed at 0% in all seeds.
- "Held" in stage 0 rose from about 0.35 to 0.55-0.70.

The only end of stage 1 was frame 239, after the bottle is turned upside down,
so surviving the pickup alone earned no success bonus. 6 of the 625 constant
left-hand actions in the grid reach frame 121.

**Finer stages, resumed at 700k.** With `curriculum.max_stage_frames: 35`,
long stretches get extra evenly spaced ends:
61, 91, 121, 150, 180, 209, 239, 265, ... 653, 21 stages in all. The
resumed runs continue at 121, the first end after the one they had passed (91).

A manual restart of the PC killed the runs at about 737k. Since no checkpoint
past 700k had been written, they resumed from 700k a second time. The stopped
log rows of both attempts are kept in `training/episodes_after_700000.csv`.

**Steps 700k-900k.** Stage 1 did not advance in any seed. In about 2,200
training episodes from the start per seed there was 1 success to frame 121
(seed 0). The bottle was lost at frame 111 (median), never later than 120.

**Why the lost frame stays at 111.** A frame-by-frame trace of the 800k policy
(seed 0, episode seed 81, starting at frame 93):

| Frames | Left hand | Bottle | Person's bottle |
|---|---|---|---|
| 100-103 | grips with thumb and index (8-12 N) | on the block | on the block |
| 104-111 | opens its fingers (flexion action about -0.3, i.e. -0.15 rad); grip force about 3 N, thumb only; shifts down to its -6 cm limit, staying with the bottle | rises 2 cm | rises 13 cm |
| 112 | the shift snaps back | lost: 15.7 cm error | rises 15 cm |

So the left hand does not pick the bottle up. Because it shifts down while
gripping, the segment allowance excuses the bottle staying on the block. That
counts as "following" until the shift is used up, at frame 111. The lost
frame therefore overstates the progress by about 5 frames.

The first carry is a real lift, but a low one: at the person's peak (frame 59)
the robot's bottle has risen 9.5 cm against 22.6 cm, with the hand about 10 cm
lower. The `first_carry_rise_ratio` and `last_carry_rise_ratio` metrics (the
robot bottle's peak rise over the person's, per carry) now report this.

### Results (test seeds 80-99, full sequence from frame 31)

Checkpoints were chosen on validation seeds 60-79:

- seed 0: step 600k;
- seed 1: step 300k, before the left hand was reset;
- seed 2: step 700k.

On the test seeds, no controller carries the bottle through the whole sequence.

| Controller | Success | Lost at (median) | First carry completed | First carry rise | Held | Mean error |
|---|---|---|---|---|---|---|
| replay | 0% | 52 | 0% | 0.05 | 0.45 | 3.7 cm |
| grip rule | 0% | 53 | 0% | 0.23 | 0.28 | 4.7 cm |
| residual RL, seed 0 | 0% | 109 | 100% | 0.57 | 0.75 | 1.5 cm |
| residual RL, seed 1 | 0% | 102 | 100% | 0.56 | 0.88 | 2.5 cm |
| residual RL, seed 2 | 0% | 111 | 100% | 0.68 | 0.79 | 1.6 cm |

- **First carry (frames 41-91).**
  - Replay and grip rule lose the bottle on the first lift: the hand rises
    and the bottle stays behind.
  - Every residual RL policy carries it through the first carry and puts it
    back on the block in all 20 test episodes.
  - The RL policies lift it 56-68% as high as the person does, and hold it
    firmly in 75-88% of the carrying frames.
- **The left pickup (frame 100).** Every RL episode loses the bottle here,
  between frames 93 and 115. Either the left hand knocks it over as it comes
  in (4-10 of 20 episodes per seed tip past 90°), or it does not lift it
  (more than 12 cm behind the person's).
- **Video.** `output/rl/ketchup_sequence_seed_<n>/evaluation_selected/<controller>_seed83.mp4`
  shows the person's bottle as a green ghost.
  - Seed 2 carries it to frame 80 and puts it down.
  - At frame 95-97, the left hand tips it over.

So with the full sequence, residual RL makes the first grasp work where the
replay fails, but the sequence is not solved: every policy loses the bottle at
the second grasp.

### The left pickup on its own

`configs/arctic_left_pickup_sac.yaml` trains the second grasp as a short task,
the way the first grasp was solved (see "ARCTIC Grasp Residual RL"). It uses
the single-grasp environment, with the same reward and the same success rule:
carried to the end without slipping out (6 cm in the hand) and lifted by at
least 70% of the hand's rise.

- **Hand and frames.** The left hand, frames 93-130. The person lifts the
  bottle at frames 104-120 (22 cm, 46° of tilt) and sets it down at about
  frame 135.
- **The bottle's start.** With `recorded_object: true`, the bottle starts at
  ARCTIC's recorded pose for frame 93, where the person put it down, with
  ±5 mm and ±10° of randomisation.
- **The other hand.** With `replay_other_hand: true`, the right hand stays in
  the scene and replays its retargeted motion, as in the sequence.

Before training, a grid of 500 constant left-hand actions was tried: 125 hand
shifts × finger closure 0.5 or 1 × closing from frame 93 or 100.

- The replay lifts the bottle by only 2-5% of the hand's rise, and it is lost
  at frame 110-111.
- One grid action succeeds: shift (-6, -3, -6) cm in the hand frame, fingers
  closed by 0.5 rad from frame 93. Across 8 episode seeds it carries the bottle
  in 2.
- On the other seeds that action either pushes the bottle over before the
  lift, or the bottle slips out.

So the pickup is possible but narrow, like the first grasp before RL.

```powershell
D:/Python313/python.exe -m rl.train_grasp --config configs/arctic_left_pickup_sac.yaml --seed 0
D:/Python313/python.exe -m rl.select_grasp_checkpoint --experiment-dir output/rl/ketchup_left_pickup_seed_0
D:/Python313/python.exe -m rl.evaluate_grasp --experiment-dir output/rl/ketchup_left_pickup_seed_0 --checkpoint selected --video 83
```

**Training.** 3 seeds × 200k steps on 2026-12-04, about 3.7 h at 15-20
steps/s, with checkpoints every 20k. They were trained before the slip fix, so
the slip input was 0.

- Seed 0 started succeeding at 40-60k steps, seed 1 at 100-120k.
- Seed 2 never succeeded. It holds the bottle firmly but low: the hand shifts
  down and the bottle rises only about a third as far as the hand.

**Results** (test seeds 80-99; checkpoints chosen on validation seeds 60-79:
200k, 180k and 180k):

| Controller | Success | Lift | Held | Drift (cm) | Rotation (°) | Swing (°) | Slip (cm/s) |
|---|---|---|---|---|---|---|---|
| replay | 0% | 0.04 | 0.01 | 3.1 | 4.9 | 4.8 | 57.4 |
| grip rule (0.6) | 0% | 0.05 | 0.13 | 3.6 | 7.9 | 7.7 | 55.9 |
| residual RL, seed 0 | **100%** | 0.95 | 0.96 | 1.6 | 21.7 | 13.4 | 21.9 |
| residual RL, seed 1 | **100%** | 0.92 | 0.90 | 1.7 | 23.7 | 18.1 | 26.6 |
| residual RL, seed 2 | 0% | 0.36 | 0.86 | 1.3 | 21.5 | 13.6 | 20.9 |

- Seeds 0 and 1 carry the bottle in every test episode. The replay and the
  grip rule lose it in every one.
- Rotation and swing are about those of the first grasp (24° and 17°).
- The baselines' low rotation only means they never lifted the bottle.
- The policy works only near the person's spot. Seed 0's 120k checkpoint, on
  test seeds 80-89, with the bottle moved away from where the person put it:

  | Bottle moved by | 0 cm | 1 cm | 2 cm | 3 cm | 4 cm | 6 cm |
  |---|---|---|---|---|---|---|
  | Success | 100% | 80% | 50% | 10% | 30% | 0% |

  It was trained with only ±5 mm of start error.

### The pickup inside the whole sequence

`rl/evaluate_pickup_in_sequence.py` runs a sequence policy with the pickup
policy driving the left hand for frames 93-130. Nothing is trained.

- The pickup policy gets exactly the observation it was trained on, computed
  from the sequence's scene. A test checks this value by value
  (`tests/test_pickup_in_sequence.py`).
- Its 19 actions go into the left hand's outputs. The two tasks use the same
  residual scale, shift and smoothing.

It compares three controllers on the same test seeds:

- `sequence_rl`: the sequence policy alone.
- `with_pickup`: the pickup policy in its window.
- `anchored`: as `with_pickup`, and over the 8 frames before the pickup the
  left hand's whole replayed trajectory moves to where the robot actually put
  the bottle down: horizontally, at most 1.5 cm per frame
  (`ArcticGrabScene.set_hand_anchor`). The bottle then sits in the hand where
  the pickup policy was trained to find it.

```powershell
D:/Python313/python.exe -m rl.evaluate_pickup_in_sequence --sequence-dir output/rl/ketchup_sequence_seed_0 --pickup-dir output/rl/ketchup_left_pickup_seed_0 --seeds 80-99
```

**Why the anchor is needed.** At frame 93 the sequence policies' bottle
stands away from where the person put theirs:

| Sequence seed | Offset at frame 93, median (range) | Rotation, median |
|---|---|---|
| 0 | 6.2 cm (5.4-10.2) | 8° |
| 1 | 10.7 cm (7.4-13.3) | 17° |
| 2 | 5.6 cm (4.2-7.7) | 5° |

- The offset always points the same way, toward (-x, +y).
- The sequence reward forgives it: the shift allowance counts the first
  carry's lower, shifted grip as following.
- The pickup policy needs the bottle within 1-2 cm (table above).
- With its own hand shift it cannot reach a bottle that far away. Its grip
  plus the offset needs 9-12 cm on one axis of the hand frame; the limit
  is 6 cm.

**Results** (test seeds 80-99, selected checkpoints). Each cell gives the share
of episodes whose bottle is still followed at frame 130, then the mean lost
frame:

| Sequence seed | Pickup seed | Sequence alone | Plugged in | Anchored |
|---|---|---|---|---|
| 0 | 0 | 0% (109) | 10% (109) | **55%** (124) |
| 0 | 1 | 0% (109) | 5% (107) | 15% (113) |
| 1 | 0 | 0% (102) | 0% (100) | 0% (102) |
| 1 | 1 | 0% (102) | 0% (100) | 5% (105) |
| 2 | 0 | 0% (110) | 10% (110) | 15% (112) |
| 2 | 1 | 0% (110) | 15% (114) | **55%** (126) |

- **Plugged in directly**, the pickup rarely works: the left hand reaches for
  the person's spot and knocks the bottle over.
- **Anchored**, two pairings carry the bottle through the pickup in 55% of
  episodes. There the second carry's rise ratio is 0.71-0.81, against
  0.16-0.17 for the sequence policy alone.
- **Sequence seed 1's put-down is itself unstable.** After its right hand lets
  go at frame 90, the bottle slides and tilts from 15° to 55° by frame 95,
  before the pickup starts.
- **Episodes that get through are lost at frames 131-136.** At frame 130 the
  sequence policy takes the left hand back. It never learned to hold the
  bottle there and lets it drop, about 13 cm, and the bottle lands tilted
  (trace: sequence seed 0, pickup seed 0, episode seed 81).
- **The pickup policy loosens its grip at frames 127-130**, since its task
  ends at frame 130.
- **No combination completes the sequence.** The pickup removes the failure at
  frame 93-115 only when the left hand is anchored to the robot's bottle. The
  next failure is what follows frame 130: the person lowers the bottle, then
  turns it upside down from about frame 150.

## ARCTIC Skill Chain (the whole sequence)

The goal: the robot carries the ketchup bottle through the whole of
ketchup_grab_01, frames 31-653. That means every lift, handover and turn
upside down, then the bottle put down upright and let go. Every policy here is
trained with the slip input (fixed 2026-12-04).

### Why a chain, and what else changed

These are the factors, highest priority first. Each comes with what the
earlier attempts showed and what was changed.

1. **The horizon.** One 38-action policy over 623 frames never got past frame
   111 in 900k steps. The short single grasps were learned (95% and 100%).
   - The sequence is now **9 skills of 45-108 frames**, each with its own SAC
     policy (`configs/arctic_chain_sac.yaml`).
2. **The handoffs.** Policies plugged together failed where control changed
   hands. The bottle was put down 4-13 cm from where the next policy expected
   it, and the policy before let go when its window ended.
   - Each skill trains from **the real end states of the skills before it**,
     a state bank of exact simulator snapshots.
   - Every hand's replayed approach is **anchored to the robot's bottle**: its
     whole trajectory moves to the bottle's offset from the person's, at most
     1.5 cm per step, before each of the person's grasps with that hand.
3. **The person moves too fast.**
   - The recorded bottle reaches 117 cm/s, 9.2 m/s² and turns at up to
     552°/s. It goes upside down three times: 169° at frames 150-209, 137° at
     410-449, and 106° at 530-549.
   - **Playback is slowed** wherever the person's bottle moves faster than
     0.5 m/s or turns faster than 120°/s, down to 0.3 of real time. Each step
     is still 1/30 s of simulated time; the recording advances by `rate`
     frames per step.
   - The whole sequence takes 34 s instead of 20.7 s.
   - Accelerations scale with the rate squared, so the fastest part drops
     from about 1 g to 0.1 g.
4. **Holding it upside down.** Static tests rolled the bottle to 180° at
   60°/s with the left hand from the trained pickup. It stayed in the hand
   for a further second only at the Dex5 URDF finger torque (0.93 N m, not
   the grab setting 0.3), with every flexion joint closed to its limit: 4 and
   5 of 6 episodes. At 0.3 N m, or closed only by the ±0.5 rad residual, it
   stayed in none.
   - Each hand gets **a squeeze action**: one value that closes all ten
     flexion joints together by up to 1.8 rad.
   - The finger torque is **0.93 N m**.
5. **An exploitable success measure.** The old shift allowance counted a
   bottle left low, under a hand shifted down, as following.
   - Following now means **displacement**: the robot's bottle must move and
     turn as the person's did since the current carry or rest began. A put-down
     offset is not held against the next skill, but a bottle that is not
     lifted is always lost.
6. **The slip input:** on.
7. **Errors build up along the chain.** 9 skills at 90% each give 39%.
   - Each skill's checkpoint is chosen on validation episodes that come from
     the chain itself.
8. **Compute.** One resumable driver for a rented CPU machine (below).
9. **Unchanged:** the network size ([256, 256]) and the mass (0.15-0.35 kg)
   and friction (0.8-1.4) ranges.
10. **A reward that pays for lifting part of the way** (v2, after the first
    run, see Results). The per-cm and per-radian penalties are replaced by a
    positive **tracking** term. Each frame the bottle is still followed earns
    `2 × (1 − position error / 12 cm) × (1 − rotation error / 90°)`. The
    squeeze has a **dead zone**: actions up to 0.3 do nothing.

### The skills

| # | Frames | Policy drives | What happens |
|---|---|---|---|
| 1 | 31-96 | right | grasp, first carry, put down |
| 2 | 96-150 | left | pickup at 100, lift, start turning |
| 3 | 150-200 | both | turned to 169°; the right joins at 182 |
| 4 | 200-245 | both | the left regrasps at 207; put down by 231 |
| 5 | 245-318 | both | two-handed carry |
| 6 | 318-392 | both | carry, tilted to 67° |
| 7 | 392-485 | both | turned to 137°, put down |
| 8 | 485-545 | both | the fastest carry, 106° |
| 9 | 545-653 | both | put down, let go at 589, withdraw |

A hand the skill does not drive replays its retargeted motion, still
anchored. A skill succeeds when, at its last frame, the bottle has not been
lost and is following:

- where the person's bottle rests at that frame, it must also stand upright
  on the block;
- at frame 653 it must also be touched by no robot hand.

A chain episode succeeds only if all 9 skills do.

### Environment options

All of these are off by default, so earlier runs re-evaluate exactly as
before. This was checked on stored episodes: same lost frames, same returns.
They are `ArcticSequenceConfig` fields:

- `playback_max_speed`, `playback_max_turn_deg`, `playback_min_rate`
- `anchor_hands`
- `follow_mode: displacement`
- `grip_scale`, `grip_deadzone`
- `rewards.tracking`
- `finger_torque_limit`
- `active_sides`
- `forward_each_frame`: needed for exact snapshots
- `start_states`: a state bank

With slowed playback, the per-frame reward terms are scaled by the rate, so
they count per recorded frame. The observation gains each hand's squeeze and
the playback rate: 210 values. Each driven hand has 20 actions: 16 finger
residuals, 3 for the shift, 1 for the squeeze.

The tools, in `rl/`:

- `rl/chain.py`: chain episodes, state banks, parallel rollouts.
- `rl/train_chain.py`: the training driver.
- `rl/evaluate_chain.py`: the final test.
- Tests: `tests/test_arctic_chain.py`. These cover:
  - exact restores, including into the next skill's environment;
  - playback stepping and the squeeze;
  - anchors and displacement errors;
  - rest-end success;
  - banks and the driver's run states.

### The training driver

`python -m rl.train_chain` works skill by skill. For each skill it does three
things.

1. **Builds the state bank** (every skill but the first). It runs chain
   episodes through the skills already trained, using their chosen policies,
   for episode seeds 100-399 (training starts) and 60-79 (validation). It
   keeps the end states of the episodes that succeed.
   - It stops with a message if fewer than 10 reach the skill.
2. **Trains 3 SAC runs** in parallel: `rl.train_grasp` on a generated
   `train.yaml`.
   - Each run takes 300k steps with 4 environments and one update per
     environment step.
3. **Chooses a checkpoint** for each run on the validation seeds that reached
   the skill, then the best run (`done.json`).

Then it runs `rl.evaluate_chain` on the test seeds 80-99 against the replay
and the grip rule, with the same playback, anchors and success measure.

It can be stopped at any point and rerun. It skips finished skills, resumes
stopped runs from their newest checkpoint, and rebuilds nothing that exists.

`--single-grasps` also retrains the first grasp and the left pickup on their
own with the slip input (`output/rl/*_slip_seed_<n>`). This measures the slip
fix against the runs from before it.

Output, in `output/chain/`:

- `<skill>/bank.pkl` and `bank.json`: how many chain episodes reach the
  skill, and where the others failed;
- `<skill>/seed_<n>/`: each run, with `train.log`;
- `<skill>/done.json`;
- `driver.log` and `progress.json`;
- `evaluation/summary.json`, plus videos with `--video SEED`.

### Training on a remote machine (e.g. Vast.ai)

The simulation runs on CPU. On CPU alone, the bottleneck is the SAC updates.
Measured on this PC (skill 3, 40 actions, 4 environments, one update per
environment step):

- before learning starts, 105 steps/s;
- once the updates start, 19 steps/s, because each update takes about 45 ms
  on CPU;
- so about 4.4 h per 300k-step run, and 30-40 h for the 9 skills on a
  similar CPU-only machine.

A GPU takes the updates off the CPU, so a run becomes limited by the
simulation. It should then be several times faster, perhaps 1-1.5 h per
skill, but that is not measured. `scripts/remote_setup.sh` installs CUDA torch
when `nvidia-smi` works, and `scripts/run_chain.sh` then puts the learners on
the GPU.

**Machine:** best is any single GPU with 16 or more vCPUs, 32 GB RAM and
20 GB of disk. Without a GPU, use 32 or more vCPUs.

- Each environment process and each learner uses about 0.7 GB. With the 3
  runs of a skill training at the same time, that is about 11 GB with 4
  environments per run.
- State banks and the evaluation use up to 24 processes.

**1. Pack the code and data on this PC** (Git Bash). This makes about 25 MB.

```bash
bash scripts/pack_training_bundle.sh
scp -P <port> fyp_training_bundle.tar.gz root@<host>:~/
```

**2. Set up on the remote machine.** This creates the virtual environment and
runs the tests.

```bash
mkdir -p ~/fyp && tar -xzf ~/fyp_training_bundle.tar.gz -C ~/fyp && cd ~/fyp
bash scripts/remote_setup.sh
```

**3. Train.** It runs in the background and survives logging out.

```bash
bash scripts/run_chain.sh --single-grasps
tail -f output/chain/driver.log
cat output/chain/progress.json
```

To stop everything (the driver and the runs it started): `bash scripts/stop_chain.sh`.
After a stop or a reboot, run `bash scripts/run_chain.sh` again, with the same options, to continue.

**4. Copy the results back** to this PC.

```bash
# on the remote machine: models, logs, choices and evaluation (not the banks)
tar --exclude='bank.pkl' -czf chain_results.tar.gz output/chain output/rl
# on this PC, in the project folder
scp -P <port> root@<host>:~/fyp/chain_results.tar.gz . && tar -xzf chain_results.tar.gz
```

**A quick plumbing check** before the full run takes a few minutes:

```bash
python -m rl.train_chain --upto 2 --steps 3000 --seeds-per-skill 1 --n-envs 2 \
  --bank-seeds 100-109 --validation-seeds 60-63 --test-seeds 80-81 \
  --checkpoint-frequency 1000 --min-bank-states 0 --output-dir output/chain_smoke
```

With 3000 steps the first skill is not learned, so this stops at skill 2's
bank, and says so. The driver was checked end to end on this PC with a toy
two-skill chain the replay can pass: bank, training, choice, next skill and
evaluation.

### Results

**Run 1 (2026-12-04, Vast.ai): skill 1 never learned to lift.**

- All 3 seeds stayed at 0% over 300k steps.
- Every episode was lost at frame ~51, as the person lifts the bottle. The
  pure replay is lost at the same frame.
- No chain episode reached skill 2, so the driver stopped there.
- The single grasps retrained with slip in the same run did learn:
  - first grasp: 93-97% in training;
  - left pickup: 96% on 1 of 3 seeds.

The cause was the reward, not the physics:

- A bottle glued to the replayed hand would follow the person's within about
  1 cm and 18°.
- The trained first-grasp policy still succeeds 10/10 at the chain's 0.93 N m
  finger torque.
- With the penalties of 0.2 per cm and 1.0 per radian, a bottle lifted half
  way returned about −25 and one left on the block at once about −5. The
  errors grow until the episode is lost anyway, so lifting part of the way
  only cost more. The policies learned to hold the bottle until the lift and
  then lose it.
- The squeeze made it worse: exploration noise always closed the fingers a
  little, because its negative half is cut off, and a squeeze of 0.3 already
  pushed the first grasp's bottle out.

Run 2 uses the tracking reward and the dead zone (factor 10).

**Run 2 (2026-12-04, Vast.ai, v2 rewards): skill 1 learned. The run was stopped during skill 2.**

- **Skill 1** went from 0% to 75-90% training success by about 260k steps,
  with episodes reaching the end of the window (frame 96).
- **The chosen run** is seed 0 at 260k: 90% success on the validation start
  states and held fraction 0.57.
- **On successful training episodes:**
  - the robot's bottle rose 0.82-0.84 of the person's lift, against 0.56-0.68
    for the old sequence policies;
  - it stayed about 3 cm from the person's path.
- **But the grasp was not firm.** The bottle turned 34-60° inside the hand,
  and only about 2 fingers touched it: a pivoting pinch, not a wrap. Held
  fraction was 0.17-0.44.
- **94% of chain episodes from frame 31 reached skill 2,** giving 281 start
  states.
- **Skill 2** was at 61-80% training success on all 3 seeds at about 157k
  steps. On its own, the left pickup learned on only 1 of 3 seeds. The run
  was stopped there on 2026-12-05 to train the bottle-general skills (next
  section). Its skill 1 policy is kept as the ketchup-only baseline.
- **The single grasps with slip**, on test seeds 80-99, each run at its
  checkpoint chosen on validation seeds 60-79:

  | Grasp | Seed 0 | Seed 1 | Seed 2 | Replay | Grip rule |
  |---|---|---|---|---|---|
  | First grasp | 100% | 100% | 100% | 0% | 0% |
  | Left pickup | 90% | 0% | 0% | 0% | 0% |

  The left pickup was learned on only 1 of 3 seeds.
- **What was kept** (`ketchup_chain_results.tar.gz`): logs, choices,
  evaluations and the chosen checkpoints. Rerun on Windows, the chosen skill 1
  policy scored 85% on the validation seeds (90% on the Linux instance): one
  of the 20 episodes differs, from platform differences in the physics.

## Bottle-General Skills (skills 1-2 on many bottles)

Every policy above knows one bottle. Here the person's ketchup_grab_01 motion
stays the demonstration, and the robot carries it out on bottles of many
shapes and sizes:

- the right hand grasps, lifts, carries and puts down the bottle (skill 1,
  frames 31-96);
- then the left hand picks it up (skill 2, frames 96-150).

The tests use bottles never trained on, including real scanned ones. The
residual policy has to adapt the person's grasp to each shape with its finger
residuals, hand shift and squeeze. It also gets paid for a firm grip, not only
for success.

```bash
python -m simulation.bottles --list                                   # the bottle set
python -m rl.train_chain --config configs/bottle_chain_sac.yaml --output-dir output/bottle_chain
python -m rl.evaluate_chain --chain-dir output/bottle_chain --bottles test \
  --specialist output/chain/skill_1_first_carry/seed_0
```

### The bottles (`simulation/bottles.py`, `assets/bottles/`)

The set is generated once from seed 2026 and stored with its meshes, so every
machine uses the same bottles. Each generated family has 15 training, 3
validation and 3 test bottles.

| Family | Shape |
|---|---|
| `round` | circular body |
| `oval` | elliptical body, aspect 1.15-1.8 |
| `square` | rounded-rectangle body, superellipse exponent 3.5-6 |
| `scaled_ketchup` | the ARCTIC ketchup mesh stretched 0.75-1.3× along its axis and across each way (`ArcticObjectConfig.mesh_scale`) |

**Generated bodies:**
- 15-27 cm tall and 4.5-10 cm across each way;
- tapering above the shoulder (55-85% of the height) to a 1.0-2.0 cm neck,
  2-5 cm long, with a closed cap.

**Real test bottles:**
- the ARCTIC ketchup itself;
- three YCB scans (Calli et al., the YCB object and model set, CC BY 4.0;
  `google_16k` meshes), imported with `--import-ycb`:
  - `006_mustard_bottle`: 19 × 9.7 × 6.6 cm;
  - `021_bleach_cleanser`: 25 × 9.5 × 6.5 cm;
  - `022_windex_bottle`: 27 × 8.3 × 8.9 cm.

MuJoCo collides with each body's convex hull, which fills the windex
sprayer's overhang and the bleach bottle's grip.

**Conventions shared by every bottle.** It uses ARCTIC's object convention:
long axis +x, base at x = -height, top at 0, the thinner cross-section along
y, as for the ketchup. It stands where the person's ketchup stood at frame 0:
the same base centre on the same block, turned the same way.

**The person's motion on another bottle.** It is carried over rigidly
(`ObjectReference.for_object`): the person's virtual bottle starts at the new
bottle's rest pose and moves exactly as the ketchup did. The labels (holds,
rests, carries) are the person's.

**What the policy sees** (`observe_shape`): an 11-number shape descriptor, the
height plus the width and depth at 10, 30, 50, 70 and 90% of it.

### What changed in the environment (all off by default)

- **`bottles`, `bottle_split`, `bottle_split_seeds`, `bottle_id`:** each
  episode's bottle comes from, in order:
  - a state snapshot;
  - `reset(options={"bottle": id})`;
  - `bottle_id`;
  - a seeded draw from the split.

  Seeds 60-79 draw validation bottles and 80-99 test bottles, so checkpoint
  choice, skill 2's validation start states and the test all use bottles
  never trained on.
- **Switching bottles.** The scene switches with `ArcticGrabScene.set_object`,
  which rebuilds only the MuJoCo model, in about 0.1 s. Snapshots carry their
  bottle, so skill 2's start states keep the bottle skill 1 carried.
- **`rewards.in_hand`:** a positive reward per carried, followed frame,
  `(1 - drift/3 cm) * (1 - turn/25°)` for the steadiest gripping hand.
- **Rewards (v3):** `held` 2 (was 1) and `in_hand` 1, so a firm grip that
  follows earns about twice a pivoting pinch. Every per-frame term stays ≥ 0
  (the lesson of chain run 1).
- **The ketchup in the set** behaves exactly as the ketchup chain's
  environment (tested).

### Checks before training (2026-12-05)

Two scripted probes of skill 1 on 22 bottles: the ketchup, the 3 YCB scans,
the 12 test bottles, and the widest, thinnest, tallest and shortest training
bottles.

- **The approach doesn't knock bottles over.** Under the replay, the bottle
  moves 0.8-2.5 cm before the grasp (the ketchup 0.9 cm), the windex most. A
  palm-clearance offset for wide bottles is not needed.
- **Every bottle is lost where the ketchup is.** Under the replay, all are
  dropped at frames 51-53.
- **Fixed actions can't judge feasibility.** The probe replayed until frame 38
  or 44, then held one action: a hand shift of up to ±6 cm per axis, squeeze
  0.65 or 1. No such action carried any bottle through skill 1, the ketchup
  included, which RL solves 90% of the time. Every bottle lasted about as long
  as the ketchup (mean end frame 51-54).

So no bottle looks harder than the ketchup at this level. The real check is
RL, with success per family in `status_chain.sh`.

### Training and evaluation

**Training:**
- `configs/bottle_chain_sac.yaml`: the ketchup chain's settings for skills
  1-2, plus the bottle keys and the v3 rewards.
- 500k steps per run (a family of shapes instead of one bottle), 3 seeds per
  skill.
- On a fresh remote, after the setup above (bundle, `remote_setup.sh`):
  1. Unpack the ketchup chain's results into `~/fyp`, so the specialist is
     there for the comparison:
     ```bash
     tar -xzf ~/ketchup_chain_results.tar.gz -C ~/fyp
     ```
  2. Start training, then check on it:
     ```bash
     bash scripts/run_chain.sh --config configs/bottle_chain_sac.yaml --output-dir output/bottle_chain --n-envs 5
     bash scripts/status_chain.sh output/bottle_chain > /dev/null   # then open output/bottle_chain/status.txt (Ctrl+P in VS Code)
     ```
     The status shows success per bottle family as well.

**Evaluation.** At the end the driver evaluates every test bottle on test
seeds 80-99 (`evaluate_bottles: test`), against:
- the replay;
- the grip rule;
- the ketchup chain's skill 1 policy (`ketchup_only`, the specialist), if
  `output/chain/skill_1_first_carry/seed_0` is there.

It writes `output/bottle_chain/evaluation_bottles/summary.json`, per bottle,
per family and overall:
- chain success and first-skill success;
- on the successful episodes: held fraction, the bottle's largest turn in the
  hand, fingers in contact, and how much of the person's lift was made.

### Results (run of 2026-12-04/05, Vast.ai, RTX 3060, `--n-envs 5`)

**Training** took 4.5 h per skill at about 31 steps/s per run.

- **Skill 1:** only 1 of 3 seeds learned it well. The chosen run, seed 2 at
  480k steps, succeeded on 85% of the validation episodes, on bottles not
  trained on. The other seeds reached 35% and 0%.
- **69% of chain episodes reached skill 2,** giving 207 start states.
- **Skill 2:** all 3 seeds learned it. The chosen run, seed 2 at 360k,
  succeeded on 100% of the 17 validation start states.

**Test:** 16 bottles, seeds 80-99, 20 episodes each.

| Bottles | Chain (skills 1-2) | Skill 1 | Skill 2 (when reached) | Ketchup-only skill 1 | Replay / grip rule |
|---|---|---|---|---|---|
| ketchup | 80% | 90% | 89% | 90% | 0% |
| oval (3) | 63% | 78% | 81% | 0% | 0% |
| round (3) | 65% | 68% | 95% | 5% | 0% |
| square (3) | 52% | 68% | 76% | 2% | 0% |
| scaled ketchup (3) | 25% | 47% | 54% | 50% | 0% |
| YCB scans (3) | 17% | 43% | 38% | 3% | 0% |
| **all 16** | **47%** | **63%** | **74%** | **17%** | **0%** |

The YCB scans, chain and skill 1: mustard 35% and 55%, bleach 15% and 75%,
windex 0% and 0%.

- **From one demonstration to many bottles.** The ketchup-only policy works
  only on ketchup-like shapes: the ketchup 90%, the scaled ketchups 95%, 50%
  and 5%, every other family 0-15%. The bottle-general policy carries 63% of
  all test bottles and matches the specialist on the ketchup itself (90%).
  The replay and the grip rule never succeed.
- **The hardest bottles are the tallest and widest.**
  - The 26.5-27 cm bottles (scaled_ketchup_19 and 20, windex) and the 9.6 cm
    wide square_20 are the weakest; training covered 15-27 cm.
  - The windex is dropped in 17 of 20 episodes. Its convex hull fills the
    sprayer head.
- **Most skill 1 failures are the put-down, not the carry.** Of 119 failures,
  81 carried the bottle to frame 96 but did not set it down upright on the
  block near the person's spot. 38 dropped it, 17 of those the windex.
- **The grip is still not firm.**
  - On successful skill 1 episodes: held 0.17, the bottle turns 44° in the
    hand, 2.3 fingers.
  - The ketchup-only policy, on the bottles it carries: held 0.52, 35°.
  - Skill 2: held 0.05, 59°.
  - The `held` 2 and `in_hand` 1 rewards did not change the pinch. One likely
    reason: `in_hand` pays nothing once the bottle has turned more than 25°,
    so a policy that already pivots gets no signal to stop.

Results kept locally: `bottle_chain_results.tar.gz` (logs, choices, the chosen
checkpoints, both evaluations), unpacked into `output/bottle_chain`.

### Bottle chain v2: firmer grip and upright put-down (`configs/bottle_chain_v2_sac.yaml`)

**Diagnosis of the first chain's chosen skill 1 policy:**
- **On its successful carries, the bottle slides more than it turns.**
  - It slides a median 5.9 cm in the hand and turns 20°.
  - 77% of gripped carry frames are past the 3 cm drift limit; 37% are past
    the 25° limit.
  - Both limits are first passed about 6 frames after the grip.
  - The linear `in_hand` reward pays nothing past either limit, on 78% of
    frames, so nothing pointed to a firmer grip.
  - Drift is measured at the centre of mass, so a pivot also shows up as
    drift.
- **More fingers didn't help.** Successful carries with about 3 fingers turn
  a little less than those with 2 (39° against 46°) but are held firmly no
  more often (0.17).
- **Failed put-downs.** Of 83 carried-but-failed episodes (a rerun on the 16
  test bottles):
  - 37 stood on the block but tilted past 15°;
  - 29 were still held just above the block;
  - 12 were both;
  - 5 were off the person's path.

  The person's bottle rests from frame 78, so the last 18 frames of skill 1
  are the put-down.

**Changes (v4 rewards):**
- **`firmness: exp`.** `in_hand` pays `exp(-drift / 6 cm - turn / 50°)`, so
  less slide or turn pays at any amount. Weight 2 (was 1).
- **`rewards.put_down` 2 (new).** Each frame the person's bottle rests after
  their carry, while the robot follows, it pays `exp(-tilt / 15°)` if the
  robot's bottle is on the block.
- **Warm start (`sac.init_from`, per skill `init_from`).**
  - Each skill's 3 runs begin from the first chain's chosen policy: its
    actor, critics, entropy coefficient and observation normalisation.
  - The first steps act with that policy, and the actor waits 20k steps
    (`actor_learning_starts`) while the critics learn the new rewards.
  - 300k steps per run.
- **The final test also replays the first chain** (`--compare
  output/bottle_chain`, as `previous`) on the same bottles and seeds.
- **New episode metrics:** `final_tilt_deg` and `final_on_block`. The status
  shows each run's lost share; the other failures are put-downs.

**Check before training.** The first chain's skill 1 policy was run under the
v2 rewards, 120 episodes on validation bottles:
- `in_hand` follows the firm-hold share (correlation 0.77 on successes): 31
  per episode when held ≥ 0.3, 20.5 when held < 0.1.
- `put_down` pays 12.8 per success and 7.2 per carried-but-failed episode.
  An upright put-down could earn up to about 36.

**Attempt 1 (2026-12-05 06:27 UTC) collapsed when the actor was released;
stopped at about 120k steps.**

| Training steps | Success | Lost |
|---|---|---|
| 0-20k (actor frozen) | 55-66% | 6-12% |
| 20-30k (released) | 10-17% | 62-65% |
| 100-120k | 27-55% | 26-31% |

On successful episodes the grip never improved: held 0.13-0.17 and turn
50-54°, against 0.20 and 46° at the start.

The checkpoints show the cause, the entropy coefficient. While the actor was
frozen, nothing balanced its automatic tuning, and Adam walked it from
0.0135 to 0.0001 by 20k. The released actor lost its incentive to explore
and over-committed to inaccurate value estimates. The coefficient then
overshot to 0.035-0.039.

**Fix (attempt 2):**
- `entropy_learning_rate_scale: 0` (new, `ResidualSAC`): the coefficient
  stays at the source's value for the whole fine-tuning.
- `actor_learning_rate_scale: 0.2`: the released actor learns at a fifth of
  the rate, so the critics keep up.

```bash
bash scripts/run_chain.sh --config configs/bottle_chain_v2_sac.yaml --output-dir output/bottle_chain_v2 --n-envs 5
```
It needs `output/bottle_chain` (the first chain's chosen runs) and
`output/chain/skill_1_first_carry/seed_0` (the ketchup-only policy) on the
machine.

### v2 results (attempt 2, 2026-12-05, Vast.ai, RTX 3060, `--n-envs 5`)

**Training** took 2.5 h for skill 1 and 2.7 h for skill 2: 300k steps per run,
at about 31 steps/s. The entropy coefficient stayed at the source's value in
every checkpoint (0.0135 for skill 1, 0.0236 for skill 2).

Releasing the actor at 20k still cost success for a while, about half as
much as in attempt 1. The runs then climbed past where they had started:

| Skill 1 training (3 seeds) | Success | Lost | Held, on successes |
|---|---|---|---|
| 0-20k (actor frozen) | 58-64% | 9-10% | 0.19-0.20 |
| 20-30k (released) | 30-40% | 33-41% | 0.15-0.19 |
| 140-160k | 60-67% | 16-21% | 0.18-0.20 |
| 280-300k | 72-74% | 4-11% | 0.23-0.26 |

Skill 2 went the same way: 69-73% success while frozen, 52-66% just after the
release, 62-84% at the end. With the coefficient fixed, the remaining dip
probably comes from the critics, still adjusting to the new rewards, steering
the released actor.

- **Skill 1: all 3 seeds learned it.**
  - Validation success 90%, 90% and 95% (v1: 85%, 35%, 0%).
  - Each seed chose one of its last checkpoints (260-300k).
  - The chosen run, seed 0 at 300k, has validation held 0.29 (v1: 0.24).
- **77% of chain episodes reached skill 2** (v1: 69%), giving 232 start
  states.
- **Skill 2:** the chosen run, seed 0 at 260k, succeeded on 94% of the 18
  validation start states. Seed 1 chose 20k, the v1 policy unchanged.

**Test:** the same 16 bottles and seeds 80-99 as v1. v1 was replayed on them
(`previous`), so there are 320 paired episodes. v1's numbers in brackets:

| Bottles | Chain (skills 1-2) | Skill 1 | Skill 2 (when reached) |
|---|---|---|---|
| ketchup | 95% (80%) | 95% (90%) | 100% (89%) |
| oval (3) | 73% (63%) | 80% (78%) | 92% (81%) |
| round (3) | 72% (65%) | 72% (68%) | 100% (95%) |
| square (3) | 63% (52%) | 73% (68%) | 86% (76%) |
| scaled ketchup (3) | 45% (25%) | 75% (47%) | 60% (54%) |
| YCB scans (3) | 28% (17%) | 42% (43%) | 68% (38%) |
| **all 16** | **59% (47%)** | **70% (63%)** | **84% (74%)** |

The YCB scans, chain and skill 1: mustard 45% and 70%, bleach 40% and 50%,
windex 0% and 5%. On every test bottle the ketchup-only policy (17% overall),
the replay (0%) and the grip rule (0%) score as before.

- **The gain holds on paired episodes** (exact McNemar test):
  - chain: 78 episodes succeed only with v2, 39 only with v1 (p = 0.0004);
  - skill 1: 69 against 46 (p = 0.04).
- **The grip is firmer, but still not firm.**
  - On skill 1 successes, held rose from 0.17 to 0.28 (median 0.16 to 0.32),
    and the median in-hand turn fell from 41° to 36°.
  - On the 155 episodes where both succeeded: 0.29 against 0.17.
  - Grip force (58 N) and fingers in contact (2.4) are the same, so it is
    not a harder squeeze.
  - It is still well short of the ketchup-only policy on its own bottles
    (0.52).
  - Skill 2 is unchanged: held 0.05, median turn 53° (v1: 60°).
- **Fewer drops, but the put-down is still the main failure.** Skill 1
  failures fell from 119 to 96:
  - dropped: 38 to 24;
  - carried but not set down upright on the block: 81 to 72. Of these, 41
    were tilted on the block (v1: 44), 21 still held just above it (17), and
    10 tilted and off it (18).

  The `put_down` reward barely changed the put-down. The gain came from
  carrying more bottles to it.
- **Where v2 is worse:**
  - oval_19: chain 65% to 55%, skill 1 75% to 55%;
  - square_20: chain 15% to 10%.

  The windex is still dropped (14 of 20).

Results kept locally: `bottle_chain_v2_results.tar.gz` (logs with reward
terms, choices, the chosen checkpoints, both evaluations, and attempt 1's
training CSVs), unpacked into `output/bottle_chain_v2` and
`output/bottle_chain_v2_attempt1`.

## Clips: a video as a chain of one-hand skills (2026-12-07)

The v2 skills learned one person's motion (s01's ketchup_grab_01, frames 31-150). A new video
shows other motions, so its policies are trained on that video. The video is cut into a chain of
one-hand skills, each warm-started from v2.

### What was tried first: one general policy per hand

The aim was policies that need no training for a new video. They were trained on every person's
ARCTIC ketchup carries, with exact and video-estimated hands.

The demo set, the environment's demo mode and the general-policy tools are kept for future work:
- `simulation/demos.py`, `output/demos/demos.json`;
- `configs/general_carry_sac.yaml`;
- `rl/train_general.py`, `rl/evaluate_general.py`, `rl/finetune_demo.py`.

Results, all on test seeds 80-99:

| Policy | Episodes | Success |
|---|---|---|
| v2 specialists, zero-shot | s01's own segments, exact hands | right 70%, left 80% |
| v2 specialists, zero-shot | every other person's segments | 0% |
| v2 specialists, zero-shot | s01 with the estimated hands (wrist a median 6.4 cm off) | 0% |
| General right policy, 100k-step pilot | other people, and the validation person s07 | 0% |
| General right policy, 100k-step pilot | s01, exact hands | 74% → 10% (forgot it) |

On the other people, the v2 specialists also lose the bottle sooner than plain replay. The general
policy was dropped for the deadline (16 Dec).

### Windows (`simulation.demos.chain_windows`)

A clip is a span of one recording that starts with the bottle at rest. It may show:
- grasping, lifting, carrying and putting down with one hand;
- turning or tipping the bottle with one hand, up to upside down;
- handovers in the air.

It may not show two-hand holds or carries.

The bottle's carries are split where it changes hands:
- **Who has the bottle:** a hand that holds it alone for at least 20 frames. A shorter solo run, a
  touch or regrasp while the other hand holds, does not change who has it.
- **A handover:** the boundary sits at the middle of the frames between two hands' stretches.
- **A put-down:** the boundary is 14 frames after it, or 4 frames before the next hold if that is
  sooner (as the demo set's segments).

Window kinds:

| Kind | From | To |
|---|---|---|
| `carry` | rest | the put-down |
| `pickup` | rest | a handover |
| `receive` | a handover | a handover or the put-down |

A turn is a window with a large `tilt`.

Refused, with the frames named:
- both hands holding for more than 40 frames;
- a carry that no hand holds alone;
- a span that starts mid-carry.

Each window is a skill of a chain:
- **Active hand:** the hand that has the bottle; the other replays the person's.
- **Warm start:** v2's policy of its hand (skill 1 for the right, skill 2 for the left).
- **Training:** each skill starts from the previous skills' end states (state banks, `rl/chain.py`),
  so the handovers are trained across.
- **Environment:** demo mode fixed on the clip's recording and the window's segment
  (`demo_id`, `segment`).

```bash
python -m simulation.demos chain --demo s10_ketchup_grab_01 --span 33 280 --dry-run   # only the windows
python -m simulation.demos chain --demo s10_ketchup_grab_01 --span 33 280              # estimated hands
python -m simulation.demos chain --pair data/x.npz data/x.object.npy --span 30 400     # a new recording
python -m rl.train_chain --config output/clips/<clip>/chain_config.yaml --output-dir output/clips/<clip>/chain
bash scripts/run_clips.sh output/clips/<clip a> output/clips/<clip b>   # several at once, sharing the CPUs
```

`chain` writes two files:
- `<clip>/demos.json`: the recording, with the windows as its segments;
- `<clip>/chain_config.yaml`: v2's environment, rewards and SAC settings, with 2 runs of 150k steps
  per skill, checkpoints every 10k, bank seeds 100-299, and the test on the 16 test bottles.

By default each window may have up to 12 frames in which the video estimate lost its hand
(`--max-unreliable`); `--allow-unreliable` lifts the limit.

The ARCTIC clips (estimated hands, `output/clips/`):

| Clip | Windows | Largest turns | Handovers |
|---|---|---|---|
| s10 grab_01 33-280 (test person) | right pickup, left receive (puts down), right carry | 61°, 75° | 1 |
| s07 grab_01 26-323 | right carry, left pickup, right receive | 74°, 103° | 1 |
| s05 grab_01 269-676 (test person) | left pickup, then 4 receives | 180°, 125° | 4 |

In the windows with the largest turns, the video estimate loses the hand most often. The 103°,
141° and 170° windows of s07, s04 and s01 have 1, 4 and 11 interpolated frames.

## ARCTIC to Dex5 Retargeting

`retargeter/` turns ARCTIC hand-keypoint exports (such as
`data/ketchup_grab_01.npz`) into Dex5 joint commands for both hands. It reads
only that format: `right_gt_world` and `left_gt_world`, each (T, 21, 3)
keypoints in metres in the ARCTIC world frame (z up, 30 fps), OpenPose order
(wrist; thumb CMC, MCP, IP, tip; then MCP, PIP, DIP, tip of each finger).

| File | Contents |
|---|---|
| `retargeter/arctic_to_dex5.py` | the retargeter, its CLI and the overlay viewer |
| `retargeter/dex5_hand.py` | Dex5 URDF kinematics (batched), the robot's 21 keypoints, limits, finger-overlap check |
| `retargeter/h2_wrist.py` | Unitree H2 wrist: split of each hand pose into forearm pose and wrist angles |

```powershell
D:/Python313/python.exe -m retargeter.arctic_to_dex5 data\ketchup_grab_01.npz
D:/Python313/python.exe -m retargeter.arctic_to_dex5 data\ketchup_grab_01.npz --profile power
D:/Python313/python.exe -m retargeter.arctic_to_dex5 data\ketchup_grab_01.npz --play-only --viewer
D:/Python313/python.exe -m retargeter.arctic_to_dex5 data\ketchup_grab_01.npz --play-only --snapshot out.png --frame 60
```

Output in `output\keypoints\<sequence>\`, or `<sequence>_power\` for the power
profile (`--output-dir` to change). Per hand:

- `q_ref_sequence.npy` (T, 16): commanded joint angles, Dex5 command order
- `robot_base_pose.npy` (T, 4, 4): Dex5 base pose in the ARCTIC world
- `q_wrist_ref_sequence.npy` (T, 3): H2 wrist angles, within the joint limits
- `forearm_pose.npy` (T, 4, 4): the H2 forearm pose that carries the hand there
- `robot_keypoints.npy` (T, 21, 3) and `keypoint_error.npy` (T, 21): where the
  robot's keypoints are and how far each is from the person's
- `retarget_summary.json`: errors, constraint checks and settings of both hands

**Method.** Each hand's whole sequence is solved at once. The unknowns per
frame are the 16 joint angles and the 6-DoF pose of the Dex5 base in the world.
The robot is not scaled. The cost is the weighted squared distance between the
robot's 21 keypoints and the person's, compared in the world. It also has:

- **Palm orientation:** how far the robot's palm frame (across the knuckles,
  along the fingers, normal) is turned from the person's.
- **Finger clearance:** sample points along each pair of fingers' centre lines
  must stay a finger width (16.4 mm, measured from the link meshes) plus 5 mm
  apart. The weight rises during the solve: the fit settles first, then the
  fingers are pushed apart.
- **Joint speed:** each command's frame-to-frame change stays within its URDF
  velocity limit. A final pass clamps any remaining excess, so no command is
  ever faster than the limit.
- **Smoothness** of joints, position and rotation between frames, plus a small
  pull of the finger-spread joints towards 0.

Joint limits hold exactly, and the passive DIP joints follow their PIP joints
as on the hardware.

The limits come from the Dex5 URDF, which is byte-identical to Unitree's
release (`unitree_ros/robots/dexterous_hand_description/dex5_1`):

| Joints | Velocity limit |
|---|---|
| thumb | 4.18 rad/s |
| spread | 0.768 rad/s |
| MCP | 3.14 rad/s |
| PIP | 3.37 rad/s |
| DIP | 2.79 rad/s |

The effort is 0.93 N m for all joints. The right URDF leaves the ring and
little spread velocity and most efforts at 0. The mirrored left URDF gives
them, so they are taken from there.

The Dex5 is about 35% bigger than a human hand and differently proportioned.
All four fingers are 89 mm from knuckle to tip, against 60-76 mm for the
person, and the thumb is longer. Two profiles choose what to match:

| Keypoints | Robot point | precision (default) | power |
|---|---|---|---|
| fingertips | centre of the last link's end cap (from its STL) | 8 | 2 |
| knuckles (MCP) | finger pitch-joint origins | 0.3 | 3 |
| PIP / DIP, thumb MCP / IP | joint origins | 0.15 | 0.5 |
| thumb CMC | thumb base joint | 0.2 | 0.5 |
| wrist | behind the knuckle row, at the person's wrist distance | 0.3 | 1 |
| palm orientation | | 0.5 | 10 |

`precision` puts the robot fingertips on the person's, for pinches and
fingertip contact. `power` puts the palm and finger joints where the person's
are, for grasps held against the palm.

**H2 wrist.** The forearm moves freely, as an arm would carry it, and the
three wrist joints stay within their limits. Every Dex5 base pose is split
exactly into a forearm pose and wrist angles (`decompose_hand_poses`, solved
with L-BFGS). Of all exact splits it takes the one with the smoothest forearm
motion, with the wrist near mid-range. The hand always reaches its rotation,
and the forearm takes the slow turns.

**Results** on the sample data, in the world, at true size:

| Sequence | Profile | Hand | Worst fingertip median / p90 | Other keypoints | Palm angle | Finger overlap > 2 mm | Over speed |
|---|---|---|---|---|---|---|---|
| ketchup_grab_01 | precision | right | 4.5 / 7.5 mm | 15 mm | 7° | 0 frames | 0 |
| ketchup_grab_01 | precision | left | 6.3 / 12.1 mm | 17 mm | 10° | 0 | 0 |
| laptop_grab_01 | precision | right | 7.1 / 11.9 mm | 16 mm | 12° | 0 | 0 |
| laptop_grab_01 | precision | left | 6.9 / 11.8 mm | 17 mm | 12° | 0 | 0 |
| ketchup_grab_01 | power | right | 13.0 / 24.6 mm | 9 mm | 1.8° | 0 | 0 |
| ketchup_grab_01 | power | left | 17.3 / 32.0 mm | 10 mm | 2.1° | 0 | 0 |

**Comparison with the earlier versions:**

- The first version of this retargeter had no clearance, speed or palm terms.
  It reached 1.7-2.5 mm fingertips, but its fingers passed through each other
  in 31-81% of frames (up to 23 mm). Its spread joints also exceeded their
  speed limit in 15-29% of frames.
- The precision fingertip error is now higher because the person often holds
  neighbouring fingertips closer together than the robot can. The middle and
  ring fingertips are less than 20.4 mm apart in 30-50% of frames.
- The old MANO palm-fit retargeter missed the worst fingertip by 24-31 mm.

**Wrist results.** No frame reaches a wrist joint limit. The pitch stays
within ±29° (limit ±33°). The forearm turns at most about 60°/s (p99), while
the hand itself turns at 200-270°/s.

A sequence takes about 2-3 minutes per hand (`--iterations`, default 1500).

**Checking.** `--viewer` and `--snapshot` draw both Dex5 hands in the ARCTIC
world with the person's keypoints on top:

- red dots: the person's fingertips
- blue dots and lines: the person's other joints and bones
- translucent green halos: the Dex5 fingertips, so a matched fingertip is a red
  dot inside a green halo
- yellow dots: the Dex5's other keypoints

`--snapshot` shows each hand from the person's view and from the side.
`retarget_summary.json` reports the finger-overlap check (MuJoCo, link
meshes), speed violations, joints at their limits and the wrist range.

```python
from retargeter.arctic_to_dex5 import PROFILES, load_sequence, retarget_hand, add_wrist, summarize
from retargeter.dex5_hand import Dex5Hand

hands = load_sequence("data/ketchup_grab_01.npz")
result = retarget_hand(hands["right"], Dex5Hand("right"), PROFILES["precision"])
add_wrist(result)
print(summarize(result)["worst_tip_mm_median"])
```

Tests: `python -m unittest tests.test_arctic_to_dex5 tests.test_h2_wrist`.

## MuJoCo Dex5 q_ref Test

Use `mujoco_dex5_qref_test.py` to load either Dex5 URDF in MuJoCo and apply a 16-element `q_ref` (without `--q-ref` the hand is open). With `--simplified` it uses a temporary copy of the URDF with simple sphere geoms, for debugging model loading.

Apply the first frame of a retargeted sequence:

```powershell
D:/Python313/python.exe -m simulation.mujoco_dex5_qref_test --q-ref output\keypoints\ketchup_grab_01\right\q_ref_sequence.npy
```

Apply an explicit command vector:

```powershell
D:/Python313/python.exe -m simulation.mujoco_dex5_qref_test --urdf .\assets\robots\Dex5-1P\R\Dex5-URDF-R.urdf --q-ref "[0,0,0.5,0.4,0,0.6,0.5,0,0.6,0.5,0,0.6,0.5,0,0.6,0.5]"
```

Open the interactive MuJoCo viewer:

```powershell
D:/Python313/python.exe -m simulation.mujoco_dex5_qref_test --urdf .\assets\robots\Dex5-1P\R\Dex5-URDF-R.urdf --viewer
```
