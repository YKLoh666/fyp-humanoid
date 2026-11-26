# FYP Humanoid

## Standalone Dex5 Tactile Observations

The `tactile` package reads real MuJoCo finger-object contacts and produces
raw, processed, proprioceptive, object, and flattened observations. It has no
dependency on Gymnasium, Stable-Baselines3, SAC, TD3, DDPG, a policy, a reward,
or any other reinforcement-learning code.

Run the complete OakInk tactile demonstration from the repository root:

```powershell
D:/Python313/python.exe .\examples\test_dex5_tactile.py `
  --oakink-hand "D:\OakInk\hand_param.pkl" `
  --mano-root "D:\MANO"
```

Add `--viewer` to display the grasp and MuJoCo contact forces. Add
`--tactile-debug` to print per-finger tactile values. Tactile artifacts default
to `output/oakink_dex5_tactile/`:

- `tactile_observations.csv`: expanded human-readable values per physics step
- `tactile_observations.npz`: fixed-size numerical arrays and feature names
- `tactile_summary.json`: aggregate statistics, mapping, and reproducibility data
- `raw_contacts.jsonl`: optional, only with `--tactile-raw-contacts`

The existing evaluator can enable the same interface directly:

```powershell
D:/Python313/python.exe -m simulation.oakink_dex5_grasp_eval `
  --tactile-output-dir output\oakink_dex5_tactile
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
OakInk/MANO/Dex5 retargeting sequence and uses the existing PD controller:

```python
action = policy(observation)             # action in [-1, 1]^16
delta_q = action * delta_q_scale
q_target = clip(q_ref + delta_q, joint_lower, joint_upper)
# q_target is passed to the existing torque PD controller.
```

The policy does not create an absolute hand pose, command torque directly,
observe true object mass/friction, change initial geometry, add a wrist/arm,
or alter existing grasp success conditions. See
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

The project includes an optional Gymnasium/SB3 residual-control layer. It wraps
the existing OakInk/MANO retargeter, q-ref sequence, MuJoCo scene, tactile
reader, randomization sampler, support-release logic, base lift, and strict
grasp evaluator. The baseline evaluator remains available independently and
does not construct an SAC model.

The policy path is:

```text
fixed OakInk/MANO/Dex5 q_ref
  + tactile/proprioception/object observations
  -> SAC action in [-1, 1]^16
  -> delta_q = action * delta_q_scale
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

### RL Observation

The default flat observation is fixed and finite:

```text
54 tactile
48 robot state: q, q_dot, torque
32 retargeting: q_ref, q_error
14 object state
148 total values
```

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
and time-limit truncation. Existing evaluator predicates remain authoritative;
the RL layer does not relax success criteria.

### Train SAC

Use a saved baseline q-ref sequence to guarantee fair comparison and avoid
retargeting again during training:

```powershell
# Integration smoke run; 20 steps is not a trained grasp policy.
D:/Python313/python.exe -m rl.train_sac `
  --config configs\residual_sac.yaml `
  --q-ref-path output\baseline_tactile_5\q_ref_sequence.npy `
  --output-dir output\rl\residual_sac_smoke `
  --total-timesteps 20 `
  --simplified
```

For a real-scene run, omit `--simplified` and begin with the fixed curriculum:

```powershell
D:/Python313/python.exe -m rl.train_sac `
  --config configs\residual_sac.yaml `
  --q-ref-path output\baseline_tactile_5\q_ref_sequence.npy `
  --output-dir output\rl\residual_sac_fixed_seed_0 `
  --curriculum-stage fixed
```

The curriculum stages are `fixed`, `friction`, `mass`, and `friction_mass`.
Important SAC parameters, control decimation, residual scale, reward weights,
and randomization ranges live in [configs/residual_sac.yaml](configs/residual_sac.yaml).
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

## OakInk to Dex5 Physics Grasp Evaluation

The end-to-end evaluator loads an OakInk MANO pose, retargets it with the
existing `Dex5Retargeter`, drives the Dex5 through MuJoCo torque actuators, and
tests whether a dynamic bottle remains grasped after its temporary support is
removed.

The default paths match the current Windows setup:

- OakInk parameters: `D:\OakInk\hand_param.pkl`
- MANO models: `D:\MANO\MANO_RIGHT.pkl` and `MANO_LEFT.pkl`
- Dex5 model: `assets/robots/Dex5-1P/R/Dex5-URDF-R.urdf`

Run the complete headless evaluation from the repository root:

```powershell
D:/Python313/python.exe -m simulation.oakink_dex5_grasp_eval
```

Open the passive MuJoCo viewer with contact points and contact forces enabled:

```powershell
D:/Python313/python.exe -m simulation.oakink_dex5_grasp_eval --viewer
```

The supplied `hand_param.pkl` is one static grasp pose. The evaluator therefore
uses a smooth open-to-`q_ref` target ramp for the closing phase. Files with a
leading frame dimension are replayed frame by frame. In both cases, every final
finger target comes from:

```text
OakInk MANO parameters
  -> MANO vertices
  -> palm and fingertip landmarks
  -> Dex5Retargeter.retarget(...)
  -> 16-element q_ref
  -> full 20-joint target, including passive DIP coupling
  -> torque-limited PD control
  -> MuJoCo contact dynamics
```

The first three MANO pose values are the global hand orientation. Since this is
a fixed-base grasp experiment, that root rotation is removed by default while
the 45 articulation values are preserved. A neutral MANO pose is then aligned
to the open Dex5 landmarks with a similarity transform. Use
`--keep-global-orient` or `--calibration none` to disable these steps for data
that is already expressed in the Dex5 palm frame.

Pose parsing is shape based:

- 48 values or `16 x 3`: MANO axis-angle
- 64 values or `16 x 4`: quaternions
- Quaternion order defaults to WXYZ; use `--quat-order xyzw` when required
- A 48-value pose explicitly labeled as quaternion data is rejected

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
`SceneConfig.hand_quaternion`; it is independent of OakInk MANO root pose,
finger retargeting, and finger joint conventions. The bottle remains at its
unchanged world pose `(0.01, 0.035, 0.01)`. The default hand position is
`(-0.080, 0.005, 0.018)` so the bottle preserves its original Dex5-local grasp
offset `(-0.008, 0.090, 0.030)` after the required $180^\circ$ roll about the
palm normal. No approach phase or object repositioning is added.

### Physical protocol

The production grasp-lift scene adds one optional prismatic degree of freedom:
`dex5_base_lift_joint`. It is a world-Z slide joint on an unrotated lift
carriage that carries the existing Dex5 base; it is not a wrist, arm, H1, or
second robot. The evaluator enables this base lift by default and drives its
MuJoCo motor with force-limited, gravity-compensated PD control. The target is
zero through `GRASPING`, ramps at `--base-lift-speed` only after a valid grasp,
and remains at the configured height during `HOLDING`.

The controller writes motor forces to `data.ctrl`; it never writes finger,
hand-base, or bottle `qpos` during an episode. The bottle is a free body with
mass, inertia, friction, gravity, and collision geometry. Its free-joint pose
is initialized once and never updated after reset.

A broad static support keeps the bottle stationary while a static MANO grasp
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

Joint tracking error, actuator saturation, joint-limit contact, normal and
tangential force, per-finger contacts, bottle pose and velocity, and contact
locations are recorded. Tracking error caused by the bottle physically
blocking a finger is reported as a warning rather than invalidating an
otherwise stable grasp.

Outputs are written to `output/oakink_dex5_grasp_eval/` by default:

- `q_ref_sequence.npy`: retargeted 16-joint commands
- `grasp_metrics.csv`: time-series physics and controller metrics
- `grasp_summary.json`: configuration, thresholds, final status, and reason

Useful experiment controls include:

```powershell
D:/Python313/python.exe -m simulation.oakink_dex5_grasp_eval `
  --oakink-hand D:\OakInk\hand_param.pkl `
  --mano-root D:\MANO `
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
physical conditions. OakInk-to-MANO-to-Dex5 retargeting runs once before the
trial loop, and the exact resulting `q_ref_sequence.npy` is reused for every
trial. Each trial creates a fresh MuJoCo model and data instance.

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
baseline before execution. The OakInk/MANO/Dex5 retargeting sequence is built
once outside the trial loop, and the same frame sequence and SHA-256 identity
are recorded for every condition. Only the sampled finger-bottle sliding
friction and bottle mass vary during a trial.

```powershell
# Inspect one reproducibly sampled friction-and-mass condition in MuJoCo.
D:/Python313/python.exe -m simulation.oakink_dex5_grasp_eval `
  --trials 1 --seed 42 --randomization friction,mass `
  --friction-min 0.5 --friction-max 1.2 `
  --mass-min 0.05 --mass-max 0.10 `
  --viewer
```

```powershell
# Deterministic baseline: current scene configuration, no sampling.
D:/Python313/python.exe -m simulation.oakink_dex5_grasp_eval `
  --trials 1 --seed 42 --randomization none `
  --output-dir output\baseline_grasp

# Friction only: mass remains 0.060 kg.
D:/Python313/python.exe -m simulation.oakink_dex5_grasp_eval `
  --trials 100 --seed 42 --randomization friction `
  --friction-min 0.5 --friction-max 1.2 `
  --output-dir output\friction_robustness

# Mass only: sliding friction remains the baseline 1.2.
D:/Python313/python.exe -m simulation.oakink_dex5_grasp_eval `
  --trials 100 --seed 42 --randomization mass `
  --mass-min 0.05 --mass-max 0.10 `
  --output-dir output\mass_robustness

# Friction and mass together. Start with five trials when tuning.
D:/Python313/python.exe -m simulation.oakink_dex5_grasp_eval `
  --trials 5 --seed 42 --randomization friction,mass `
  --friction-min 0.5 --friction-max 1.2 `
  --mass-min 0.05 --mass-max 0.10 `
  --tactile-observation-interval 20 `
  --output-dir output\randomized_grasp_5
```

Use `--tactile-output-dir` to choose a dedicated unified experiment root. It
also remains compatible with the single-trial tactile flow:

```powershell
D:/Python313/python.exe -m simulation.oakink_dex5_grasp_eval `
  --oakink-hand "D:\OakInk\hand_param.pkl" `
  --mano-root "D:\MANO" `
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

Run the focused parser and physics tests with:

```powershell
D:/Python313/python.exe -m unittest tests.test_oakink_sequence tests.test_dex5_physics_scene -v
```

## MANO to Dex5 Retargeting

The Dex5 retargeting entry point is
`retargeter/dex5_retargeting.py`. It implements this path:

```text
Human MANO vertices (778 x 3, any position / orientation / hand size)
  -> five fingertip points and five rigid palm landmarks (thumb base + knuckles)
  -> similarity fit of the palm landmarks onto the Dex5 thumb/finger base joints
     (gives the rotation, translation and human-to-robot scale)
  -> fingertip targets in the Dex5 base frame
  -> bounded optimiser over the Dex5 URDF forward kinematics
  -> 16-element Dex5 q_ref, plus the Dex5 base pose that overlays the human palm
```

Robot quantities are expressed in the URDF root link `base_link00`: fingers
point along +y, the index finger is on the +x side, and the palm faces +z on
the right hand (-z on the left hand). The Dex5 fingertip is the end of the last
phalanx, measured from the tip-link mesh, not the origin of the last joint.

`RetargetingResult` also reports `tip_errors` (metres per finger), `scale`,
`alignment_rmse`, `human_to_robot` (4x4, maps any MANO point into the Dex5 base
frame) and `robot_base_pose` (pose of the Dex5 base in the MANO/world frame).

### Checking the retargeter

```powershell
D:/Python313/python.exe -m retargeter.verify_dex5_retargeting `
  --oakink-hand "D:\OakInk\hand_param.pkl" --mano-root "D:\MANO" `
  --snapshot output\retarget_overlay.png
```

The script prints PASS/FAIL for: forward kinematics against MuJoCo, a
round-trip from known joint angles, invariance to moving/rotating/resizing the
human hand, the palm fit and per-finger error for the given hand, and the
flat-hand/fist behaviour. `--viewer` opens MuJoCo with the human hand (blue),
the fingertip targets (red) and the Dex5 fingertips (green) in one scene. Use
`--mano-obj <file.obj>` for a MANO vertex OBJ and `--side left` for the left
hand. Add `--oakink-dir <folder> --limit 200` to retarget many OakInk grasps and
print the error distribution with the best, median and worst grasp. Unit tests: `python -m unittest tests.test_dex5_retargeting`.

Fingertip errors of several millimetres on a real grasp are expected: the Dex5
fingers are all the same length and can only spread by 22 degrees, so targets
of the short human little finger and of converging curled fingers are not
always reachable.

### Retargeting a 21-keypoint sequence

`retargeter/keypoints_to_dex5.py` retargets a `pose.npz` hand pose sequence
(`<side>_pose_local` with shape `(T, 21, 3)` in metres, OpenPose/MediaPipe joint
order, plus `<side>_valid`) for one or both hands:

```powershell
D:/Python313/python.exe -m retargeter.keypoints_to_dex5 `
  --pose "D:\download\s02_phone_use_01_view0\pose.npz" `
  --output-dir output\keypoints\s02_phone_use_01_view0
```

Each hand gets a folder with `q_ref_sequence.npy` `(T, 16)`,
`retarget_losses.npy`, `valid.npy` and `source_frames.npy`; a
`retarget_summary.json` is written beside them. Frames where the hand was not
detected are filled by interpolation (`--missing drop` leaves them out). The
keypoints are averaged over 5 frames and each frame is pulled towards the
previous one so the motion is smooth (`--filter-window`, `--smooth-weight`).
Add `--viewer` to play the result on the Dex5 in MuJoCo (both hands, or one with
`--side`). The human keypoints are drawn on top of the robot: blue skeleton, red
fingertips (the targets) and green Dex5 fingertips; `--no-keypoints` hides them.
`--play-only` shows the saved sequences without retargeting again, and
`--snapshot out.png --snapshot-frame 300` writes one overlay frame to a PNG.

The Dex5 URDFs are stored at:

- `assets/robots/Dex5-1P/R/Dex5-URDF-R.urdf`
- `assets/robots/Dex5-1P/L/Dex5-URDF-L.urdf`

Run a synthetic smoke test with the right hand:

```powershell
D:/Python313/python.exe .\retargeter\dex5_retargeting.py --urdf .\assets\robots\Dex5-1P\R\Dex5-URDF-R.urdf --steps 250
```

Run with a MANO OBJ frame from HRDexDB:

```powershell
D:/Python313/python.exe .\retargeter\dex5_retargeting.py --urdf .\assets\robots\Dex5-1P\R\Dex5-URDF-R.urdf --mano-obj <path-to-mano-frame.obj>
```

The output `q_ref` is ordered by the resolved Dex5 command joints:

```text
thumb:  joint ids 11, 12, 13, 14
index:  joint ids 21, 22, 23
middle: joint ids 31, 32, 33
ring:   joint ids 41, 42, 43
little: joint ids 51, 52, 53
```

For the four non-thumb fingers, the final URDF joint (`24`, `34`, `44`, `54`) is treated as passive and set inside FK as `0.83 * PIP` rather than included in the 16-element command vector.

## MuJoCo Dex5 q_ref Test

Use `mujoco_dex5_qref_test.py` to load either Dex5 URDF in MuJoCo and apply a 16-element `q_ref`. The script creates a temporary MuJoCo-safe copy of the URDF with simple sphere geoms, so it works even when the referenced STL mesh folder is not present.

Generate a synthetic retargeted `q_ref` and apply it to the right hand:

```powershell
D:/Python313/python.exe -m simulation.mujoco_dex5_qref_test --urdf .\assets\robots\Dex5-1P\R\Dex5-URDF-R.urdf
```

Apply an explicit command vector:

```powershell
D:/Python313/python.exe -m simulation.mujoco_dex5_qref_test --urdf .\assets\robots\Dex5-1P\R\Dex5-URDF-R.urdf --q-ref "[0,0,0.5,0.4,0,0.6,0.5,0,0.6,0.5,0,0.6,0.5,0,0.6,0.5]"
```

Open the interactive MuJoCo viewer:

```powershell
D:/Python313/python.exe -m simulation.mujoco_dex5_qref_test --urdf .\assets\robots\Dex5-1P\R\Dex5-URDF-R.urdf --viewer
```
