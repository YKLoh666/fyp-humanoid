# Dex5 Residual RL Interface

This note records the verified interfaces used by the residual RL layer. The
adapter does not replace OakInk, MANO, the Dex5 retargeter, MuJoCo, tactile
calculation, PD control, or the strict grasp evaluator.

## Existing Interfaces

| Interface                  | Implementation                         | Verified value                                                                                                                                                                                          |
| -------------------------- | -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| OakInk loader              | `retargeter/oakink_to_dex5.py`         | `hand_param.pkl` to MANO frames                                                                                                                                                                         |
| MANO conversion            | `retargeter/oakink_to_dex5.py`         | MANO model vertices and landmarks                                                                                                                                                                       |
| Retargeter                 | `retargeter/dex5_retargeting.py`       | 16-element `q_ref`, radians                                                                                                                                                                             |
| Command order              | `Dex5Kinematics.command_joint_names`   | `Yaw_11R`, `Roll_12R`, `Pitch_13R`, `Pitch_14R`, `Roll_21R`, `Pitch_22R`, `Pitch_23R`, `Roll_31R`, `Pitch_32R`, `Pitch_33R`, `Roll_41R`, `Pitch_42R`, `Pitch_43R`, `Roll_51R`, `Pitch_52R`, `Pitch_53R` |
| Joint limits               | `Dex5Kinematics.lower/upper`           | URDF limits selected through command indices                                                                                                                                                            |
| Scene / physics            | `simulation/dex5_physics_scene.py`     | fresh MuJoCo model/data per episode, 1 ms timestep                                                                                                                                                      |
| Controller                 | `Dex5PhysicsScene.apply_pd_control`    | 16-command target to torque-limited PD controls                                                                                                                                                         |
| Tactile                    | `tactile/dex5_tactile.py`              | real `mj_contactForce`, finger-to-bottle contacts only                                                                                                                                                  |
| Tactile / proprio / object | `Dex5TactileSensor`                    | 54 / 80 / 14 values, 148 combined                                                                                                                                                                       |
| Success logic              | `simulation/oakink_dex5_grasp_eval.py` | existing support release, lift, hold, drift, penetration predicates                                                                                                                                     |
| Randomization              | `sample_randomized_trial_specs`        | deterministic `np.random.default_rng(seed)`, mass/friction once per episode                                                                                                                             |

Default RL decimation is 20. MuJoCo remains at 1 kHz and policy control is 50
Hz. The policy never observes true mass or friction.

## Residual Action

```text
action in [-1, 1]^16
delta_q = action * delta_q_scale
q_target = clip(q_ref + delta_q, q_lower, q_upper)
q_target -> existing PD controller -> MuJoCo
```

`delta_q_scale` defaults to `0.08 rad`. Both the nominal `q_ref` used for a
command and the next observed `q_ref` are saved in episode logs.

## Observation And Ablations

Default flat observation: 148 finite values.

```text
54 tactile
48 robot state: q, q_dot, torque
32 retargeting: q_ref, q_error
14 object state
```

Dict mode selectively enables tactile, proprioception, retargeting, object,
and optional controller telemetry. The optional 34-value controller group is
16 applied-target tracking errors, 16 joint-limit proximities, saturation
fraction, and limit-hit fraction. It is disabled by default.

## Episode Protocol

`Dex5ResidualGraspEnv.reset()` creates a fresh scene, tactile sensor, and
optional logger. It samples mass/friction once, preserves initial hand/bottle
geometry and q-ref, then follows the current protocol:

```text
GRASPING -> LIFTING -> HOLDING -> SUCCESS
```

Existing predicates authorize support release and determine hard failures. The
object is not teleported; lift is the existing world-Z base motor. Physical
success/failure returns `terminated=True`; the Gym time limit returns
`truncated=True`.

## Reward

Weights live in `ResidualRewardWeights` and `configs/residual_sac.yaml`.

```text
positive: safe multi-finger/thumb contact, force quality, stability,
          physical lift progress, stable-lift success
negative: slip, pre-lift object motion, tracking error, residual magnitude and
          change, torque, joint limits, excess force, penetration, failures,
          and time limits
```

`info["reward_terms"]` exposes the full decomposition each control step.
Penetration is both penalized and passed to the existing hard-failure logic.

## Artifacts

```text
output/rl/<experiment>/
  config.json / config.yaml
  q_ref_sequence.npy
  model/sac_final.zip
  normalization/vecnormalize.pkl
  training/reward_terms.csv
  training/episodes.csv
  episodes/episode_XXXX/              # optional detailed artifacts
```

Paired evaluation writes baseline and residual rows with equal test seed,
q-ref hash, sampled mass, and sampled friction checks before comparison.
