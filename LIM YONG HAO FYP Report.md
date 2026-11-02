**Characterising and Stabilising Monocular 3D Hand Pose Estimation for Dexterous Hand Teleoperation: A Joint Evaluation of Accuracy, Latency, Occlusion Robustness and Temporal Stability**

By

Lim Yong Hao

![][image1]

FACULTY OF COMPUTING AND  
INFORMATION TECHNOLOGY

TUNKU ABDUL RAHMAN UNIVERSITY OF MANAGEMENT AND TECHNOLOGY  
KUALA LUMPUR

ACADEMIC YEAR  
2025/26

Characterising and Stabilising Monocular 3D Hand Pose Estimation for Dexterous Hand Teleoperation: A Joint Evaluation of Accuracy, Latency, Occlusion Robustness and Temporal Stability

By

Lim Yong Hao

Supervisor: Assoc. Prof. Ts. Dr Yu Yong Poh

A project report submitted to the  
Faculty of Computing and Information Technology  
in partial fulfillment of the requirement for the  
Bachelor in Data Science (Honours).

Faculty of Computing and Information Technology  
Tunku Abdul Rahman University of Management and Technology  
Kuala Lumpur

**Copyright by Tunku Abdul Rahman University of Management and Technology.**  
All rights reserved. No part of this project documentation may be reproduced, stored in retrieval system, or transmitted in any form or by any means without prior permission of Tunku Abdul Rahman University of Management and Technology.

**Declaration**

The project submitted herewith is a result of my own efforts in totality and in every aspect of the project works. All information that has been obtained from other sources had been fully acknowledged. I understand that any plagiarism, cheating or collusion or any sorts constitutes a breach of TAR University rules and regulations and would be subjected to disciplinary actions.

![][image2]

\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_

Lim Yong Hao

Bachelor in Data Science (Honours)

    ID: 25WMR09602

**Abstract**

This is a **one-page** summary of the project (without any subheading) of usually not more than **300 word**s. It is often used to help the reader to quickly ascertain the documentation’s purpose. Like all summaries, abstract covers the main points of a piece of writing that includes the field of study, problem statement, methodology adopted, research process, conclusion and planning of the project work, etc. It helps readers understand the project by acting as a pre-reading outline of key points.

The contents that you may include in an abstract are as follows:

**\*Purpose**:\* Describes the main purpose of carrying the project, i.e. to justify the existence of the project by stating the existing problem to be solved. Explain why it is necessary to solve it and how the project contributes to the solution.

**\*Scope**:\* This covers areas or size of the project in terms of function and features of the system, modules or sub-modules involved, and functional areas covered in an organization.

**\*Methodology**:\* To describe the methodology, tools, techniques and models that are used throughout the project.

**\*Testing criteria used**:\* To describe the various assessment areas this project has undergone.

**\*Results and Conclusion**:\* To brief the outcome, strengths and weakness of the system or the entire project.

Note: Your abstract SHOULD NOT have bullet points or headings according to the contents listed above. Refer to abstracts of research papers for examples of abstracts.

**Acknowledgement**

I would like to express my deepest gratitude to my supervisor, Assoc. Prof. Ts. Dr Yu Yong Poh, for his invaluable guidance and expertise throughout this project. His insights greatly shaped this work and made its completion possible. I am also grateful to the Centre for Business Incubation and Entrepreneurial Ventures (CBIEV) for providing the essential computing resources required for this research.

Additionally, I extend my heartfelt thanks to my family and friends for their unwavering support and motivation. Their continuous encouragement inspires me as I pursue my long-term career goals.

**Table of Contents**

**[1 Introduction 2](#1-introduction)**

[1.1 Background of the Study 2](#1.1-background-of-the-study)

[1.1.1 The Vision-Based Teleoperation Pipeline 2](#1.1.1-dexterous-robotic-grasping)

[1.2 Problem Statement, Aim, and Objectives 3](#1.2-problem-statement,-aim,-and-objectives)

[1.2.1 Problem Statement 3](#1.2.1-problem-statement)

[1.2.2 Aim 4](#1.2.2-aim)

[1.2.3 Statement of Contribution 4](#1.2.3-statement-of-contribution)

[1.2.4 Research Questions 5](#1.2.4-research-questions)

[1.2.5 Objectives 5](#1.2.5-objectives)

[1.3 Note on Human-Relevant Operating Points 6](#1.3-research-significance)

[1.4 Project Scope 6](#1.4-project-scope)

[1.4.1 In Scope 6](#1.4.1-in-scope)

[1.4.2 Out of Scope 6](#1.4.2-out-of-scope)

[1.4.3 Occlusion criterion (for Objective 3\) 7](#1.4.3-experimental-constraints)

[1.4.4 Latency measurement protocol (for Objective 1\) 7](#heading=h.hm55t8f3trw5)

[1.4.5 Data Used 7](#heading=h.1izsnaqvc7hb)

[1.5 Chapter Summary and Evaluation 8](#1.5-chapter-summary-and-evaluation)

[**2 Literature Review 11**](#2-literature-review)

[2.1 Monocular 3D Hand Pose and Mesh Estimation 11](#2.1-dexterous-robotic-grasping)

[2.1.1 Lightweight Landmark-Based Pipelines 11](#heading=h.ipchj3tbnck4)

[2.1.2 Transformer-Based Hand Mesh Reconstruction 12](#heading=h.mbfkt2ejf2iz)

[2.1.3 Implications for Baseline Selection 12](#heading=h.5h1jqdwnlqn0)

[2.2 Datasets, Evaluation Conventions, and Hand Representation 14](#2.2-human-hand-representation-and-motion-retargeting)

[2.2.1 Benchmark Datasets and What They Measure 14](#2.2.1-mano-hand-model)

[2.2.2 Kinematic Representation of Hand Configuration 15](#2.2.2-human-to-robot-motion-retargeting)

[2.3 Temporal Stability and Teleoperation Requirements 15](#2.3-human-hand-object-interaction-datasets)

[2.3.1 Jitter and Temporal Refinement in Pose Estimation 15](#2.3.1-oakink-dataset)

[2.3.2 Human Tolerance to Latency and Jitter in Related Teleoperated Settings 17](#2.3.2-mano-based-representation-of-oakink-data)

[2.3.3 Requirements Imposed by Teleoperation Systems 17](#2.3.3-limitations-of-human-demonstration-data)

[2.3.4 Gap Analysis 17](#heading=h.a0hza81drghn)

[2.4 Chapter Summary and Evaluation 19](#2.4-physics-based-robotic-grasping)

# **3 Methodology** {#3-methodology}

This chapter describes the experimental methodology used to test whether tactile-informed residual reinforcement learning improves the physical grasp performance of a Dex5-1P hand over motion retargeting alone. The methodology retains an existing OakInk/MANO-to-Dex5 retargeter, evaluates all controllers in MuJoCo, and compares controllers under matched initial conditions and physical parameters.

## **3.1 Research Design and Overall Approach** {#3.1-research-design-and-overall-approach}

This project uses an empirical, quantitative, paired-comparative design. The independent variables are the controller and the episode-level physical conditions. The principal controller comparison is between a retargeting-only baseline and a trained residual Soft Actor-Critic (SAC) policy. Friction and object mass are varied in controlled experiments to measure physical robustness.

The OakInk hand parameter file is processed into a MANO hand representation and supplied to the existing Dex5 retargeter. The retargeter produces a fixed reference sequence, $q_{\text{ref}}$. This sequence is generated before reinforcement learning begins, recorded with a SHA-256 identifier, and reused unchanged for baseline and residual-policy episodes. SAC therefore does not learn a complete grasp posture from scratch; it learns a bounded correction to the given reference.

```text
OakInk hand_param.pkl
  ↓
MANO hand representation
  ↓
Existing Dex5 motion retargeter
  ↓
Fixed q_ref sequence
  ↓
Baseline: q_ref → PD controller → MuJoCo → grasp evaluation

Fixed q_ref + tactile / proprioception / object state
  ↓
SAC policy → Δq
  ↓
q_target = clip(q_ref + Δq, joint limits)
  ↓
PD controller → MuJoCo → grasp evaluation
```

The comparison is paired by evaluation seed. For each seed, both controllers receive the same $q_{\text{ref}}$, initial hand-object geometry, sampled friction, sampled object mass, success criteria, and MuJoCo configuration. Consequently, differences in the paired results can be attributed to the control strategy rather than to a different retargeted grasp or physical trial.

## **3.2 System Requirements** {#3.2-system-requirements}

### **3.2.1 Functional Requirements** {#3.2.1-functional-requirements}

Table 3.1 Functional requirements

| ID   | Requirement                                                                                                              |
| ---- | ------------------------------------------------------------------------------------------------------------------------ |
| FR1  | The system shall load OakInk hand parameters or a previously saved retargeted reference sequence.                        |
| FR2  | The system shall construct the MANO hand representation required by the existing retargeting pipeline.                   |
| FR3  | The system shall generate finite Dex5 reference trajectories, $q_{\text{ref}}$, using the existing retargeter.           |
| FR4  | The system shall execute the fixed $q_{\text{ref}}$ sequence in the MuJoCo Dex5 grasp environment.                       |
| FR5  | The system shall simulate object contact, contact forces, friction, gravity, and object mass.                            |
| FR6  | The system shall obtain simulated tactile/contact observations.                                                          |
| FR7  | The system shall obtain robot proprioceptive and object-state observations.                                              |
| FR8  | The system shall randomise selected physical parameters once per episode.                                                |
| FR9  | The system shall map a SAC action to a bounded residual joint correction, $\Delta q$.                                    |
| FR10 | The system shall apply $q_{\text{target}}=\operatorname{clip}(q_{\text{ref}}+\Delta q)$ using Dex5 command-joint limits. |
| FR11 | The system shall evaluate grasp, lift, hold, success, and failure according to predefined physical criteria.             |
| FR12 | The system shall record controller, contact, object, and outcome metrics for each episode.                               |

### **3.2.2 Non-Functional Requirements** {#3.2.2-non-functional-requirements}

Table 3.2 Non-functional requirements

| ID   | Requirement                        | Rationale                                                                                                       |
| ---- | ---------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| NFR1 | Reproducibility                    | Configurations, seeds, $q_{\text{ref}}$ identity, checkpoints, and evaluation outputs must be retained.         |
| NFR2 | Deterministic seeding              | A specified seed must reproduce the episode-level randomisation and permit paired comparisons.                  |
| NFR3 | Finite observations and actions    | The environment rejects NaN or infinite observations and actions before they enter SAC or MuJoCo.               |
| NFR4 | Action-space consistency           | SAC actions remain in $[-1,1]^{16}$ and are mapped consistently to joint residuals.                             |
| NFR5 | Simulation stability               | Joint limits, torque limits, PD gains, a fixed physics timestep, and a fixed solver configuration are enforced. |
| NFR6 | Modularity                         | Retargeting, simulation, observation, SAC, evaluation, and logging are separate modules.                        |
| NFR7 | Computational feasibility          | The system uses a single MuJoCo environment and an MLP SAC policy suitable for the available workstation.       |
| NFR8 | No privileged physics observations | Sampled friction and mass are used for simulation and reporting but are not provided directly to the policy.    |

### **3.2.3 Requirements Traceability Matrix** {#3.2.3-requirements-traceability-matrix}

Table 3.3 Requirements traceability matrix

| Requirement(s)      | Objective      | Research question | Experiment                                             |
| ------------------- | -------------- | ----------------- | ------------------------------------------------------ |
| FR1-FR4, FR11-FR12  | Objectives 1-2 | RQ1               | Retargeting-only replay and grasp evaluation           |
| FR5, FR8, FR11-FR12 | Objectives 2-3 | RQ2               | Friction and mass robustness experiments               |
| FR6-FR10, FR12      | Objectives 4-5 | RQ3               | Paired baseline versus residual-SAC evaluation         |
| FR6-FR7, FR12, NFR8 | Objectives 4-5 | RQ4               | Observation ablation and metric comparison             |
| NFR1-NFR7           | Cross-cutting  | RQ1-RQ4           | Training, held-out testing, and reproducibility checks |

## **3.3 System Architecture** {#3.3-system-architecture}

### **3.3.1 Data Input Module** {#3.3.1-data-input-module}

The input module loads OakInk `hand_param.pkl` data when retargeting is required. For reproducible reinforcement-learning experiments, it can instead load a precomputed $q_{\text{ref}}$ sequence. The saved sequence is preferable for controller comparison because it removes retargeting variation from individual episodes.

### **3.3.2 MANO Processing Module** {#3.3.2-mano-processing-module}

The MANO processing module reads the human hand pose and associated representation from OakInk. It produces the human hand state needed by the existing retargeting implementation, including the articulated pose used to reconstruct hand geometry and kinematic landmarks.

### **3.3.3 Dex5 Retargeting Module** {#3.3.3-dex5-retargeting-module}

The retargeting module maps the human representation to the Dex5 command-joint space. The implemented residual environment validates that every frame has the same finite command-vector size. For the implemented Dex5-1P configuration, this is a 16-dimensional command vector:

$$
q_{\text{ref}} \in \mathbb{R}^{16}.
$$

The sequence and its retargeting loss are retained as metadata. The residual policy does not call, tune, or replace this module during an episode.

### **3.3.4 Physics Simulation Module** {#3.3.4-physics-simulation-module}

The physics module creates a fresh MuJoCo scene for each episode. It contains the Dex5-1P hand, a cylindrical bottle-shaped grasp object, gravity, a temporary support, collision geometry, contact friction, and a movable hand base for the lift phase. MuJoCo provides the contact and dynamics state used by the controller and evaluator.

### **3.3.5 Tactile Observation Module** {#3.3.5-tactile-observation-module}

The tactile module derives simulated tactile/contact features from MuJoCo contacts. Its flattened representation has 54 values. The features describe finger contact, normal and tangential interaction forces, contact-related geometry, and contact/slip information. These are simulated contact-derived observations, not measurements from physical tactile sensors.

### **3.3.6 Proprioceptive Observation Module** {#3.3.6-proprioceptive-observation-module}

The proprioceptive module provides measured command-joint positions $q$, joint velocities $\dot q$, and applied joint torques. The retargeting view additionally provides the current $q_{\text{ref}}$ and joint error $q_{\text{ref}}-q$. Together these features allow the policy to reason about the difference between commanded, nominal, and achieved hand states.

### **3.3.7 Residual SAC Module** {#3.3.7-residual-sac-module}

The SAC module receives the configured observation vector and returns a normalised 16-dimensional action. The environment converts the action into $\Delta q$, clips the corrected target to command-joint limits, and passes the target to the existing PD controller. SAC therefore operates above the torque controller rather than learning direct torques.

### **3.3.8 Grasp Evaluation Module** {#3.3.8-grasp-evaluation-module}

The shared grasp evaluator implements a physical phase machine: `GRASPING`, `LIFTING`, `HOLDING`, `SUCCESS`, and `FAILED`. It evaluates contact quantity and distribution, thumb contact, normal force, support release, lift height, stable hold duration, object velocity, drift, rotation, penetration, and hard failures such as the object touching the floor or escaping the hand.

### **3.3.9 Logging and Evaluation Module** {#3.3.9-logging-and-evaluation-module}

The logging module records episode seeds, sampled physics values, $q_{\text{ref}}$ SHA-256 identity, phase reached, success or failure reason, rewards, contact statistics, object motion, residual magnitude, torque, tracking error, joint-limit events, and penetration events. CSV and JSON summaries are produced for each controller, together with a seed-by-seed paired comparison.

The complete architecture is therefore:

```text
OakInk / saved q_ref → MANO processing → Dex5 retargeting → fixed q_ref
              │
       ┌──────────────────────────────┴─────────────────────────────┐
       │                                                            │
      Retargeting baseline                                      Residual SAC policy
       │                                              tactile + proprioception + object
       │                                                            │
        q_target = q_ref                                           Δq = scale(a)
       │                                                            │
       └──────────────────── q_target = clip(q_ref + Δq) ──────────┘
              ↓
               PD controller
              ↓
               MuJoCo physics
              ↓
              contact/object state → evaluation and logging
```

## **3.4 Dataset and q_ref Preparation** {#3.4-dataset-and-q_ref-preparation}

### **3.4.1 OakInk Data Selection** {#3.4.1-oakink-data-selection}

The source demonstration is an OakInk hand-parameter file, `hand_param.pkl`, supplied through the experiment configuration. Its purpose is to provide the human grasp pose that the existing pipeline converts into a Dex5 reference. The exact source path, pose format, quaternion convention, frame stride, frame limit, retargeting steps, learning rate, smoothing weight, and calibration setting are saved in the experiment configuration.

### **3.4.2 MANO Parameter Processing** {#3.4.2-mano-parameter-processing}

The OakInk pose representation is interpreted by the MANO model to reconstruct the human hand state. The processing stage resolves the configured pose format and quaternion order, extracts the relevant frame sequence, and derives the hand geometry and target fingertip information required by the retargeter. The project uses MANO as an intermediate representation; it does not train a new MANO model.

### **3.4.3 Dex5 Retargeting** {#3.4.3-dex5-retargeting}

For each processed human frame, the existing Dex5 retargeter optimises a feasible joint configuration in the 16-command-joint space. The resulting reference is stored with its source frame index, target fingertip information, and retargeting loss. Smoothing is configured with a weight of $0.001$ in the supplied configuration to discourage discontinuous reference motion while retaining the demonstrated grasp structure.

### **3.4.4 q_ref Validation** {#3.4.4-q_ref-validation}

Before SAC training, $q_{\text{ref}}$ is validated by checking that all frames have a common 16-value finite shape and that the corresponding scene command limits match this dimension. The sequence is examined for continuity, retargeting loss, and fingertip correspondence, then replayed without residual actions in MuJoCo. The replay supplies the RQ1 baseline and reveals whether the human-derived motion is physically executable before learning is introduced.

### **3.4.5 Fixed q_ref Experimental Protocol** {#3.4.5-fixed-q_ref-experimental-protocol}

The same fixed retargeted sequence is used for the retargeting-only baseline, zero-residual baseline, and trained residual SAC controller. Friction and mass randomisation do not trigger a new retargeting result. This is essential: randomisation tests whether the same nominal grasp can be corrected under changing physical conditions rather than conflating changes in physics with changes in $q_{\text{ref}}$.

## **3.5 MuJoCo Physics Environment** {#3.5-mujoco-physics-environment}

### **3.5.1 Dex5 Robot Model** {#3.5.1-dex5-robot-model}

The environment uses the right-hand Dex5-1P URDF model. The hand has 16 command joints for this implementation. A movable base is enabled so that, after a valid grasp is formed, the hand can perform a controlled vertical lift while the object support is released.

### **3.5.2 Grasp Object Model** {#3.5.2-grasp-object-model}

The grasp object is a cylindrical bottle model with radius $0.024$ m, height $0.120$ m, and nominal mass $0.060$ kg. One object is present per episode. The single-object setting provides a controlled experiment for hand-level grasping rather than a claim of general performance over arbitrary object categories.

### **3.5.3 Initial Hand and Object Configuration** {#3.5.3-initial-hand-and-object-configuration}

The nominal initial hand position is $(-0.080, 0.005, 0.018)$ m, with WXYZ hand quaternion $(0.5,-0.5,-0.5,-0.5)$. The bottle begins at $(0.010, 0.035, 0.010)$ m with identity orientation. This geometry remains fixed across paired comparisons. The support plane and object support provide a repeatable starting condition until grasp criteria permit support release.

### **3.5.4 Contact and Friction Model** {#3.5.4-contact-and-friction-model}

Hand collision geoms use elliptic friction cones and MuJoCo contact dynamics. The nominal friction tuple is $(1.2, 0.02, 0.001)$, while the episode-level sliding-friction value may be sampled from $[0.5,1.2]$ for randomised conditions. Contact metrics include total normal and tangential force, contact count, per-finger contact, thumb contact, maximum penetration, floor contact, support contact, and contact locations.

### **3.5.5 Gravity, Timestep and Solver Configuration** {#3.5.5-gravity-timestep-and-solver-configuration}

Gravity is set to $-9.81$ m/s$^2$. MuJoCo uses an `implicitfast` integrator, Newton solver, elliptic cone model, timestep $0.001$ s, and 100 solver iterations. Joint damping is $0.05$ and armature is $0.001$. These settings are fixed for an experiment and written to its saved configuration.

### **3.5.6 PD Control** {#3.5.6-pd-control}

The SAC policy produces position corrections, not torques. Each target passes through the existing torque-limited PD controller:

```text
q_target → PD position/velocity error control → joint torque → MuJoCo physics
```

The configured gains are $K_p=8.0$ and $K_d=0.30$, with an actuator torque limit of $0.1$. This preserves a clear control hierarchy: the retargeter supplies nominal joint positions, SAC supplies corrections, and the PD layer translates position targets into simulation torques.

## **3.6 Tactile and Proprioceptive Observation Design** {#3.6-tactile-and-proprioceptive-observation-design}

### **3.6.1 Tactile Observation** {#3.6.1-tactile-observation}

The 54-dimensional tactile observation is calculated from the current MuJoCo contact state. It includes per-finger contact information, normal and tangential force features, contact geometry, and slip-related indicators. Slip scoring uses contact and motion evidence, with configured thresholds of $0.05$ m/s linear speed, $1.0$ rad/s angular speed, friction ratio $0.9$, and displacement $0.03$ m.

### **3.6.2 Proprioceptive Observation** {#3.6.2-proprioceptive-observation}

For 16 command joints, proprioception includes $q$, $\dot q$, and torque, giving $48$ values. The retargeting view includes $q_{\text{ref}}$ and $q_{\text{error}}=q_{\text{ref}}-q$, giving a further $32$ values. Optional controller telemetry can report target-tracking error, joint-limit proximity, actuator saturation, and joint-limit hits; it is not included in the default observation.

### **3.6.3 Object State Observation** {#3.6.3-object-state-observation}

The 14-dimensional object-state observation represents the bottle position and orientation together with linear and angular velocity and displacement-related state. It provides the information needed to distinguish a static, stable object from an object that is moving, rotating, or escaping the hand.

### **3.6.4 Observation Space** {#3.6.4-observation-space}

The default flat observation is 148-dimensional:

$$
54\;\text{tactile} + 48\;(q,\dot q,\tau) + 32\;(q_{\text{ref}},q_{\text{error}}) + 14\;\text{object} = 148.
$$

The environment verifies that every observation is finite and conforms to its Gymnasium observation space. Dictionary observations can be used for ablations, but the default SAC experiment uses the 148-value flat vector.

## **3.7 Residual SAC Methodology** {#3.7-residual-sac-methodology}

### **3.7.1 RL Problem Formulation** {#3.7.1-rl-problem-formulation}

At control step $t$, the observation $o_t$ contains tactile, proprioceptive, retargeting, and object-state features. SAC selects a continuous action:

$$
a_t \in [-1,1]^{16}.
$$

The environment maps the action to a residual correction using $\Delta q_{\text{scale}}=0.08$ radians:

$$
\Delta q_t = 0.08a_t,
$$

$$
q_{\text{target},t}=\operatorname{clip}(q_{\text{ref},t}+\Delta q_t,q_{\text{lower}},q_{\text{upper}}).
$$

This bounded formulation ensures that SAC corrects the reference within the physical command range instead of generating an unconstrained grasp.

### **3.7.2 SAC Agent** {#3.7.2-sac-agent}

The controller uses Stable-Baselines3 SAC with an MLP policy and two hidden layers of 256 units. SAC uses an actor to produce continuous actions and critics to estimate action values. It is an off-policy method: transitions are stored in a replay buffer and sampled for learning, while entropy regularisation encourages exploration. The configured learning rate is $3\times10^{-4}$, replay-buffer size is 100,000, batch size is 256, discount factor is $0.99$, target-update coefficient is $0.005$, and entropy coefficient and target entropy are automatically tuned.

### **3.7.3 Action Mapping** {#3.7.3-action-mapping}

Before conversion, each SAC action is clipped to $[-1,1]$. Multiplication by the fixed $0.08$ rad scale produces $\Delta q$. The environment records the residual norm and maximum residual magnitude, allowing the report to show how strongly the learned policy intervenes relative to the retargeted reference.

### **3.7.4 Joint-Limit Handling** {#3.7.4-joint-limit-handling}

The target is clipped using the lower and upper command-joint limits resolved from the Dex5 URDF. The reward also penalises measured joints and targets that approach their limits, and the evaluator records joint-limit events. This provides both preventive clipping and a learning signal against unnecessarily unsafe configurations.

### **3.7.5 Control Decimation** {#3.7.5-control-decimation}

One RL action is held for 20 MuJoCo physics substeps. With the $0.001$ s timestep, the nominal control interval is $0.020$ s, corresponding to 50 Hz. The current $q_{\text{ref}}$ frame is held during these substeps, then the replay schedule advances. For multi-frame references, the next frame is selected at the configured replay frequency of 20 Hz; for a single reference pose, the hand closes smoothly over one second before the reference is held. This makes the timing of the residual action and reference advancement explicit and repeatable.

### **3.7.6 Reward Function** {#3.7.6-reward-function}

The reward is the sum of contact-quality, stability, and task-progress terms minus safety and effort penalties:

$$
\begin{aligned}
r ={}& r_{\text{contact}}+r_{\text{thumb}}+r_{\text{force}}+r_{\text{stability}}+r_{\text{lift}}\\
&-r_{\text{slip}}-r_{\text{motion}}-r_{\text{tracking}}-r_{\text{residual}}-r_{\text{smoothness}}\\
&-r_{\text{torque}}-r_{\text{limits}}-r_{\text{penetration}}-r_{\text{excess force}}+r_{\text{terminal}}.
\end{aligned}
$$

Contact reward encourages sufficient distinct-finger contact after the object support is released; thumb reward encourages a thumb contribution. Force-quality reward is largest near the configured 5 N total normal-force target, while excessive force above the 16 N soft limit is penalised. Stability reward favours low object linear and angular velocity. Lift progress rewards upward displacement after grasp establishment.

Slip score, object motion during the grasp phase, tracking error, residual magnitude, and changes between consecutive residuals are penalised. Torque, joint-limit proximity, penetration, and excessive force are also penalised. Configured weights are 0.25 contact, 0.10 thumb contact, 0.20 force quality, 0.25 stability, 2.0 lift progress, and 20.0 terminal success. Failure, penetration, and truncation are weighted by 10.0, 4.0, and 2.0 respectively. All weights are saved with the experiment to make results interpretable.

### **3.7.7 Episode Termination** {#3.7.7-episode-termination}

Episodes terminate when the physical state machine reports `SUCCESS` or `FAILED`. Success requires a valid grasp, support release, lift completion, a lifted object, and stable holding for the required duration. Failure includes object-floor contact, falling below the floor, escaping the hand, excessive penetration, or a phase-specific grasp/lift/hold failure. The configured maximum episode length is 1,000 control steps. Reaching this time limit is reported separately as `truncated = True`, while `terminated = True` denotes a physical success or failure. This distinction prevents time limits from being misreported as physical failures.

## **3.8 Physical Randomization and Curriculum** {#3.8-physical-randomization-and-curriculum}

### **3.8.1 Friction Randomization** {#3.8.1-friction-randomization}

In the friction condition, sliding friction is sampled uniformly from $[0.5,1.2]$ at reset. This tests whether the controller can maintain a grasp when tangential resistance is lower or higher than the nominal condition.

### **3.8.2 Object Mass Randomization** {#3.8.2-object-mass-randomization}

In the mass condition, bottle mass is sampled uniformly from $[0.05,0.10]$ kg at reset. This changes the gravitational load while retaining the same geometry and reference grasp.

### **3.8.3 Episode-Level Randomization** {#3.8.3-episode-level-randomization}

Friction and mass are sampled once per episode and remain fixed during its physics steps. The sampled values are logged but excluded from the SAC observation. This avoids an unrealistic policy that solves the task simply by reading privileged simulator parameters and ensures that conditions are stable within an episode.

### **3.8.4 Fixed Curriculum** {#3.8.4-fixed-curriculum}

Training can be run under four fixed curriculum stages:

```text
Stage 1: fixed physics
Stage 2: friction randomization
Stage 3: mass randomization
Stage 4: friction and mass randomization
```

Each stage is selected explicitly by configuration. The curriculum does not modify $q_{\text{ref}}$; it increases only the physical uncertainty faced by the residual controller.

## **3.9 Experimental Design** {#3.9-experimental-design}

### **3.9.1 RQ1 — Baseline Retargeting Performance** {#3.9.1-rq1-baseline-retargeting-performance}

RQ1 evaluates the replay chain OakInk $\rightarrow$ MANO $\rightarrow q_{\text{ref}} \rightarrow$ Dex5. The zero-residual controller executes $q_{\text{ref}}$ through the PD controller in nominal MuJoCo physics. Success rate, grasp completion, lift success, hold duration, contact measures, penetration, tracking error, and failure reasons establish the physically executable performance of retargeting alone.

### **3.9.2 RQ2 — Robustness to Physical Variation** {#3.9.2-rq2-robustness-to-physical-variation}

RQ2 evaluates the retargeting-only baseline across fixed, friction-only, mass-only, and joint friction-plus-mass conditions. Each condition uses the same $q_{\text{ref}}$ and fixed geometry. Dependent variables include success rate, stable hold duration, slip rate, object displacement, object rotation, lift height, normal force, and failure-reason distribution.

### **3.9.3 RQ3 — Residual SAC Improvement** {#3.9.3-rq3-residual-sac-improvement}

RQ3 compares the baseline with the trained SAC policy:

```text
Baseline: q_ref → PD → MuJoCo
Proposed: q_ref + SAC residual → PD → MuJoCo
```

Evaluation uses held-out seeds under matched physics. The main dependent measure is grasp success rate, supported by stable hold duration, object stability, slip, tracking error, torque, and residual magnitude. The paired CSV verifies that friction, mass, and $q_{\text{ref}}$ identity are the same for every matched seed.

### **3.9.4 RQ4 — Tactile and Proprioception Contribution** {#3.9.4-rq4-tactile-and-proprioception-contribution}

RQ4 is addressed through observation ablation where training resources permit:

```text
A. Retargeting only
B. Residual RL with proprioception and retargeting features
C. Residual RL with tactile/contact features
D. Residual RL with tactile + proprioception + retargeting + object state
```

All variants use the same SAC algorithm, action scale, reference sequence, physics conditions, training budget, and held-out seeds. The comparison reports whether tactile information produces improvements beyond proprioception alone. If all four variants cannot be completed, this is reported as a limitation rather than inferred from the full-observation result.

## **3.10 Evaluation Metrics** {#3.10-evaluation-metrics}

Table 3.4 Evaluation metrics

| Metric                                     | Purpose                                      | Research question(s) |
| ------------------------------------------ | -------------------------------------------- | -------------------- |
| Grasp success rate                         | Main end-to-end physical performance measure | RQ1-RQ4              |
| Stable hold duration                       | Stability after lifting                      | RQ1-RQ4              |
| Slip rate and duration                     | Reliability under contact disturbance        | RQ2-RQ4              |
| Object displacement and rotation           | Object stability                             | RQ1-RQ4              |
| Maximum lift height and lift success       | Completion of the lift task                  | RQ1-RQ4              |
| Contact count, finger count, thumb contact | Grasp establishment and distribution         | RQ1-RQ4              |
| Normal and tangential contact force        | Contact quality                              | RQ1-RQ4              |
| Joint tracking error                       | Fidelity of PD execution                     | RQ1-RQ4              |
| Mean and maximum $\Delta q$                | Magnitude of learned intervention            | RQ3-RQ4              |
| Mean and maximum torque                    | Control effort                               | RQ3-RQ4              |
| Joint-limit and penetration events         | Safety and physical validity                 | RQ1-RQ4              |
| Failure-reason distribution                | Failure analysis                             | RQ1-RQ4              |

## **3.11 Baseline and Comparative Evaluation** {#3.11-baseline-and-comparative-evaluation}

### **3.11.1 Retargeting-Only Baseline** {#3.11.1-retargeting-only-baseline}

The retargeting-only baseline sets the action vector to zero, so $\Delta q=0$ and $q_{\text{target}}=q_{\text{ref}}$. It provides the direct answer to whether the existing retargeted motion is physically sufficient.

### **3.11.2 Zero-Residual Baseline** {#3.11.2-zero-residual-baseline}

The baseline is executed inside the same Gymnasium residual environment used by SAC. It therefore has identical PD control, q-ref replay, contact evaluation, randomisation, and episode termination logic. Only the action is fixed at zero.

### **3.11.3 Trained Residual SAC** {#3.11.3-trained-residual-sac}

The trained model receives the normalised evaluation observation and predicts a deterministic action. The saved VecNormalize state is loaded alongside the SAC checkpoint to ensure that the policy receives observations in the scale used during training.

### **3.11.4 Paired Evaluation Protocol** {#3.11.4-paired-evaluation-protocol}

For every evaluation seed, both controllers are run with the same $q_{\text{ref}}$, initial geometry, friction, mass, physics settings, and success thresholds. Training seeds are 0-79 and held-out test seeds are 80-99. The evaluation command checks that requested test seeds belong to the configured test range and writes per-controller outputs plus a paired comparison table.

## **3.12 Training and Testing Procedure** {#3.12-training-and-testing-procedure}

### **3.12.1 SAC Training Procedure** {#3.12.1-sac-training-procedure}

```text
Initialise MuJoCo environment
  ↓
Load fixed q_ref sequence
  ↓
Reset episode-level physical randomisation
  ↓
Observe tactile, proprioceptive, retargeting, and object state
  ↓
SAC predicts Δq and the environment executes q_target
  ↓
Calculate reward and evaluate physical phase
  ↓
Store transition in replay buffer and update SAC
  ↓
Repeat for the configured number of timesteps
```

The default configuration trains for 10,000 timesteps after 1,000 learning-start steps, with one gradient step per environment step. Observation normalisation is enabled; reward normalisation is disabled.

### **3.12.2 Model Saving** {#3.12.2-model-saving}

Training stores periodic checkpoints every 5,000 steps and saves the final SAC model, VecNormalize state, experiment configuration, retargeting metadata, and reference sequence information. These artifacts ensure that the trained policy is tied to the exact observation and physics configuration under which it learned.

### **3.12.3 Policy Inference** {#3.12.3-policy-inference}

During evaluation, the trained SAC checkpoint and observation-normalisation state are loaded. The policy produces $\Delta q$ during a new episode, but no learning, replay-buffer update, or policy update occurs. Inference is therefore distinct from training:

```text
Load trained SAC model → new episode → fixed q_ref + current observation → Δq
```

### **3.12.4 Held-Out Test Seeds** {#3.12.4-held-out-test-seeds}

The test seeds 80-99 are separated from the training seeds 0-79. This separation prevents the reported comparison from reusing the configured training seeds and supports a clearer estimate of performance under unseen randomised episodes.

## **3.13 Tools, Frameworks and Hardware** {#3.13-tools-frameworks-and-hardware}

Table 3.5 Tools, frameworks, and hardware

| Category                  | Technology                      |
| ------------------------- | ------------------------------- |
| Programming language      | Python 3.13                     |
| Human-hand representation | MANO                            |
| Demonstration source      | OakInk                          |
| Robot model               | Unitree Dex5-1P right-hand URDF |
| Retargeting               | Existing Dex5 retargeter        |
| Physics simulation        | MuJoCo                          |
| RL environment interface  | Gymnasium                       |
| RL algorithm              | Stable-Baselines3 SAC           |
| Numerical processing      | NumPy                           |
| Experiment configuration  | YAML and JSON                   |
| Version control           | Git                             |

The exact operating system, CPU, GPU, RAM, MuJoCo version, Python package versions, and device selected by Stable-Baselines3 are recorded with the final experimental results. Hardware details must be stated in Chapter 4 because training time and reproducibility depend on the actual execution platform.

## **3.14 Validation and Reproducibility** {#3.14-validation-and-reproducibility}

Reproducibility is treated as part of the methodology rather than an afterthought. Each run records the configuration file, SAC hyperparameters, train and test seed ranges, curriculum stage, randomisation ranges, fixed geometry, MuJoCo settings, reference-sequence SHA-256, retargeting metadata, model checkpoint, VecNormalize state, and episode metrics. The implementation validates train/test seed disjointness before an experiment begins.

The environment checks action shape, finite actions, finite observations, observation-space conformance, reference-vector dimensionality, and agreement between reference dimension and URDF command-joint limits. A Gymnasium environment check is run before training unless explicitly skipped. The repository test suite and a short SAC smoke run are used to validate the environment interface, model saving, and paired evaluation pipeline before long training runs.

## **3.15 Chapter Summary and Evaluation** {#3.15-chapter-summary-and-evaluation}

This chapter defined a controlled methodology for evaluating tactile-informed residual SAC on a Dex5-1P grasping task. The central experimental safeguard is the fixed $q_{\text{ref}}$ protocol: the baseline and proposed controller receive the same human-derived reference, geometry, seed, mass, friction, simulator, and success criteria. The residual policy can therefore be evaluated as a correction mechanism rather than as an alternative retargeter.

The methodology answers RQ1 through replay of the retargeting-only baseline, RQ2 through episode-level mass and friction variation, RQ3 through paired comparison with trained residual SAC, and RQ4 through an observation ablation when the corresponding models are trained. It also defines explicit measurements for success, stability, slip, object motion, contact quality, tracking, control effort, and physical validity.

The scope remains deliberately limited. The results concern one hand-level MuJoCo object-grasp task with fixed initial geometry and a fixed reference sequence; they do not establish performance for arbitrary objects, wrist or arm control, vision-driven grasping, or a physical Dex5 robot. Within these constraints, the methodology provides a fair and reproducible way to test whether contact-informed residual corrections improve the physical outcome of an existing retargeted grasp.
These approaches demonstrate that retargeting can provide a useful motion prior, but the quality of the result depends on the correspondence between human and robot embodiments. A retargeted trajectory may therefore preserve the intended hand posture without necessarily preserving physically feasible contact behaviour.

### **2.2.3 Limitations of Kinematic Retargeting**

Conventional kinematic retargeting primarily evaluates geometric or kinematic correspondence. It can generate robot configurations that resemble human demonstrations, but this does not guarantee successful physical interaction.

One issue is the embodiment gap. A human finger may naturally contact an object at a location that is difficult for the corresponding robotic fingertip to reproduce because of different link lengths or joint axes. A second issue is that a human grasp implicitly includes force adaptation and compliance, whereas many retargeting methods primarily represent geometric motion. A third issue is that contact conditions depend on physical properties such as friction, mass, object shape, and actuator limitations.

Recent work has therefore moved beyond purely kinematic retargeting. DexMachina, for example, studies functional retargeting in which human demonstrations are used to learn dexterous manipulation policies rather than simply reproduce hand configurations. The method combines collision-aware kinematic retargeting, contact information, task rewards, and reinforcement learning to produce functional manipulation behaviours across different robot hands.

SPIDER similarly argues that human demonstrations lack dynamic information such as force and torque and proposes physics-informed retargeting to transform kinematic demonstrations into dynamically feasible robot trajectories. The work explicitly treats physics and contact as important components of transferring human demonstrations to robot embodiments.

These studies indicate that geometric retargeting alone is insufficient when the research objective is physical manipulation rather than pose imitation.

### **2.2.4 Retargeting-Guided Reinforcement Learning**

A closely related direction combines retargeted human motion with reinforcement learning. Instead of asking the RL policy to discover an appropriate hand trajectory entirely from scratch, the retargeted demonstration is used as guidance.

Dexplore identifies retargeting, tracking, and residual correction as a common pipeline for using human motion-capture data in dexterous manipulation. Its Reference-Scoped Exploration approach treats demonstrations as soft guidance rather than exact ground truth and uses reinforcement learning to discover robot-specific strategies around the demonstrated motion.

More recent work has also explored residual RL directly within retargeting-based dexterous manipulation. REGRIND uses a retargeted robot reference and trains a residual RL policy in simulation to perform contact-rich manipulation, demonstrating that reference-guided residual learning can bridge part of the gap between human demonstrations and robot execution.

C2Dex extends this direction by combining contact-consistent human hand-object reconstruction, contact-preserving retargeting, and residual reinforcement learning for dexterous manipulation. Its results further indicate that preserving hand-object contact relationships is important when human demonstrations are transferred to robot hands.

The existence of these recent approaches is important for the present research. It demonstrates that retargeting-guided RL is already an established and rapidly developing research direction. Therefore, the research gap considered in this project is not the existence of retargeting-guided reinforcement learning itself. Instead, the focus is the use of a tactile-informed residual joint correction framework for the Dex5 hand, evaluated under controlled physical variations while keeping a common retargeted reference for baseline comparison.

## **2.3 Human Hand-Object Interaction Datasets** {#2.3-human-hand-object-interaction-datasets}

### **2.3.1 OakInk Dataset** {#2.3.1-oakink-dataset}

Human demonstrations are an important source of information for learning robotic manipulation because they capture how people naturally coordinate their fingers around objects. OakInk was developed as a large-scale knowledge repository for understanding hand-object interaction. The dataset contains human interactions with household objects together with object affordances and rich annotations. The authors report approximately 50,000 distinct affordance-aware and intent-oriented hand-object interactions across 100 selected objects.

Unlike datasets focused only on isolated hand pose estimation, OakInk explicitly targets hand-object interaction. This makes it relevant to robotic grasping because the demonstrations contain information about how the hand is positioned relative to objects during interaction.

The use of human interaction data can reduce the need to manually specify large numbers of robot joint configurations. Instead, human demonstrations provide a prior over plausible grasp strategies. Research on hand-object interaction similarly identifies human demonstrations as a useful source of manipulation knowledge while emphasising the challenges of transferring the demonstrations across different robotic embodiments.

### **2.3.2 MANO-Based Representation of OakInk Data** {#2.3.2-mano-based-representation-of-oakink-data}

In the present project, OakInk data is used together with the MANO hand representation. The MANO-based representation provides the hand pose information required by the existing Dex5 retargeting pipeline.

The resulting retargeted sequence is represented as a robot reference configuration or trajectory, (q\_{ref}). This reference is treated as an informed grasp prior. It provides the overall finger arrangement generated from the human demonstration, while subsequent control is responsible for dealing with differences between the demonstrated human grasp and the physical behaviour of the robotic hand.

### **2.3.3 Limitations of Human Demonstration Data** {#2.3.3-limitations-of-human-demonstration-data}

Human demonstrations contain useful information but should not be treated as exact robot control commands. Human hands have different morphology, compliance, sensing capability, and actuation from robotic hands. Furthermore, human demonstrations generally do not provide direct measurements of the robot's actuator torque limits or the robot's contact dynamics.

This distinction is important because the demonstration can specify how a human successfully performs a grasp while not specifying how a robot with a different morphology should generate the same contact forces. Recent work such as SPIDER, Dexplore, DexMachina, and REGRIND addresses this problem through physics-aware or RL-based adaptation of human demonstrations.

##

## **2.4 Physics-Based Robotic Grasping** {#2.4-physics-based-robotic-grasping}

### **2.4.1 Contact and Friction**

Stable grasping depends strongly on contact mechanics. When a robot finger touches an object, the resulting interaction includes normal and tangential components. The available friction determines how much tangential force can be supported before the object begins to slide.

As a result, two hand configurations with similar joint positions may produce different grasp outcomes when contact conditions change. A grasp that is successful under high friction may fail under lower friction because the available tangential resistance is reduced.

Object mass also affects the required contact force. Increasing object mass increases the gravitational load that must be resisted by the fingers. Consequently, physical evaluation of a retargeted grasp requires more than checking the final joint configuration. It requires observing the behaviour of the hand and object while contact forces are being generated.

### **2.4.2 Physics Simulation for Robotic Manipulation**

Physics simulation provides a controlled environment for studying these interactions without requiring physical hardware for every experiment. MuJoCo is a physics engine designed for model-based control and supports multi-joint dynamics, contact handling, forward and inverse dynamics, and actuator modelling.

These properties make MuJoCo suitable for evaluating a dexterous hand because grasping involves many simultaneous contacts and coupled joint dynamics. A simulated environment also allows physical parameters such as object mass and friction to be controlled systematically, enabling repeated experiments under matched conditions.

###

### **2.4.3 From Geometric Success to Physical Success**

A geometric evaluation may consider a grasp successful when the fingertips reach target positions. However, this does not establish whether the object can be lifted or held.

A physical evaluation can instead consider whether the robot:

- establishes contact with the required fingers;
- maintains sufficient contact force;
- avoids excessive penetration;
- keeps the object within an acceptable displacement;
- maintains a stable object orientation; and
- successfully performs the required holding or lifting behaviour.

  This distinction is important for the present project because the main objective is to determine whether residual learning improves physical grasp performance, rather than merely reducing retargeting error.

## **2.5 Tactile Feedback for Robotic Grasping**

### **2.5.1 Role of Tactile Feedback**

Tactile sensing provides information about physical contact that cannot be obtained directly from a desired joint configuration. Reviews of tactile sensing in dexterous robotic hands identify contact detection, grasp stability estimation, force control, tactile servoing, object recognition, and slip detection as important applications of tactile information.

This makes tactile feedback particularly relevant after the fingers touch an object. Before contact, the controller mainly controls where the fingers should move. After contact, the more important question becomes whether the current contact state is sufficiently stable.

For example, a robotic hand may reach its reference joint configuration while the object is still moving. Tactile information can reveal that the expected contact has not been established or that the contact force is changing in a way associated with slipping. This allows the controller to respond to the physical interaction rather than relying entirely on a precomputed motion.

### **2.5.2 Tactile Feedback for Adaptive Grasping**

Calandra et al. demonstrated that tactile information can be used to iteratively adjust grasps and regrasp actions, showing that tactile feedback provides useful information after initial contact when visual feedback may be limited by occlusion.

MAT extended this idea to multi-fingered adaptive grasping through deep reinforcement learning. The method uses tactile and proprioceptive information to perform fine finger motions and larger regrasping actions. Importantly, the authors report that a tactile policy trained entirely in simulation could transfer to real-world grasping when features with smaller simulation-to-reality gaps were selected carefully.

These findings support the use of tactile and proprioceptive information for adaptive grasp control. However, the previous studies generally focus on generating or refining grasp behaviour directly, whereas the present project uses tactile information to generate bounded corrections around an existing human-derived reference.

### **2.5.3 Tactile Feedback and Reinforcement Learning**

Tactile information can be incorporated into reinforcement learning in several ways. It can be used as part of the state representation, as a basis for shaping rewards, or as input to a separate low-level stabilisation controller.

A hierarchical tactile-based approach proposed by Koenig and colleagues separates high-level reinforcement learning from low-level tactile grip stabilisation. The low-level controllers use tactile feedback to maintain contact while the high-level RL policy handles the manipulation task. This demonstrates that tactile information can be used to structure exploration and preserve grip stability during learning.

More recent work also combines visual and tactile sensing with reinforcement learning for closed-loop regrasping. Such approaches show that tactile feedback can improve adaptation after an initially planned grasp is established, including when physical or calibration uncertainties cause the initial grasp to become unreliable.

## **2.6 Reinforcement Learning for Dexterous Grasping**

### **2.6.1 Reinforcement Learning Fundamentals**

Reinforcement learning formulates control as an interaction between an agent and an environment. At each timestep, the agent observes a state, selects an action, receives a reward, and transitions to a new state.

For robotic grasping, the observation can describe the hand configuration, object state, and contact information, while the action controls the robot. The objective is to learn a policy that maximises the accumulated reward over an episode.

The advantage of RL is that the policy does not need an explicit analytical solution for every contact situation. Instead, it can discover useful behaviours through repeated interaction with the environment. However, exploration becomes difficult when the action space is high-dimensional or when poor actions quickly lead to grasp failure.

### **2.6.2 Reinforcement Learning for Tactile Grasping**

Tactile grasping studies demonstrate that reinforcement learning can learn adaptive behaviour from contact information. MAT, for example, uses tactile and proprioceptive information to improve grasp robustness from coarse initial hand positioning.

Similarly, tactile-based control research has shown that contact information can be used to stabilise grasping while a higher-level policy learns the manipulation behaviour.

These works indicate that tactile feedback can provide a useful state representation for learning contact-sensitive behaviour. However, a direct RL policy may still need to explore a large space of possible robot configurations.

### **2.6.3 Residual Reinforcement Learning**

Residual reinforcement learning addresses this exploration problem by combining an existing controller with a learned correction. Johannink et al. proposed residual RL as a framework in which reinforcement learning learns a residual action on top of a conventional controller. The approach is motivated by the observation that conventional controllers already capture useful structure, while RL can learn behaviour associated with effects that are difficult to model accurately, particularly contact and friction.

The central idea can be expressed as

u=u\_{base}+\\Delta u

where (u\_{base}) is produced by the existing controller and (\\Delta u) is learned by reinforcement learning.

The same principle is applicable to the present hand-retargeting problem. The retargeted trajectory already provides a meaningful human-inspired grasp configuration. The RL policy therefore does not need to discover the overall grasp posture from an arbitrary starting point. Instead, it can learn corrections around that reference.

In the present project, the corresponding formulation is

q\_{target}=q\_{ref}+\\Delta q

where (q\_{ref}) is produced by the human-to-Dex5 retargeting stage and (\\Delta q) is produced by the learned policy.

This formulation is particularly relevant to the present work because the aim is to improve the physical result of retargeting rather than replace the retargeting process.

###

### **2.6.4 Soft Actor-Critic**

Soft Actor-Critic is an off-policy actor-critic reinforcement learning algorithm based on the maximum-entropy formulation of RL. In addition to maximising expected reward, SAC maximises policy entropy, encouraging exploration while learning a policy for continuous action spaces. Haarnoja et al. reported that SAC provides strong performance and comparatively stable learning across random seeds on continuous-control tasks.

The continuous action formulation is appropriate for joint-level correction because the residual action can be represented as a continuous vector rather than a discrete set of finger commands.

In the proposed framework, the SAC action is interpreted as a bounded residual rather than a complete robot command. This keeps the learned policy close to the retargeted human grasp while allowing adjustments based on the observed physical state.

## **2.7 Recent Retargeting and Learning-Based Dexterous**

Recent literature shows that the boundary between retargeting, physical optimisation, and reinforcement learning is becoming increasingly integrated.

SPIDER focuses on physics-informed retargeting and uses large-scale physics-based sampling to transform kinematic human demonstrations into dynamically feasible robot trajectories. Its motivation is that human demonstrations provide task structure but do not directly provide robot-specific dynamics.

Dexplore instead formulates retargeting-guided reinforcement learning as a unified exploration problem. It treats the human demonstration as soft guidance and allows robot-specific strategies to emerge while preserving the intent of the demonstration.

DexMachina investigates functional retargeting in long-horizon bimanual manipulation. It combines kinematic retargeting, contact information, auxiliary rewards, and reinforcement learning to learn policies that achieve the demonstrated manipulation objective.

REGRIND provides another closely related example by using a retargeted human reference and residual reinforcement learning for contact-rich dexterous manipulation. It demonstrates that residual RL can be effective when the reference motion provides useful task structure.

C2Dex further highlights the importance of preserving hand-object contact relationships during retargeting and subsequently applying residual reinforcement learning to refine the trajectory in simulation.

Taken together, these works indicate that current research is moving from simple geometric imitation toward functionally and physically meaningful transfer of human manipulation skills.

## **2.8 Research Gap Analysis**

The literature reviewed in this chapter reveals several important observations. First, human demonstrations and motion retargeting provide a strong source of grasp priors. MANO provides a structured human hand representation, OakInk provides rich hand-object interaction demonstrations, and existing retargeting systems can translate these demonstrations into robot joint configurations.

Second, geometric retargeting alone does not fully account for physical interaction. Research on physics-informed retargeting and functional retargeting has therefore introduced collision handling, contact constraints, task rewards, or physics-based optimisation.

Third, tactile feedback provides information that is directly related to physical contact and grasp stability. Previous studies demonstrate its value for adaptive grasping, regrasping, grip stabilisation, and reinforcement learning.

Fourth, residual reinforcement learning provides a mechanism for combining an existing controller or motion prior with learned corrections. This reduces the requirement for RL to discover the complete behaviour from arbitrary initial actions.

Finally, recent 2025–2026 work demonstrates that retargeting-guided RL is already an active area of dexterous manipulation research. Consequently, the present project should not claim that it is the first to combine retargeting and residual RL. Instead, its research focus is the specific use of tactile and proprioceptive feedback to learn bounded joint-level corrections around an existing OakInk/MANO-to-Dex5 reference, evaluated under controlled variations in physical conditions.

Table 2.1 summarises the relationship between representative approaches and the requirements relevant to the present project.

| Approach                    | Human Demonstration      | Retargeting | Physics / Contact | Tactile Feedback       | RL          | Residual / Reference \-Guided   |
| :-------------------------- | :----------------------- | :---------- | :---------------- | :--------------------- | :---------- | :------------------------------ |
| DexPilot                    | ✓                        | ✓           | Limited           | ✗                      | ✗           | ✗                               |
| AnyTeleop / Dex Retargeting | ✓                        | ✓           | Limited           | ✗                      | ✗           | ✗                               |
| MAT                         | ✗ / coarse initial grasp | ✗           | ✓                 | ✓                      | ✓           | Not reference-retargeting based |
| DexMachina                  | ✓                        | ✓           | ✓                 | Contact information    | ✓           | ✓                               |
| Dexplore                    | ✓                        | ✓           | ✓                 | ✗                      | ✓           | ✓                               |
| SPIDER                      | ✓                        | ✓           | ✓                 | Contact/physics        | Not central | Physics-guided                  |
| REGRIND                     | ✓                        | ✓           | ✓                 | ✗                      | ✓           | ✓                               |
| C2Dex                       | ✓                        | ✓           | ✓                 | Contact representation | ✓           | ✓                               |
| **Proposed project**        | **✓**                    | **✓**       | **✓**             | **✓**                  | **✓**       | **✓**                           |

The table shows that the individual components of the proposed system are not themselves new. Human grasp demonstrations, motion retargeting, physics simulation, tactile feedback, reinforcement learning, and residual control have each been investigated in previous work. The research opportunity lies in their specific integration and evaluation setting.

The proposed project differs in several ways. First, the retargeted OakInk/MANO trajectory is retained as a fixed reference rather than being replaced by a fully learned controller. Second, tactile and proprioceptive observations are used directly to determine residual joint corrections. Third, the physical environment allows controlled changes in object mass and friction to test robustness. Fourth, the baseline and residual policy can be evaluated under matched initial conditions and the same retargeted reference. These design choices make it possible to investigate whether tactile-informed residual correction provides measurable benefits over the existing retargeting solution.

The literature therefore motivates the following research focus: rather than learning a complete dexterous grasp policy from scratch, the project investigates whether physical feedback can be used to adapt an existing human-derived reference motion through bounded residual reinforcement learning.

##

## **2.6 Chapter Summary and Evaluation**

This chapter reviewed the literature surrounding dexterous robotic grasping, human hand representation, motion retargeting, human hand-object interaction datasets, physics-based simulation, tactile sensing, and reinforcement learning.

The review established that MANO provides a structured representation of human hand pose, while OakInk provides rich human hand-object interaction demonstrations suitable for generating grasp priors. Human-to-robot retargeting methods can transfer these demonstrations to robotic hands, but differences in morphology and physical interaction mean that geometric similarity does not necessarily guarantee successful grasp execution.

The literature on tactile sensing demonstrates that contact information can provide important information about grasp stability, force, and object motion. Reinforcement learning has also been successfully applied to tactile and dexterous grasping tasks. Residual reinforcement learning is particularly relevant because it allows learned behaviour to complement an existing controller rather than replacing it entirely.

Recent work such as Dexplore, DexMachina, SPIDER, REGRIND, and C2Dex further shows that retargeting-guided, physics-aware, and RL-based dexterous manipulation is an active research area. These studies narrow the research gap but also strengthen the motivation for evaluating more specific combinations of existing ideas.

Based on this review, the present project focuses on a tactile-informed residual SAC framework in which the OakInk/MANO-to-Dex5 retargeting pipeline provides the reference motion (q\_{ref}), while SAC learns a bounded correction (\\Delta q) based on physical observations. The following chapter translates this research direction into a concrete system architecture, experimental design, training procedure, and evaluation methodology.

<!-- BEGIN legacy perception-based Chapter 3. The active methodology is the Dex5 residual-grasp chapter above.

Chapter 3

**Methodology**

# **3 Methodology** {#3-methodology}

This chapter specifies how each of the four research questions and five objectives set out in Chapter 1 will be answered. Section 3.1 states the overall research design. Section 3.2 spells out the system's functional and non-functional requirements, together with a traceability matrix linking each requirement back to an objective and research question. Section 3.3 presents the system architecture as a whole. Section 3.4 describes the datasets and how they are prepared, including the occlusion-subset construction and the subject-disjoint split. Section 3.5 specifies the two benchmarked models and their configuration. Section 3.6 gives the experimental design for each research question in turn, with the corresponding independent and dependent variables. Section 3.7 consolidates the evaluation metrics. Section 3.8 specifies the integration interface with the retargeting stage developed by the second project member. Section 3.9 lists the tools, frameworks, and hardware this methodology assumes. Section 3.10 sets out the plan for validating results and ensuring reproducibility. Section 3.11 restates the ethical and data-use position from Chapter 1 as it applies to method design. Section 3.12 summarises and evaluates the chapter.

## **3.1 Research Design and Overall Approach** {#3.1-research-design-and-overall-approach}

This project follows an empirical, quantitative, comparative research design. It does not propose a new hand pose estimator; it characterises two existing, representative estimators against requirements the field does not currently report jointly (Chapter 2), and builds and evaluates two artefacts, which are the joint-angle conversion module and the causal stabilisation module, that address the two gaps for which no adequate prior solution exists (hand-size-invariant output, and causal jitter reduction).

The design is within-subjects across models: the same datasets, the same hardware, and the same timing protocol are applied to both MediaPipe Hands and WiLoR, so that differences in the resulting measurements can be attributed to the models rather than to inconsistent conditions. It is between-subjects across DexYCB subjects for the invariance and generalisation experiments (RQ2, RQ4), where subject identity is the controlled variable.

The overall research design follows this sequence, each stage consuming the previous stage's output:

Figure 3.1 Sequence of stages in conducting the research

RQ1 and RQ3 are largely independent and can be run in parallel once the benchmarking harness exists. RQ2 depends on having estimator output available from RQ1. RQ4 depends on RQ2, since jitter and lag are measured in the joint-angle space that RQ2 produces, not in raw keypoint or MANO space. Integration depends on both RQ2, which defines the interface, and RQ4, which determines whether raw or stabilised angles are handed off, or both, for comparison.

## **3.2 System Requirements** {#3.2-system-requirements}

### **3.2.1 Functional Requirements** {#3.2.1-functional-requirements}

Table 3.1 Functional Requirements

| ID | Requirement |
| ----- | ----- |
| FR1 | The system shall accept a monocular RGB (or RGB-D, where the dataset provides it) video frame sequence as input. |
| FR2 | The system shall detect and localise a single hand within each frame, using each estimator's own detection stage. |
| FR3 | The system shall estimate 3D hand pose using two representative estimator architectures: MediaPipe Hands (landmark-based) and WiLoR (transformer-based, MANO parametric). |
| FR4 | The system shall convert each estimator's native output (3D keypoints for MediaPipe Hands; MANO pose parameters for WiLoR) into a single, normalised, hand-size-invariant joint-angle vector format shared by both estimators. |
| FR5 | The system shall validate the joint-angle conversion via  (a) a forward-kinematics round-trip error test,  (b) comparison against ground-truth MANO pose parameters where available,  (c) anatomical joint-limit plausibility checks, and  (d) an inter-subject invariance test on DexYCB. |
| FR6 | The system shall measure end-to-end inference latency per frame (detection \+ pose estimation \+ angle conversion) under the fixed protocol defined in Section 3.6.1. |
| FR7 | The system shall construct an occlusion-focused evaluation subset of HO-3D and DexYCB frames using the explicit visibility criterion defined in Section 3.4.2. |
| FR8 | The system shall report each estimator's accuracy (MPJPE, PA-MPJPE) separately on the full evaluation set and on the occlusion-focused subset, to quantify degradation. |
| FR9 | The system shall compute a jitter metric (mean joint-angle acceleration error) and a lag metric (cross-correlation peak offset between raw and filtered signal) on joint-angle sequences from HO-3D and DexYCB. |
| FR10 | The system shall implement a classical causal filtering baseline (at minimum, a One Euro filter; a Kalman filter as a secondary baseline if time permits) for temporal stabilisation of the joint-angle stream. |
| FR11 | The system shall implement a lightweight learned causal temporal smoothing module, trained and evaluated on a subject-disjoint split of DexYCB. |
| FR12 | The system shall expose the resulting per-frame joint-angle vector (raw and/or stabilised) at a documented interface for consumption by the retargeting stage. |
| FR13 | The system shall support a joint, end-to-end evaluation run with the retargeting module, to characterise combined-pipeline latency and error propagation. |

### **3.2.2 Non-Functional Requirements** {#3.2.2-non-functional-requirements}

Table 3.2 Non-Functional Requirements

| ID | Requirement | Rationale |
| ----- | ----- | ----- |
| NFR1 | Causality. No module in the perception pipeline that runs in the "online" evaluation configuration may use frames from beyond the current timestep. | Central to the causal framing that distinguishes this project from SmoothNet (Chapter 2). |
| NFR2 | Latency measurement fidelity. Timing must be measured with warm-up iterations discarded, fixed batch size 1, and a single named GPU and precision, as specified in Section 3.6.1. | Without this, latency numbers are not comparable across models (identified gap, Chapter 2). |
| NFR3 | Reproducibility. All random seeds, checkpoint versions/hashes, dataset splits, and software/hardware versions must be recorded and reported. | Enables the results to be checked and repeated; standard good practice for an empirical FYP. |
| NFR4 | Data compliance. All dataset use must comply with the FreiHAND, HO-3D, and DexYCB licences; no redistribution of raw data. | Stated in Chapter 1 scope. |
| NFR5 | Modularity. The joint-angle conversion module must expose a common interface regardless of which estimator produced the input, so a third estimator could in principle be added without changing the interface. | Supports Objective 5 (interface handed to the retargeting stage) and general software quality. |
| NFR6 | Interpretability of trade-offs. Every stabilisation result must report jitter *and* lag together, never jitter alone. | Directly enforces the RQ4 framing; a single-number jitter result would misrepresent the trade-off (Chapter 2, Section 2.4.1). |
| NFR7 | Portability. The pipeline should run on a single GPU workstation without specialised or proprietary hardware, so the study is reproducible by others with commodity hardware. | Supports NFR3 and the project's undergraduate-scope constraint (Chapter 1).  |

###

### **3.2.3 Requirements Traceability Matrix** {#3.2.3-requirements-traceability-matrix}

Table 3.3 Requirements Traceability Matrix

| Requirement(s) | Objective | Research Question |
| ----- | ----- | ----- |
| FR1, FR2, FR3, FR6, NFR2 | Objective 1 | RQ1 |
| FR4, FR5, NFR5 | Objective 2 | RQ2 |
| FR7, FR8 | Objective 3 | RQ3 |
| FR9, FR10, FR11, NFR1, NFR6 | Objective 4 | RQ4 |
| FR12, FR13 | Objective 5 | (integration; supports interpretation of RQ1–RQ4) |
| NFR3, NFR4, NFR7 | (cross-cutting) | applies to all RQs |

##

## **3.3 System Architecture** {#3.3-system-architecture}

The perception pipeline this project builds has the structure below. Solid arrows are implemented within this project; the dashed arrow crosses the interface boundary to the retargeting stage, which is the second project member's responsibility (Chapter 1, Section 1.1.1).
![][image3]
Figure 3.2 System Architecture Diagram

Three configurations of this pipeline are run, corresponding to the research questions:

* Accuracy/latency configuration (RQ1, RQ3): raw estimator output only, no conversion or stabilisation, timed end-to-end.
* Conversion-validation configuration (RQ2): estimator output through the conversion module, validated against ground truth and against itself (round-trip), and compared across subjects.
* Stabilisation configuration (RQ4): converted joint-angle sequences through each of the two filtering approaches, compared on jitter and lag.

## **3.4 Datasets and Data Preparation** {#3.4-datasets-and-data-preparation}

### **3.4.1 Dataset Roles** {#3.4.1-dataset-roles}

Table 3.4 Roles of the datasets

| Dataset | Used for | Sequential? | Multi-subject? |
| ----- | ----- | ----- | ----- |
| FreiHAND | RQ1 accuracy/latency only | No | No (not used for invariance test) |
| HO-3D | RQ1, RQ2 (occlusion subset) | Yes | Limited |
| DexYCB | RQ1, RQ2 (occlusion subset), RQ3 (invariance test), RQ4 (jitter/lag, learned smoother train/test) | Yes | Yes |

Standard published train/val/test splits for each dataset are used for RQ1/RQ2 evaluation, so that reported MPJPE/PA-MPJPE figures remain comparable to published numbers. This does not double as the split used for RQ4, since the learned smoother requires a subject-disjoint split (Section 3.4.3) that is independent of the dataset's own published split.

### **3.4.2 Occlusion Subset Construction (RQ3)** {#3.4.2-occlusion-subset-construction-(rq3)}

A frame is assigned to the occlusion-focused subset if the manipulated object occludes at least k of its 21 annotated hand joints. Occlusion is determined per joint by a depth test: the annotated hand joint position and the annotated object mesh are both projected into the camera frame; a joint is marked occluded if the object mesh's nearest surface point along the camera ray to that joint is closer to the camera than the joint itself, within a small tolerance to avoid false positives from surface contact.

Figure 3.3 Flowchart of derivation of occlusion subset

Rather than fixing k arbitrarily in advance, this project reports results at k \= 3, 5, and 8 (out of 21 joints), so the reader can see how the finding depends on subset severity, and nominates k \= 5 as the headline value based on it corresponding to roughly a quarter of the hand's joints being obscured, which is a level judged to represent "meaningful partial occlusion" rather than either trivial or near-total occlusion. This choice, and the resulting subset sizes per dataset, will be reported quantitatively once the subset is built.

### **3.4.3 Subject-Disjoint Split (RQ2 invariance test, RQ4 learned smoother)** {#3.4.3-subject-disjoint-split-(rq2-invariance-test,-rq4-learned-smoother)}

DexYCB's subject identifiers are used to build a split disjoint from the dataset's own published split:

* **Invariance test (RQ3)**: a fixed small set of matched grasp gestures (e.g. power grasp, pinch, point) is identified across as many subjects as have performed it; the converted joint angles for the same gesture are compared across subjects, and inter-subject variance is reported per joint angle.
* **Learned smoother (RQ4)**: subjects are partitioned into a training set and a held-out test set with no subject appearing in both, so the smoother cannot memorise a specific subject's motion style; the exact partition (e.g. an 80/20 subject split) will be fixed once the number of usable sequential subjects in DexYCB is confirmed in Chapter 4\.

## **3.5 Benchmarked Models and Configuration** {#3.5-benchmarked-models-and-configuration}

Table 3.5 Benchmark models and configurations comparison

| Property | MediaPipe Hands | WiLoR |
| ----- | ----- | ----- |
| Output type | 3D keypoints (21 joints) | MANO pose parameters |
| Checkpoint source | Official pretrained release | Official pretrained release |
| Detection | Built-in palm detector, amortised across tracked frames | Built-in hand detection/localisation, timed per frame and amortised (Section 3.6.1) |
| Input resolution | 256 × 256 (for the landmarker model) | 224 × 224 (for the ViT-based backbone) |

No fine-tuning is performed on either model; both are used strictly as released, consistent with the project's scope (Chapter 1\) of benchmarking existing pretrained checkpoints rather than training new ones.

## **3.6 Experimental Design** {#3.6-experimental-design}

### **3.6.1 RQ1 \- Accuracy and Latency** {#3.6.1-rq1---accuracy-and-latency}

**Independent variables:** estimator (MediaPipe Hands, WiLoR); dataset (FreiHAND, HO-3D, DexYCB).
**Dependent variables:** MPJPE, PA-MPJPE, end-to-end latency (ms/frame).
**Protocol:**

* Batch size fixed at 1 (matches the streaming, per-frame nature of teleoperation).
* A fixed number of warm-up iterations is run and discarded before timing begins.
* A single, named GPU and a single numerical precision are used for both models
* Latency is measured end-to-end: detection \+ pose inference \+ joint-angle conversion (once the conversion module exists; RQ1's headline latency figure is estimator-only, with conversion overhead reported separately so the two are not conflated).
* Amortised vs per-frame detection. Because MediaPipe Hands amortises its palm detector across a tracked sequence while WiLoR's detection stage may run per frame, both an amortised-detection and a worst-case per-frame-detection latency figure are reported for each model, so architectural differences in detection strategy do not bias the comparison (as flagged in Chapter 1, Section 1.4).
* Each configuration is run for a minimum of N frames, and mean ± standard deviation latency is reported, not a single figure.

### **3.6.2 RQ2 \- Joint-Angle Conversion Validity** {#3.6.2-rq2---joint-angle-conversion-validity}

![][image4]
Figure 3.4 Flowchart to validate the joint-angle conversion
**Independent variables:** estimator (source representation: keypoints vs MANO); subject (for D4).
**Dependent variables:** round-trip keypoint error (mm), angle error vs. ground truth (degrees), count of anatomically implausible frames, inter-subject angle variance (degrees) per joint.
**Acceptance criteria:**

* Round-trip MPJPE \< 2 mm.
* Ground-truth angle error, evaluated relatively rather than against a borrowed absolute threshold, since no directly comparable published tolerance exists for MANO-space joint-angle conversion under RGB monocular input (the closest available anchor, Zhou et al. (2016), reports 12° to 21° mean joint-rotation-angle error, but uses a different parametric hand model, sensor modality, and dataset, and is therefore not adopted directly). The acceptance criterion instead compares the project's own conversion error against two self-referential baselines computed on the same data:

  (a) the ground-truth angle error obtained by fitting the conversion module's target representation to noise-free ground-truth MANO parameters (an upper bound on achievable accuracy given the representation alone), and

  (b) a naive baseline that derives joint angles directly from raw estimator keypoints via unconstrained inverse kinematics, without the project's forward-kinematics-consistent conversion.

  The conversion module's ground-truth angle error is required to fall materially closer to (a) than to (b), with the exact margin reported and justified quantitatively once these two baselines are measured in Chapter 4\.

* Zero, or a documented and justified small number, of anatomically implausible frames.
* Inter-subject variance for the same gesture is materially smaller than inter-subject variance in raw keypoint space for the same gesture.

### **3.6.3 RQ3 \- Occlusion Robustness** {#3.6.3-rq3---occlusion-robustness}

**Independent variables:** estimator; occlusion status (full set vs. occlusion subset at each k).
**Dependent variables:** MPJPE, PA-MPJPE (as degradation relative to the full-set figure from RQ1).
**Protocol:** each estimator's accuracy is computed separately on the full HO-3D/DexYCB evaluation set and on the occlusion subset at k \= 3, 5, 8 (Section 3.5.2). Degradation is reported as both an absolute MPJPE increase and a relative percentage increase, so results are interpretable regardless of each model's baseline accuracy.

### **3.6.4 RQ4 \- Temporal Stabilisation** {#3.6.4-rq4---temporal-stabilisation}

**Independent variables:** stabilisation method (none / One Euro / Kalman / learned causal smoother); dataset (HO-3D, DexYCB only, Section 3.4.1).
**Dependent variables:** jitter (mean joint-angle acceleration error, following Zeng et al., 2022), lag (cross-correlation peak offset between raw and filtered signal, in frames/ms).
**Protocol:**

* Ground-truth joint-angle sequences are produced by passing ground-truth MANO parameters through the project's own conversion module (Section 3.6.3), which couples the two experiments: any conversion error contaminates the jitter/lag measurement. This is stated explicitly as a limitation to be revisited when results are interpreted (Chapter 2, Section 2.3.1; Chapter 1, Section 1.2.5).
* The learned smoother architecture is a simple, small fully-connected network operating causally over a fixed trailing window of past frames (following Zeng et al. 's finding that a simple FC network can outperform heavier temporal architectures).
* Both the classical filter(s) and the learned smoother are evaluated on the same subject-disjoint DexYCB test split (Section 3.4.3) and, where sequential, on HO-3D.
* Results are reported as a jitter-versus-lag curve (not a single jitter number), obtained by sweeping each method's smoothing strength (filter cutoff frequency; smoother window length), per NFR6.


  Figure 3.5 Flowchart in measuring the temporal stabilisation

## **3.7 Evaluation Metrics Summary** {#3.7-evaluation-metrics-summary}

Table 3.6 Evaluation Metrics Summary

| Metric | Measures | Used in |
| ----- | ----- | :---: |
| MPJPE | Mean per-joint 3D position error | RQ1, RQ2 |
| PA-MPJPE | MPJPE after removing global similarity transform | RQ1, RQ2 |
| End-to-end latency (ms/frame) | Detection \+ inference \+ conversion time | RQ1 |
| Round-trip keypoint error (mm) | Self-consistency of joint-angle conversion | RQ3 |
| Ground-truth angle error (deg) | Correctness of joint-angle conversion | RQ3 |
| Inter-subject angle variance (deg) | Hand-size invariance | RQ3 |
| Jitter (mean acceleration error) | Temporal instability | RQ4 |
| Lag (cross-correlation offset) | Cost of stabilisation | RQ4 |

##

## **3.8 Integration Methodology** {#3.8-integration-methodology}

Per FR12/FR13, the perception module exposes a per-frame message to the retargeting stage consisting, at minimum, of: a timestamp, the normalised joint-angle vector, a per-frame confidence/validity flag (e.g. whether the estimator detected a hand at all in that frame), and an indication of which stabilisation configuration produced the vector (raw / classical-filtered / learned-smoothed), so the retargeting stage or the joint evaluation in Objective 5 can compare against multiple configurations without re-running the perception pipeline. The exact serialisation format (e.g. a shared in-memory structure, a lightweight message format, or a file-based interchange format for offline joint evaluation) will be agreed with the second project member and documented in Chapter 4 once implementation begins.

## **3.9 Tools, Frameworks, and Hardware** {#3.9-tools,-frameworks,-and-hardware}

* **Language/runtime:** Python, with the estimators' official reference implementations (MediaPipe, PyTorch-based WiLoR release).
* **Numerical/scientific stack:** NumPy, SciPy (for filtering baselines), PyTorch (for the learned smoother).
* **Evaluation:** custom scripts implementing MPJPE/PA-MPJPE, the occlusion criterion, and the jitter/lag metrics, built on top of each dataset's official development kit where available.
* **Hardware:** NVIDIA Quadro P2000.
* **Version control and reproducibility:** a Git repository with pinned dependency versions and recorded checkpoint hashes (NFR3).

## **3.10 Validation and Reproducibility Plan** {#3.10-validation-and-reproducibility-plan}

Every reported figure will state: the dataset and split used, the number of frames/sequences involved, whether it is a mean of repeated runs (for latency, which is stochastic) or a single deterministic pass (for accuracy, which is not, given fixed pretrained weights), and any threshold or hyperparameter choice made. Random seeds for the learned smoother's training are fixed and reported so training can be repeated. Where a parameter is chosen empirically (i.e., the smoother's window length), report the sweep and the selection criterion, not just the final value.

## **3.11 Ethical and Data-Use Considerations** {#3.11-ethical-and-data-use-considerations}

This project uses only existing, previously ethics-approved third-party datasets (FreiHAND, HO-3D, DexYCB) under their respective research licences, with no new human-subject data collection, consistent with the exclusions stated in Chapter 1, Section 1.4. No personally identifying information is processed beyond what each dataset's own release already contains.

## **3.12 Chapter Summary and Evaluation** {#3.12-chapter-summary-and-evaluation}

This chapter turned the four research questions of Chapter 1 into a concrete experimental design: a shared system architecture, explicit functional and non-functional requirements with a full traceability matrix back to the objectives and research questions, dataset roles and a reproducible occlusion-construction procedure, a subject-disjoint split protocol for the invariance and stabilisation experiments, and a per-RQ protocol with explicitly stated independent/dependent variables and acceptance criteria.

Its principal strength is that every requirement in Section 3.2 is traceable to a specific downstream experiment, so nothing in the system is being built without a corresponding measurement plan. Its principal limitation, acknowledged directly, is that a small number of parameters (the occlusion threshold headline value, the ground-truth angle-error tolerance, and the learned smoother's exact architecture) cannot be fixed responsibly without preliminary empirical results, and are therefore specified here as methods for fixing them rather than as final numbers; those numbers will be reported and justified in further chapters once available. The coupling between RQ2 and RQ4 noted in Section 3.6.4 (conversion error propagating into the jitter/lag measurement) is a further limitation accepted deliberately, and is revisited during result interpretation

Chapter 4
-->

**Implementation and Evaluation**

# **4 Implementation and Testing** {#4-implementation-and-testing}

A short introduction that describes what will be included in this chapter.

IMPORTANT NOTE TO STUDENTS: Include details about:

- **Implementation**

  A detailed description of how you actually carried out the implementation (e.g., coding, etc.) of your system/prototype.

* Include code snippets and descriptions to show how the requirements of the application/prototype have been met –
  - For Smart Campus projects, code snippets of the MQTT protocol for both client side and server side has to be included with explanation.

* Include descriptions of important settings \- Setting for server, network protocol, IP, database, security

* Note: this should **not** be a chronological account of the work you carried out.  


- **Testing**  
  All test cases that have been carried out must be provided \- To tabulate the test cases in tables

Note: Students may also opt to split Implementation and Testing into 2 separate chapters.

## **4.1 Sub-section 1 Heading** {#4.1-sub-section-1-heading}

Sub-sections should be used to divide the chapter into logical parts.

### **4.1.1 Sub-subsection Heading** {#4.1.1-sub-subsection-heading}

Sub-section numbering should be limited to a maximum of 3 levels (e.g. 5.3.1) in order to avoid confusion.

## **4.2 Sub-section 2 Heading** {#4.2-sub-section-2-heading}

## **4.3 Chapter Summary and Evaluation** {#4.3-chapter-summary-and-evaluation}

_At the end of each chapter, evaluate the contents stated or discussed in the relevant sub-sections._

Chapter 5

**Discussions and Conclusion**

# **5 Discussions and Conclusion** {#5-discussions-and-conclusion}

Each student is required to make an _evaluation of the project_ he/she has embarked on. The project evaluation may include the following sections.

IMPORTANT NOTE TO STUDENTS: In this chapter, for problems related to code, hardware, internet connection, etc (where applicable):

- List the technical problems faced and state how they were resolved
  - List the unsolved technical problems for future enhancement
  - List the achieved objectives/modules
  - List the incomplete parts for future enhancement \- this is regardless the parts listed in the pre-determined scope. Suggestions for future improvement

  - ## **Summary** {#summary}

Summarize the project including the problem and proposed solutions, justification of the choice of tools, techniques and methodologies used in this project.

- ## **Achievements** {#achievements}

Students are required to evaluate the project’s achievement against project objectives, completion of the project, students’ view of the strengths and weaknesses of the work done.

- ## **Contributions** {#contributions}

Discuss the creativity, innovativeness, contribution of the proposed system. Explain why the proposed system is necessary. Describe the marketability of the system.

- ## **Limitations and Future Improvements** {#limitations-and-future-improvements}

Identify the limitations of the research or project. Provide suggestions for improvement or further development of the system or research in the future.

- ## **Issues and Solutions** {#issues-and-solutions}

Students are required to describe the various problems faced by students during the project development and explain what has been done to solve the problems. The valuable experiences gained or lessons learnt through the project as a whole. The issues may include technical issues, project management issues, team dynamics problems, and other difficulties encountered and lessons learnt. How the issues are solved or can be solved to ensure the project can be completed on time or to be improved in the future.

# **References**

Casiez, G., Roussel, N., & Vogel, D. (2012). 1€ filter: A simple speed-based low-pass filter for noisy input in interactive systems. In Proceedings of the SIGCHI Conference on Human Factors in Computing Systems (pp. 2527–2530). Association for Computing Machinery. https://doi.org/10.1145/2207676.2208415

Chao, Y.-W., Yang, W., Xiang, Y., Molchanov, P., Handa, A., Tremblay, J., Narang, Y. S., Van Wyk, K., Iqbal, U., Birchfield, S., Kautz, J., & Fox, D. (2021). DexYCB: A benchmark for capturing hand grasping of objects. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 9044–9053). IEEE. https://doi.org/10.1109/CVPR46437.2021.00893

Hampali, S., Rad, M., Oberweger, M., & Lepetit, V. (2020). HOnnotate: A method for 3D annotation of hand and object poses. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 3196–3206). IEEE. https://doi.org/10.1109/CVPR42600.2020.00326

Handa, A., Van Wyk, K., Yang, W., Liang, J., Chao, Y.-W., Wan, Q., Birchfield, S., Ratliff, N. D., & Fox, D. (2020). DexPilot: Vision-based teleoperation of dexterous robotic hand-arm system. In 2020 IEEE International Conference on Robotics and Automation (ICRA) (pp. 9164–9170). IEEE. https://doi.org/10.1109/ICRA40945.2020.9196720

Pavlakos, G., Shan, D., Radosavovic, I., Kanazawa, A., Fouhey, D., & Malik, J. (2024). Reconstructing hands in 3D with transformers. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (pp. 9826–9836). IEEE. https://doi.org/10.1109/CVPR52733.2024.00938

Potamias, R. A., Zhang, J., Deng, J., & Zafeiriou, S. (2024). WiLoR: End-to-end 3D hand localization and reconstruction in-the-wild (arXiv:2409.12259). arXiv. https://doi.org/10.48550/arXiv.2409.12259

Qin, Y., Yang, W., Huang, B., Van Wyk, K., Su, H., Wang, X., Chao, Y.-W., & Fox, D. (2023). AnyTeleop: A general vision-based dexterous robot arm-hand teleoperation system. In Robotics: Science and Systems XIX. Robotics: Science and Systems Foundation. https://doi.org/10.15607/RSS.2023.XIX.015

Richter, F., Orosco, R. K., & Yip, M. C. (2019). Motion scaling solutions for improved performance in high delay surgical teleoperation. In 2019 IEEE International Conference on Robotics and Automation (ICRA) (pp. 1590–1596). IEEE. https://doi.org/10.1109/ICRA.2019.8794174

Romero, J., Tzionas, D., & Black, M. J. (2017). Embodied hands: Modeling and capturing hands and bodies together. ACM Transactions on Graphics, 36(6), Article 245\. https://doi.org/10.1145/3130800.3130883

Wang, S., Wang, S., Yang, D., Li, M., Qian, Z., Su, L., & Zhang, L. (2024). HandGCAT: Occlusion-robust 3D hand mesh reconstruction from monocular images (arXiv:2403.07912). arXiv. https://doi.org/10.48550/arXiv.2403.07912

Xu, S., Perez, M., Yang, K., Perrenot, C., Felblinger, J., & Hubert, J. (2014). Determination of the latency effects on surgical performance and the acceptable latency levels in telesurgery using the dV-Trainer® simulator. Surgical Endoscopy, 28(9), 2569–2576. https://doi.org/10.1007/s00464-014-3504-8  
Zeng, A., Yang, L., Ju, X., Li, J., Wang, J., & Xu, Q. (2022). SmoothNet: A plug-and-play network for refining human poses in videos. In S. Avidan, G. Brostow, M. Cissé, G. M. Farinella, & T. Hassner (Eds.), Computer Vision – ECCV 2022 (Vol. 13677, pp. 625–642). Springer. https://doi.org/10.1007/978-3-031-19781-9\_36

Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C.-L., & Grundmann, M. (2020). MediaPipe Hands: On-device real-time hand tracking (arXiv:2006.10214). arXiv. https://doi.org/10.48550/arXiv.2006.10214  
Zhou, X., Wan, Q., Zhang, W., Xue, X., & Wei, Y. (2016). Model-based deep hand pose estimation. In Proceedings of the Twenty-Fifth International Joint Conference on Artificial Intelligence (pp. 2421–2427). AAAI Press. https://doi.org/10.48550/arXiv.1606.06854

Zimmermann, C., Ceylan, D., Yang, J., Russell, B., Argus, M., & Brox, T. (2019). FreiHAND: A dataset for markerless capture of hand pose and shape from single RGB images. In Proceedings of the IEEE/CVF International Conference on Computer Vision (pp. 813–822). IEEE. https://doi.org/10.1109/ICCV.2019.00090

**Appendices**

In order to enhance better understanding of the project, students should as far as possible include all directly relevant materials, figures or diagrams in the **main body** rather than in the Appendix. The appendix is reserved only for items which may not directly be relevant or essential to enhance a reader’s understanding of the project, or which may interrupt the smooth reading of the project document (for example being too voluminous).

Appendices should only include supportive materials **directly referred** to in the writing and should be kept to a **minimum**, e.g. selected pages of an annual report, not the entire document. Examples of items included in Appendices are:

- Company’s report and documentation, such as sample invoice, purchase order form, etc.

- Project meeting documentation e.g. minutes of meetings, tracking documents, memos etc.

- Questionnaires and results, interview questions and results, pilot test and results, observation sheet and results, experiment test plan and results, etc.

- Analysis/design diagrams (only those not incorporated in the main body of the report).

  If there is more than one appendix, they should be identified as A, B, etc (e.g. Appendix A). Formulae and equations in appendices should be given separate numbering: Eq. (A.1), Eq. (A.2), etc.; in a subsequent appendix, Eq. (B.1) and so on. Similarly for tables and figures: Table A.1; Fig. A.1, etc.

  IMPORTANT NOTE TO STUDENTS

  **APPENDIX _n_ User Guide**

- List the username and password of multiple roles (if applicable)
- Provide clear screen shots of each page, explain the functions of each button
  As a rough guide, the user guide should include the following sections:

| System Document In this section, students should provide the following pieces of information: System (hardware and software requirements). Students should describe the minimum hardware and software requirements to install the software application which has been developed by the students, for example, DBMS, OS, program development tools etc. Installation. Under this section, students should create an ‘installation’ CD and provide a brief step-by-step guide on how a new user can install the software on a computer system. Students should indicate any special setup information, such as the specific location of placing the database files, the SQL statements to add tables, etc. Software source code should also be included in this CD. Students are not required to print out the software code. Operation Document Under this section, students are required to provide a brief step-by-step guide on how to use the installed software. The guides should teach the user how to run the software and use its major functions and features. For example, steps show guide the users on how to run the system, e.g. to use an executable file or to use the IDE. The login information such as username and password for each of the different users (or roles) must be provided. Some screen interfaces would be useful. |
| :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |

**APPENDIX _n+1_ Developer Guide\***

\*To be included for **_Smart Campus Projects_** and **_Real-Life Projects_**. This section should include the following:

- List the necessary software, installer, API, library that must be installed

- List the authentication details, such as username and password for all security

  **Other Appendices:**
  - Supporting documents

  - Non-disclosure agreement (if applicable)

  - Other detailed documentation, such as important references, interview results, survey results, etc.

This page is intentionally left blank to indicate the back cover. Ensure that the back cover is black in color.

[image1]: data:image/png;base64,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
[image2]: data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAALMAAAAiCAYAAAAULugVAAACmUlEQVR4Xu2WsWsCMRSHpTgpgkutOCk4uRSkILgILq7u3URcxcHNydJBFAf/CWlBcXBzEsS2IE4Oog7SSbQgoh0lJQGPu5xWz2K5xN8Hj9zlvYTI+wxnIQBIgoWfAEBUIDOQBsgMpAEyA2mAzEAapJfZYrFoAsiLdN3dbDY6gb++vlgOMsuNVN1VC2y1Wvk0ZJYcKbqrltjhcChzfM3Hx4dmTg1fD8RD6A7ynxN87rf3HS8vL8r69/d3Pg0EYn+HTc5OvtVqpRF5Pp8rt69a3kMiz2YzJXeoBoiDMB0cDoe6m/hYUOiYTqc1e7XbbRKJRFju4eEBIkuCEF3kJR2Px2z8/v7mSxnBYFC35lgA8TF1F+knwz7Z6Pvn56dm7jeBC4WCpladazQamhwQF1PLvA9e1F3k83kSDofZ8+vrKxv31dtsNm7Hy7BcLkm/3ye1Wo2USiWSTCZJNBolPp9PdybE+aHG1DJ7vV7d4Wm0Wi2+VMlRqXc/stfrkUqlQlKpFBP99vZWt9d/ht1uJ36/n0n9+PhIstksKZfLTPhut0um0yn3q4ARTCMz3/hLhMfjIfF4nDw/P5NOp8MfAQjORWVeLBZMHF6qUyIQCJBcLkfe3t6U/ei8mlgsxuYSiYSyDlwvZ3e/WCzqBDwl1HIa4enpia2v1+vKXqFQiOXos8vl4laAa8OQzOv1WifnoWg2m/zyP7Nvb/p+d3enqgLXiiGZ7+/vFaGq1Sqf/lcGgwE7Bx0BoBiS2Szs/lAAqBHKiO12yyR2u918CgBxZMZtDI4hhB1U4pubG34aAA2mlhm3MTCCKU3JZDJMYjoCcCqmkxm3MTgX01jjdDqZxKPRiE8BcBKmkHkymeA2Bn8GBgFpgMxAGiAzkIYfKgrC+F8GGH0AAAAASUVORK5CYII=
[image3]: data:image/png;base64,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
[image4]: data:image/png;base64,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
