# Temporal Refinement of Frozen WiLoR Hand Motion for Dexterous Humanoid Retargeting: Structured MANO Stabilisation with Learned Orientation and Wrist Correction

## Abstract

Frozen monocular hand estimators such as WiLoR process video frame by frame, leaving egocentric trajectories vulnerable to jitter, short detection gaps and frame-to-frame shape drift. On held-out subject s06, raw WiLoR wrist speed was 1.469 times ground-truth speed and wrist acceleration error was 9,047 mm/s². This project evaluates an offline refinement pipeline for frozen WiLoR-mini predictions without retraining the estimator. A structured MANO stabiliser fixes one confidence-weighted hand shape per recording, robustly smooths joint rotations and wrist ray and log-depth, and bridges detection gaps of up to ten frames. It reduces s06 wrist acceleration error to 1,298 mm/s² and velocity error from 209 to 82 mm/s, outperforming tuned Savitzky–Golay and One Euro filters on acceleration. Two guarded temporal convolutional residuals then address errors that stabilisation alone does not resolve: a bounded rotation applied only to the MANO root and a wrist-trajectory correction supervised on mean-centred shape. The root-only correction preserves bone lengths and finger apertures by construction; validation permits either network to fall back to the stabiliser. Evaluation on ARCTIC egocentric footage covers nine subjects and 301 recordings, using camera-aligned joint and root-angle error, palm-frame fingertip and aperture error, and wrist position, velocity, acceleration, speed ratio and lag. On s06, the learned orientation stage reduces joint error from 17.99 to 11.92 mm and root-angle error from 10.47° to 7.83°. Across three subject-grouped folds, joint error falls from 19.99 to 14.09 mm for every subject, while aperture and fingertip errors remain unchanged. Wrist velocity improves modestly across subjects, but acceleration gains are small and wrist speed is suppressed on s06. The results are exploratory, offline and camera-space; robot-space performance is not evaluated.

---

## Acknowledgement

I would like to express my deepest gratitude to my supervisor, Assoc. Prof. Ts. Dr Yu Yong Poh, for his invaluable guidance and expertise throughout this project. His insights greatly shaped this work and made its completion possible. I am also grateful to the Centre for Business Incubation and Entrepreneurial Ventures (CBIEV) for providing the essential computing resources required for this research.

Additionally, I extend my heartfelt thanks to my family and friends for their unwavering support and motivation. Their continuous encouragement inspires me as I pursue my long-term career goals.

---

## Table of Contents

1. Introduction

* 1.1 Background of the Study
* 1.1.1 The Vision-Based Retargeting Pipeline


* 1.2 Problem Statement, Aim, and Objectives
* 1.2.1 Problem Statement
* 1.2.2 Aim
* 1.2.3 Statement of Contribution
* 1.2.4 Research Questions
* 1.2.5 Objectives


* 1.3 Note on Evidence Status and Prior Subject Exposure
* 1.4 Project Scope
* 1.4.1 In Scope
* 1.4.2 Out of Scope
* 1.4.3 Support and Eligibility Criteria (for Objectives 1 to 4)
* 1.4.4 Metric and Aggregation Protocol (for Objectives 1 to 4)
* 1.4.5 Data Used


* 1.5 Chapter Summary

2. Literature Review

* 2.1 Monocular 3D Hand Pose and Mesh Estimation
* 2.2 Datasets, Evaluation Conventions, and Hand Representation
* 2.3 Temporal Refinement and Retargeting Requirements
* 2.4 Chapter Summary

3. Methodology

* 3.1 Research Design and Overall Approach
* 3.2 Design Constraints
* 3.3 System Architecture
* 3.4 Dataset and Data Preparation
* 3.5 Estimator and Model Configuration
* 3.6 Methods Compared
* 3.7 Experimental Design
* 3.8 Evaluation Metrics Summary
* 3.9 Integration Methodology
* 3.10 Tools, Frameworks, and Hardware
* 3.11 Validation and Reproducibility Plan
* 3.12 Ethical and Data-Use Considerations
* 3.13 Chapter Summary and Evaluation

4. Implementation and Testing

* 4.1 Implementation Overview
* 4.2 Data Pipeline
* 4.3 Baselines and Structured Initialisation
* 4.4 Learned Corrections
* 4.5 Tuning, Training and Policy Freezing
* 4.6 Evaluation Implementation
* 4.7 Trajectory Export and Demonstration Application
* 4.8 Implementation Checks
* 4.9 Results and Evaluation
* 4.10 Results Summary

5. Discussions and Conclusion

* 5.1 Summary
* 5.2 Achievements
* 5.3 Contributions
* 5.4 Limitations and Future Work
* 5.5 Implementation Lessons
* 5.6 Conclusion

References · Appendices

---

# Chapter 1

# Introduction

Section 1.1 introduces vision-based hand-motion capture and the temporal errors that arise when frame-level predictions are used as trajectories. Section 1.2 defines the stabilisation problem, the residual errors studied, and the research questions and objectives. Section 1.3 states the evidential status of the results. Section 1.4 defines the scope and evaluation population, and Section 1.5 summarises the chapter.

## 1.1 Background of the Study

Dexterous humanoid hands are multi-fingered robotic end-effectors designed to approximate the kinematic structure and manipulation capability of the human hand. Controlling such a hand is difficult for the same reason it is useful: it has a high number of actuated degrees of freedom. Programming joint trajectories directly for a hand with twenty or more degrees of freedom is impractical for most tasks. This has motivated learning from human demonstration, in which a person performs the task and the robot reproduces the motion, either live through teleoperation or offline from recorded demonstrations.

Traditional demonstration interfaces for multi-fingered hands rely on specialised hardware such as data gloves, exoskeletons or motion-capture rigs. These are accurate but expensive and intrusive. Vision-based approaches observe the operator's bare hand with an ordinary camera and infer the required robot commands from video. Handa et al. (2020) demonstrated the viability of this approach with DexPilot, a low-cost depth-based system that controlled a 23-degree-of-actuation robotic hand-arm platform purely by observing the bare human hand. Subsequent systems such as AnyTeleop (Qin et al., 2023) generalised the idea across robot hands and camera configurations.

### 1.1.1 The Vision-Based Retargeting Pipeline

A vision-based pipeline for driving a dexterous hand from video can be decomposed into three stages:

1. **Perception.** A monocular video stream of the human hand is converted into a structured description of its configuration, typically 3D joint positions or a parametric hand mesh, together with the wrist's position and orientation.
2. **Refinement.** The raw per-frame estimates are corrected and stabilised over time to remove jitter, systematic bias and short detection dropouts.
3. **Retargeting.** The human hand configuration is mapped onto the joint space of the target robot hand, which has different proportions, degrees of freedom and joint limits.

This project addresses the refinement stage. It takes the output of frozen WiLoR-mini and produces camera-space hand trajectories for a downstream retargeter. It forms the perception and refinement component of a two-member project; the present study exports trajectories but does not assess the integrated robot task. The stages are connected by a documented file containing camera-space joints, wrist translation and rotation, MANO rotations, shape and validity masks (Section 3.9).

The distinguishing characteristic of this setting is that the output is a motion trajectory, not a collection of independent images. Frame-to-frame noise becomes visible motion: rotation jitter produces fingertip flicker, wrist noise inflates apparent speed and acceleration, and missed detections interrupt the trajectory. A fixed hand shape and structured smoothing can address several of these temporal defects. Smoothing alone cannot correct a persistent orientation mismatch, while an overly strong filter can attenuate genuine movement. These constraints motivate a stabiliser followed by narrowly bounded learned corrections.

## 1.2 Problem Statement, Aim, and Objectives

### 1.2.1 Problem Statement

Monocular 3D hand estimators have improved, but their per-frame predictions are not automatically stable trajectories. On video, small pose fluctuations become visible jitter; changing shape estimates alter apparent bone lengths; and missed detections create gaps. The central problem in this project is therefore temporal: how to turn frozen WiLoR-mini predictions into a stable, usable trajectory without retraining the estimator or suppressing real movement. A second problem remains after smoothing: a persistent whole-hand orientation error cannot be removed by a temporal filter. Wrist placement and movement also remain uncertain, especially in depth.

The project's evidence on s06 illustrates the temporal problem. Raw WiLoR wrist speed is 1.469 times the ground-truth speed, and wrist acceleration error is 9,047 mm/s². The structured MANO stabiliser lowers those errors to a speed ratio of 0.940 and acceleration error of 1,298 mm/s². Tuned Savitzky–Golay and One Euro filters also reduce acceleration error, but their results show why smoothing must be judged together with speed, lag and position. These are held-out-recording results for one subject, not estimates of performance across the population; Chapter 4 reports the nine-subject assessment separately.

After stabilisation, a learned root-rotation correction is evaluated for residual orientation error. A training-fitted constant-rotation control is included as a diagnostic: it measures how much a persistent rotation fitted using training subjects can improve the chosen joint metric. It is not a deployable correction for arbitrary footage, does not establish the cause of the offset, and may capture dataset or convention differences. Direct root-angle scoring is therefore reported alongside joint error. The learned wrist correction is evaluated separately because lower movement error can arise from attenuating motion, and its speed and placement results are mixed.

### 1.2.2 Aim

To characterise the temporal instability of frozen WiLoR-mini predictions on egocentric video and evaluate an offline structured MANO stabiliser and guarded learned residuals that reduce this instability and residual orientation error while preserving finger geometry and reporting movement suppression.

### 1.2.3 Statement of Contribution

The primary contributions are (1) a characterisation of frozen WiLoR-mini's temporal errors on egocentric video; (2) a structured MANO stabiliser that fixes shape, smooths rotations and wrist motion, and bridges short gaps; (3) two guarded learned residuals, restricted to root orientation and wrist trajectory, with the stabiliser as an admissible fallback; and (4) an evaluation protocol that compares tuned filters and controls while measuring accuracy, geometry, movement preservation, occlusion strata and subject-grouped performance. The stabiliser's s06 acceleration result is the clearest single demonstration of temporal improvement; the learned stages address residual errors with more conditional gains. A documented trajectory handoff and demonstration application support use of the output, but are secondary artefacts. No robot-space benefit is claimed because the retargeter is not evaluated here.

This project is also aligned with the United Nations Sustainable Development Goals, contributing primarily to SDG 9 (Industry, Innovation and Infrastructure). It advances the perception infrastructure on which low-cost, vision-based programming of dexterous robotic hands depends, a technology relevant to flexible automation in manufacturing and to manipulation in hazardous environments.

### 1.2.4 Research Questions

* **RQ1 (temporal instability):** How much do tuned temporal filters and a structured MANO stabiliser reduce pose and wrist instability in frozen WiLoR-mini predictions, and what do they cost in movement amplitude, timing and placement?
* **RQ2 (residual orientation):** After stabilisation, does a learned correction restricted to the MANO root reduce orientation-sensitive joint and direct root-angle error while preserving finger geometry, and how does it compare with a training-fitted constant-rotation diagnostic?
* **RQ3 (wrist residual):** Does a learned wrist correction improve wrist placement and movement beyond the stabiliser, and are any error reductions accompanied by movement suppression?
* **RQ4 (subject and visibility robustness):** Do the measured gains hold across subject-grouped folds and clear versus externally occluded frames?

### 1.2.5 Objectives

1. To build a paired dataset of ARCTIC ground truth and frozen WiLoR-mini predictions in a verified camera-frame convention; to characterise temporal instability; and to compare raw output, linear gap filling, tuned Savitzky–Golay, One Euro and structured MANO stabilisation using accuracy and movement-preservation measures (RQ1).
2. To design, train and select a whole-hand orientation correction that acts only on the MANO root rotation, and to evaluate it against the structured initialiser and a training-fitted constant-rotation control, scoring orientation directly with a MANO root-angle metric as well as through joint error (RQ2).
3. To design, train and select a wrist-movement correction supervised on mean-centred trajectory shape, to assemble it with the orientation correction, and to evaluate wrist position, velocity, acceleration, speed ratio and lag (RQ3).
4. To evaluate the frozen pipeline in a held-out-subject run and a three-fold subject-grouped assessment, and to compare selected methods on clear and externally occluded frames, reporting per-subject results and subject-paired bootstrap intervals (RQ4).
5. To provide a documented trajectory export and a demonstration application, including guided camera calibration and a video adapter, so that the refined output can be consumed by a retargeting stage and shown on new footage.

## 1.3 Note on Evidence Status and Prior Subject Exposure

All nine locally scored subjects informed earlier development of model variants, losses and architecture. The results are therefore fixed-protocol robustness evidence, not a test on untouched subjects. ARCTIC’s official test subject (s03) has no released ground truth. Three training seeds estimate training variability but do not remove prior subject exposure.

## 1.4 Project Scope

### 1.4.1 In Scope

The study pairs frozen WiLoR-mini predictions with ARCTIC egocentric view-0 annotations, compares tuned classical filters with a structured MANO stabiliser, and evaluates guarded orientation and wrist corrections. Results cover a held-out s06 run, three subject-grouped folds across nine labelled subjects, and a clear-versus-occluded analysis. Trajectory export and the demonstration application are supporting deliverables.

### 1.4.2 Out of Scope

The study does not train or compare pose estimators, implement or evaluate robot retargeting, or test on physical hardware. It is offline and camera-space, with no causal or world-frame output. It stabilises but does not learn finger articulation, and it measures but does not correct absolute depth bias. No new human data are collected; occlusion is reported as a clear/externally-occluded split without severity or occluder-specific analysis.

### 1.4.3 Support and Eligibility Criteria (for Objectives 1 to 4)

A frame is *detected* if WiLoR-mini returned a hand of the given side with finite joints and positive wrist depth. A frame is *supported* if it is detected, or if it lies inside an interior gap of at most ten frames bounded by detections on both sides. Leading, trailing and longer gaps remain unsupported and are output as NaN. Accuracy is scored on detected frames shared by all compared methods. Short-gap frames are reported separately, and coverage is reported before accuracy exclusions. A hand track enters accuracy evaluation only if it has at least 50 detections.

### 1.4.4 Metric and Aggregation Protocol (for Objectives 1 to 4)

All accuracy metrics are computed without fitting the prediction to ground truth (no Procrustes alignment, no scale fitting). Frames are averaged within each hand, hands within each recording, and recordings equally within a subject. In the subject-grouped assessment, subjects then receive equal weight. Paired differences against the structured initialiser are summarised with 2,000 bootstrap draws (seed 42). The resampling unit is the recording in the deployment run and the subject in the three-fold assessment. Metric definitions are given in Section 3.8.

### 1.4.5 Data Used

ARCTIC (Fan et al., 2023) is used under its research licence and the MANO hand model (Romero et al., 2017) under its licence, for benchmarking and offline evaluation only. No data or MANO assets are redistributed. No new human-subject data are collected beyond the use of this existing, previously ethics-approved dataset. For user-supplied footage in the demonstration, processing is local and nothing is uploaded.

## 1.5 Chapter Summary

This chapter framed the work as temporal refinement of frozen hand predictions. It introduced the stabiliser, residual corrections and evaluation constraints, while making clear that robot-space performance is outside scope.

---

# Chapter 2

# Literature Review

This chapter reviews the literature needed to understand and address temporal instability in monocular hand predictions. Section 2.1 establishes why WiLoR-mini's MANO output is suitable for structured refinement. Section 2.2 reviews dataset and evaluation conventions and explains the role of MANO. Section 2.3 compares classical and learned temporal refinement, relates stability to retargeting needs, and identifies the gap addressed here. Section 2.4 summarises the argument.

## 2.1 Monocular 3D Hand Pose and Mesh Estimation

Recovering the three-dimensional configuration of a hand from a single RGB image is ill-posed. Depth is ambiguous, the hand has many degrees of freedom within a small image region, and self-occlusion and hand-object occlusion are frequent. Approaches divide broadly into those that regress sparse keypoints and those that fit a parametric hand model.

### 2.1.1 Lightweight Landmark-Based Pipelines

Lightweight landmark pipelines such as MediaPipe Hands (Zhang et al., 2020) prioritise responsive 2.5D skeleton prediction from RGB. They provide useful interactive tracking, but do not expose MANO shape and joint rotations. The method in this project requires those parameters to fix shape and smooth articulation, so MediaPipe is contextual literature rather than an evaluated baseline.

### 2.1.2 Transformer-Based Hand Mesh Reconstruction

A second line of work fits the MANO parametric hand model (Romero, Tzionas, & Black, 2017) to the image, producing an articulated mesh. MANO factorises hand geometry into shape parameters, which describe an individual's proportions, and pose parameters, which describe articulation.

HaMeR (Pavlakos et al., 2024) established the current scaling-driven approach. It uses a fully transformer-based architecture built on a large Vision Transformer and attributes its performance primarily to scaling both network capacity and training data across multiple datasets. The authors report consistent improvement over prior baselines, including reconstruction under occlusion during hand-object and hand-hand interaction from both third-person and egocentric viewpoints.

WiLoR (Potamias, Zhang, Deng, & Zafeiriou, 2024) addresses hand localisation and reconstruction in the wild in an end-to-end formulation, building on the same architectural family. It predicts MANO shape, per-joint rotations, a global orientation and a weak-perspective camera for a cropped hand image. This project uses **WiLoR-mini**, an open-source repackaging of the WiLoR detector and reconstruction network (Warmshao, n.d.), with its released weights and no fine-tuning.

### 2.1.3 Implications for Estimator Selection

WiLoR-mini is selected because it exposes MANO parameters and is a publicly available, capable estimator used on egocentric-capable imagery. This representation permits fixed shape, valid-rotation smoothing and a rigid root correction that preserves within-hand distances. The study evaluates one frozen estimator: its temporal error profile and the measured gains may differ for other estimators.

Because WiLoR predicts in a crop-local virtual camera, its outputs cannot be compared with camera-frame ground truth without converting the crop translation and crop-ray rotation back to the real camera. This conversion is non-trivial, and an error in it was one of the defects found and corrected during development (Chapter 5). It is specified and validated explicitly in this project (Sections 3.4.1 and 4.2).

## 2.2 Datasets, Evaluation Conventions, and Hand Representation

### 2.2.1 Benchmark Datasets and What They Measure

FreiHAND (Zimmermann et al., 2019), HO-3D (Hampali et al., 2020) and DexYCB (Chao et al., 2021) support important per-frame and interaction studies, but do not provide the same egocentric sequential evaluation setting used here. ARCTIC (Fan et al., 2023) supplies continuous 30 Hz bimanual manipulation sequences, MANO annotations, an egocentric view and multiple labelled subjects. These properties support trajectory metrics and subject-grouped evaluation. Ground truth for official test subject s03 is withheld, limiting local scoring to nine subjects.

### 2.2.2 Kinematic Representation of Hand Configuration

The MANO model (Romero et al., 2017) separates shape from pose, so articulation can be expressed independently of an individual's proportions. This separation underpins the design of the method. If one shape is fixed per hand and recording, then bone lengths cannot fluctuate from frame to frame, which removes one of the main sources of jitter in joint-coordinate estimates. And a correction applied only to the root rotation is a rigid rotation about the wrist, which by construction preserves every distance between joints of the same hand, including all thumb-to-fingertip distances (apertures). The method exploits this to improve orientation without risking the geometry retargeting depends on.

### 2.2.3 Evaluation Conventions and Their Blind Spots

Per-frame MPJPE and PA-MPJPE are useful reconstruction measures, but neither describes a trajectory. PA-MPJPE also removes global rotation, while wrist-relative scores discard wrist placement. This project therefore pairs camera-aligned wrist-relative joint error with direct MANO root-angle error, palm-frame fingertip and aperture measures, and wrist position and temporal metrics. No prediction is aligned to ground truth for scoring (Section 3.8).

## 2.3 Temporal Refinement and Retargeting Requirements

### 2.3.1 Classical Filtering and the Smoothing Trade-Off

Savitzky–Golay filtering (Savitzky & Golay, 1964) smooths with a local polynomial, while the One Euro filter (Casiez, Roussel, & Vogel, 2012) adapts its cutoff to signal speed to balance jitter and lag. Kalman filtering (Kalman, 1960) is another established approach. All trade noise against fidelity: stronger smoothing can attenuate genuine fast movement. Zeng et al. (2022) make this cost explicit for long-window low-pass filtering. Comparisons should therefore report movement preservation alongside error and tune methods under a shared protocol. The structured stabiliser studied here uses robust penalised smoothing, so isolated outliers have less influence than they would under ordinary least squares.

### 2.3.2 Learned Temporal Refinement

SmoothNet (Zeng et al., 2022) is a relevant learned approach. It treats pose jitter as a temporal error that often appears as acceleration and reports that a long-receptive-field temporal model can reduce it, while warning that smoothing can remove useful motion. Its joint-wise body-pose design does not directly address hand shape, MANO structure or wrist trajectory. Temporal convolutional networks (Bai, Kolter, & Koltun, 2018) offer a compact way to use temporal context; this project uses a residual TCN with a 31-frame receptive field to predict bounded corrections to structured MANO quantities rather than unconstrained joint coordinates. The network architecture alone does not establish that temporal context is responsible for a gain: a constant-rotation control is also needed to identify what can be explained by a persistent offset. That control is fitted on training subjects and is diagnostic, not a proposed correction for new footage. The model is selected under validation guards, with the untrained network (equivalent to no correction) eligible for selection.

The method is offline. Its networks use 15 future frames, and the stabiliser smooths supported segments. It is suitable for recorded demonstrations, but its results do not establish suitability for live teleoperation.

### 2.3.3 Requirements Imposed by Retargeting and Teleoperation Systems

DexPilot (Handa et al., 2020) established that a bare human hand observed by a depth camera can drive a 23-degree-of-actuation hand-arm system, and evaluated the system by speed and reliability, a stance notably different from the accuracy-only convention of vision benchmarks. AnyTeleop (Qin et al., 2023) subsequently generalised vision-based control across robot hands and camera setups.

Retargeting systems consume finger configuration together with wrist pose. The refinement stage should therefore reduce visible instability while preserving useful geometry and reporting any attenuation of movement. Root-only rotation has a useful structural property: it cannot change bone lengths or within-hand fingertip distances. The present project evaluates those input properties offline; it does not infer robot performance from them.

### 2.3.4 Gap Analysis

**Table 2.1** Coverage of the properties required of a hand-motion refinement stage for retargeting (author's reading of the cited works).

| Representative work | Temporal stability measured | Movement suppression measured | Orientation bias measured directly | Hand geometry preserved by design | Held-out-subject evaluation |
| --- | --- | --- | --- | --- | --- |
| MediaPipe Hands (Zhang et al., 2020) | ◐ | ✗ | ✗ | ✗ | ✗ |
| WiLoR / HaMeR (Potamias et al., 2024; Pavlakos et al., 2024) | ✗ | ✗ | ◐ | ◐ | ✗ |
| Benchmarks: FreiHAND, HO-3D, DexYCB, ARCTIC | ✗ | ✗ | ◐ | ✗ | ◐ |
| One Euro / Savitzky–Golay / Kalman filtering | ✓ | ◐ | ✗ | ✗ | ✗ |
| SmoothNet (Zeng et al., 2022) | ✓ | ◐ | ✗ | ✗ | ◐ |
| Teleoperation systems (Handa et al., 2020; Qin et al., 2023) | ◐ | ◐ | ✗ | ◐ | ◐ |
| **This project** | ✓ | ✓ | ✓ | ✓ | ✓ |

Legend: ✓ addressed and reported; ◐ partially addressed or reported without a comparable protocol; ✗ not addressed.

The gap is a focused evaluation of frozen hand predictions as trajectories: temporal stability, movement suppression, residual orientation error, geometry preservation and subject-level robustness are rarely considered together. This project addresses that gap for one estimator and dataset. Its contribution is an empirical, structured refinement study, not a claim that no prior method has ever combined these properties.

## 2.4 Chapter Summary

Prior work establishes strong per-frame estimators and useful temporal refiners, but the combination of trajectory stability, movement preservation, MANO geometry and subject-level evaluation remains under-characterised for egocentric hand motion. This project studies that combination for one frozen estimator and dataset.

---

# Chapter 3

# Methodology

This chapter describes the paired evaluation, structured stabiliser, learned residuals and subject-grouped protocol. It focuses on the methodological choices needed to reproduce and interpret the results; software and setup details are summarised where relevant.

## 3.1 Research Design and Overall Approach

This project follows an empirical, quantitative, comparative research design. It does not propose a new hand pose estimator. It takes one frozen, pretrained estimator and builds and evaluates refinement stages on top of it, comparing them with tuned classical baselines and a control under identical data, splits and metrics.

The design is **paired within recordings**: every method is applied to the same recordings and the same matched set of detected frames, so differences can be attributed to the methods. It is **between-subjects across folds**: subject identity is the controlled variable for generalisation, and every locally labelled subject is tested exactly once, by a pipeline that was tuned and trained without it.

The research proceeds through the stages below, each consuming the previous stage's output.

> **[INSERT FIGURE 3.1: Sequence of research stages]** Draft (redraw in draw.io or PowerPoint):
> ```mermaid
> flowchart LR
>   A[Pair ARCTIC GT with frozen WiLoR-mini predictions] --> B[Tune baselines on validation subject]
>   B --> C[Structured MANO initialiser]
>   C --> D[Train orientation and wrist corrections]
>   D --> E[Select checkpoints under guards and freeze policy]
>   E --> F[Evaluate on held-out subject s06]
>   F --> G[Three-fold subject-grouped assessment]
>   G --> H[Export trajectories and demonstrate]
> 
> ```
> 
> 

RQ1 (baselines and initialiser) is the foundation for RQ2 and RQ3, because both learned corrections are trained on top of the structured initialiser's output and are compared against it. RQ2 and RQ3 are trained independently of each other, and are assembled only afterwards. RQ4 repeats the complete procedure inside three subject-grouped folds. The export and demonstration (Objective 5) consume the frozen policy.

## 3.2 Design Constraints

The method is designed around five requirements: preserve camera-frame pairing and MANO conventions; keep train, validation and test subjects separate; stabilise pose and wrist motion while leaving unsupported gaps invalid; constrain learned pose correction to a rigid root rotation; and compare methods with a shared validation protocol that reports movement preservation alongside error. Frozen configurations and source hashes support reproduction. The corresponding data, model, split and metric procedures are described in Sections 3.4–3.8.

## 3.3 System Architecture

The system consists of a data pipeline, a refinement pipeline, an evaluation pipeline and a delivery layer. Solid arrows are implemented in this project. The dashed arrow crosses the interface to the retargeting stage, which is outside scope.

> **[INSERT FIGURE 3.2: System architecture diagram]** Draft:
> ```mermaid
> flowchart TB
>   subgraph Data
>     V[ARCTIC ego view 0 RGB + MANO GT] --> W[Frozen WiLoR-mini: detect + reconstruct]
>     W --> C[Crop-to-camera conversion, OpenPose-21, metres]
>     C --> P[(Paired recordings .npz + detection cache)]
>   end
>   subgraph Refinement
>     P --> B[Baselines: linear / Savitzky-Golay / One Euro]
>     P --> S[Structured initialiser: fixed shape, robust rotations, wrist ray + log-depth]
>     S --> O[Orientation TCN: root rotation only]
>     S --> R[Wrist TCN: ray + log-depth, segment-anchored]
>     O --> A[Assembly: relative pose + wrist trajectory]
>     R --> A
>   end
>   subgraph Evaluation
>     B --> E[Metrics + paired bootstrap]
>     S --> E
>     A --> E
>     E --> F[Frozen policy, reports, figures]
>   end
>   A --> X[Trajectory export .npz]
>   X -.-> T[Retargeting stage - outside scope]
>   A --> D[Streamlit demo + video adapter + calibration]
> 
> ```
> 
> 

Three configurations of the system are run, corresponding to the research questions:

* **Baseline and initialiser configuration (RQ1):** estimator output through the four baselines and the structured initialiser, each tuned on validation, evaluated on the test subject(s).
* **Learned-correction configuration (RQ2, RQ3):** the initialiser's output through the orientation correction, the wrist correction and their assembly, with checkpoints selected on validation and a constant-rotation control fitted on training data.
* **Subject-grouped configuration (RQ4):** the two configurations above repeated independently inside each of three folds, with all policies frozen before any outer-test score is viewed.

## 3.4 Dataset and Data Preparation

### 3.4.1 Pairing, Coordinate Conversion and Joint Order

ARCTIC egocentric view 0 images (2800 × 2000 pixels) are resized by 0.3 to 840 × 600, and the camera intrinsics are scaled accordingly. Prediction and ground-truth arrays are paired using the numeric image filename minus the subject's annotation offset (`ioi_offset`), not by array position, and both index arrays are stored. Ground-truth joints are reconstructed from the MANO parameters in ARCTIC's annotations, transformed to the camera frame with the stored extrinsics, and mapped to OpenPose-21 order (wrist 0; thumb 1 to 4; index 5 to 8; middle 9 to 12; ring 13 to 16; little 17 to 20; fingertips 4, 8, 12, 16, 20). All coordinates are in metres with x right, y down and z forward.

WiLoR predicts in a crop-local virtual camera. Given a padded square bounding box of side $b = s_{\text{pad}} \max(x_2 - x_1, y_2 - y_1)$, focal length $f = (K_{0,0} + K_{1,1}) / 2$, principal point $(c_x, c_y)$, and weak-perspective camera output $(s, t_x, t_y)$, the full-image camera translation $\mathbf{t}$ is recovered as:

$$\mathbf{t} = \begin{bmatrix} \frac{2(\bar{x} - c_x)}{b s} + t_x, & \frac{2(\bar{y} - c_y)}{b s} + t_y, & \frac{2 f}{b s} \end{bmatrix}^\top \tag{3.1}$$

where $(\bar{x}, \bar{y})$ is the bounding-box centre. The crop-local joints are rotated by the rotation matrix taking the optical axis to the ray through the box centre. A recording is accepted only if re-decoding the cached MANO parameters through the MANO layer reproduces the raw camera-relative joints to within 0.5 mm, which guards against handedness, crop and convention errors.

### 3.4.2 Dataset Summary Statistics

Table 3.1 summarises the corpus-level frame counts, detection coverage, short-gap interpolation support and visibility stratification across all 301 paired recordings (602 left/right hand tracks) prior to accuracy exclusions.

**Table 3.1** Dataset summary and coverage statistics across the 301 paired recordings

| Statistic | Left Hand | Right Hand | Combined / Overall |
| --- | --- | --- | --- |
| Total finite ground-truth hand-frames | 218,266 | 218,266 | 436,532 |
| Detected frames (raw WiLoR-mini coverage, %) | 171,801 (78.71%) | 182,109 (83.43%) | 353,910 (81.07%) |
| Supported frames after $\le 10$-frame gap fill (%) | 174,227 (79.82%) | 184,246 (84.41%) | 358,473 (82.12%) |
| Interior gap segments bridged ($\le 10$ frames) | 812 | 718 | 1,530 |
| Eligible hand tracks ($\ge 50$ detections) | 299 / 301 | 301 / 301 | 600 / 602 |
| Clear detected frames (%) | 52,203 (30.39%) | 51,860 (28.48%) | 104,063 (29.40%) |
| Externally occluded detected frames (%) | 106,481 (61.98%) | 119,011 (65.35%) | 225,492 (63.71%) |
| Ambiguous / unknown visibility detected frames (%) | 13,117 (7.63%) | 11,238 (6.17%) | 24,355 (6.88%) |

Detection and support percentages use finite GT hand-frames as their denominator; visibility percentages use detected hand-frames. Visibility is classified using ARCTIC object and contralateral-hand meshes with a 1 mm camera-to-joint depth tolerance. It measures external mesh occlusion only, not self-occlusion. Unknown includes out-of-frame or ambiguous/incomplete mesh evidence and must not be interpreted as clear.

### 3.4.3 Deployment Split

The local split derives from ARCTIC protocol P2, holding out subject s06 from its training subjects.

**Table 3.2** Deployment-run partitions

| Partition | Subjects | Recordings | Purpose |
| --- | --- | --- | --- |
| Training | s01, s02, s04, s07, s08, s09, s10 | 231 | Fit correction models and the constant-rotation control |
| Validation | s05 | 34 | Tune smoothing; select checkpoints |
| Test | s06 | 36 | Evaluate the frozen complete pipeline |
| Excluded | s03 | 0 | Ground truth withheld by ARCTIC |

### 3.4.4 Three-Fold Subject-Grouped Protocol

The nine locally labelled subjects are partitioned by a seeded permutation (seed 42) into three outer test groups of three. Each fold has five training subjects, one validation subject and three test subjects. Calibration, smoothing parameters and model weights are fitted independently inside every fold with the same budget, architecture, objectives, seed and stopping rules, and all three policies are frozen before any outer-test score is viewed.

The primary three-fold results use seed 42. A supplemental sensitivity run repeats both network stages with seeds 43 and 44 on those same frozen folds, retaining the fold-specific tuned smoothing settings and validation selection rules. These repeats estimate variation from network initialization and data-window ordering; they do not constitute new subject splits or new tuning runs.

**Table 3.3** Three-fold subject-grouped assignment

| Fold | Training | Validation | Test |
| --- | --- | --- | --- |
| 1 | s04, s06, s07, s08, s10 | s02 | s01, s05, s09 |
| 2 | s01, s02, s07, s09, s10 | s05 | s04, s06, s08 |
| 3 | s01, s04, s05, s08, s09 | s06 | s02, s07, s10 |

Together the folds cover 301 recordings (231 + 34 + 36 in the deployment split, redistributed across roles). Subjects receive equal weight in the combined results.

> **[INSERT FIGURE 3.3: Fold assignment diagram]** A 9 × 3 grid (subjects × folds) coloured train / validation / test, to show that each subject is tested exactly once.

### 3.4.5 Support and Eligibility

The support and eligibility rules of Section 1.4.3 apply: interior gaps of at most ten frames are bridged (linear interpolation for translation, spherical interpolation for rotations), and tracks with fewer than 50 detections are excluded from accuracy scoring but remain in the coverage tables.

## 3.5 Estimator and Model Configuration

**Table 3.4** Frozen estimator configuration

| Property | Setting |
| --- | --- |
| Estimator | WiLoR-mini detector and reconstruction network, official released weights, no fine-tuning |
| Output used | OpenPose-21 camera-relative joints, MANO root and finger rotations (axis-angle), MANO shape (10 coefficients), detection confidence, detector box |
| Detection threshold | 0.15 |
| Box padding | 2.5 × the longer detector box side |
| Precision | float32 |
| Hand selection | Highest-confidence detection per side per frame |

**Structured initialiser.** For each hand and recording, one confidence-weighted median MANO shape $\hat{\boldsymbol{\beta}}$ is fixed across all frames. For a temporal sequence $\{\mathbf{y}_t\}_{t=1}^T$ (joint rotations or wrist ray/log-depth) with confidence weights $w_t$ (set to $0$ at interior gap frames), the iteratively reweighted penalised smoother solves:

$$\min_{\{\mathbf{z}_t\}} \sum_{t=1}^{T} \tilde{w}_t^{(k)} \|\mathbf{z}_t - \mathbf{y}_t\|_2^2 + \lambda \sum_{t=1}^{T-2} \|\mathbf{z}_{t+2} - 2\mathbf{z}_{t+1} + \mathbf{z}_t\|_2^2, \qquad \tilde{w}_t^{(k)} = \frac{w_t}{\sqrt{1 + \left(r_t^{(k-1)} / \delta\right)^2}} \tag{3.2}$$

where $r_t^{(k-1)}$ is the root-mean-square residual at iteration $k-1$, $\delta$ is the robust scale ($0.15$ for rotations, $0.03$ for wrist coordinates), and $\lambda$ controls smoothing strength (defaults before tuning: $10$ for rotations and wrist ray, $50$ for wrist log-depth, across $4$ reweighting iterations). Smoothed rotation matrices are projected back onto $SO(3)$ via singular value decomposition.

**Learned corrections and empirically selected bounds.** Both learned corrections share a compact 4-block residual temporal convolutional network (58,371 parameters) with zero-initialised output weights so that epoch 0 reproduces the structured initialiser identically. During development, output bounds were selected to constrain corrections and retain a useful search range; they were not derived from a physical model or from the mean initial error:

* **Orientation bound ($\pm 0.2\text{ rad}$ per axis):** This is approximately $\pm 11.5^\circ$ per component. The correction $\boldsymbol{\delta}_t \in \mathbb{R}^3$ updates only the MANO root rotation:

$$R_{\text{root}, t}^{\text{ref}} = R_{\text{root}, t}^{\text{init}} \exp\!\left([\boldsymbol{\delta}_t]_\times\right) \tag{3.3}$$



Because $R_{\text{root}, t}^{\text{ref}} \in SO(3)$ acts rigidly about the wrist, all intra-hand bone lengths and apertures remain invariant.
* **Wrist bounds ($\pm 0.02$ ray, $\pm 0.05$ log-depth):** Restricts normalised image-ray shifts to $\pm 0.02$ and multiplicative depth scaling ($\exp(\pm 0.05)$) to roughly $\pm 5\%$ per frame.

**Table 3.5** Learned-correction configuration

| Property | Orientation correction | Wrist correction |
| --- | --- | --- |
| Input | 128 features per frame: raw and stabilised wrist-relative joints (60 + 60), raw and stabilised wrist ray and log-depth (3 + 3), confidence, availability | same |
| Architecture | Linear 128 → 64; four residual blocks (Conv1D kernel 3, dilations 1, 2, 4, 8; LayerNorm; GELU); linear 64 → 3, zero-initialised | same |
| Parameters | 58,371 | 58,371 |
| Receptive field | 31 frames (±15 frames, about 1.03 s at 30 Hz) | same |
| Output | Root rotation-vector correction, tanh-bounded to ±0.2 rad per component, applied via Eq. (3.3) | Correction to wrist ray (±0.02) and log-depth (±0.05), then segment-mean anchoring |
| Training windows | 31 supervised central frames with 15 context frames each side; stride 5 | same |
| Supervision | Wrist-relative joint error (scale 0.03) plus first and second differences (weight 0.5 each, scale 0.003) | Mean-centred wrist trajectory error (scale 0.005) plus first and second differences (weight 0.5 each, scale 0.005) |
| Regularisation | Bounded-output term, coefficient 0.02/17 | same |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4, batch 32, gradient clip 1 | same, with ReduceLROnPlateau (factor 0.5, patience 5, minimum 1e-6) |
| Stopping | 15 epochs without an eligible improvement, maximum 100 | same |
| Seed | 42 | 42 |

No model other than the two small correction networks is trained. WiLoR-mini is used strictly as released.

## 3.6 Methods Compared

**Table 3.6** Methods in the study

| Method | Description | Role |
| --- | --- | --- |
| raw | WiLoR-mini output on detected frames only | Reference for estimator error |
| linear | Linear gap filling, no smoothing | Reference for tuning guards |
| savgol | Linear fill plus Savitzky–Golay (window 5 to 31, order 2 to 4), tuned | Classical baseline |
| one_euro | Linear fill plus One Euro filter (cutoff 0.3 to 30 Hz, speed coefficient 0 to 20), tuned | Classical baseline |
| structured_init | Structured MANO initialiser | Reference for paired comparisons and input to learned stages |
| const_rot_control | Structured initialiser plus a constant proper rotation about the wrist fitted on training recordings (six trainable scalars) | Control for persistent orientation bias |
| depth-offset control | Structured wrist plus a per-side constant log-depth offset fitted on training recordings, preserving the camera ray | Control for a fixed subject-independent depth bias |
| orientation_refined | Initialiser plus learned root-rotation correction | Component (RQ2) |
| wrist_refined | Initialiser plus learned wrist correction | Component (RQ3) |
| refined | Assembly: orientation-refined pose with wrist-refined trajectory | Complete method |

The demonstration additionally computes two intermediates (fixed hand shape; shape plus rotation smoothing) for inspection. They are not part of the saved quantitative study.

## 3.7 Experimental Design

### 3.7.1 RQ1: Baselines and Structured Initialiser

*Independent variables:* method (raw, linear, savgol, one_euro, structured_init); subject. *Dependent variables:* the metrics of Section 3.8.

*Tuning protocol.* Each smoothing family is tuned on the validation subject with 20 Optuna TPE trials (seed 42). Savitzky–Golay searches odd windows 5 to 31 and orders 2 to 4. One Euro searches cutoff 0.3 to 30 Hz (log scale) and speed coefficient 0 to 20. The structured initialiser searches each of its three smoothing strengths over {0, 0.1, 1, 10, 100}. Every family minimises the same normalised score relative to linear interpolation on detected frames:

$$S_{\text{tune}} = 0.25\,\tilde{E}_{\text{pose}} + 0.15\,\tilde{E}_{\text{ap}} + 0.10\,\tilde{E}_{\text{acc,pose}} + 0.25\,\tilde{E}_{\text{vel,wrist}} + 0.25\,\tilde{E}_{\text{acc,wrist}} \tag{3.4}$$

where each $\tilde{E}_{(\cdot)}$ is the candidate's error divided by the linear-interpolation baseline error. Candidates are feasible only if pose, wrist and depth errors stay within 110% of linear interpolation, bone-length error within linear + 0.5 mm, and aperture error within linear + 0.1 mm. If no candidate is feasible, tuning fails loudly instead of deploying a poor setting.

### 3.7.2 RQ2: Whole-Hand Orientation Correction

*Independent variables:* method (structured_init, const_rot_control, orientation_refined). *Dependent variables:* wrist-relative joint error, direct MANO root-orientation geodesic error, palm-frame fingertip error, aperture error and bone-length error.

The correction acts only on the MANO root rotation of the initialiser, retaining finger rotations, shape and wrist translation. Training minimises the scale-normalised wrist-relative joint error ($\sigma_p = 0.03\text{ m}$) plus first- and second-difference temporal errors ($\sigma_d = 0.003\text{ m}$, weight $0.5$ each) and a bounded-output penalty on the raw network logits $\mathbf{u}_t$:

$$\mathcal{L}_{\text{ori}} = \frac{1}{|V|} \sum_{t \in V} \frac{\|\hat{\mathbf{J}}_t^{\text{rel}} - \mathbf{J}_t^{\text{rel}}\|_1}{\sigma_p} + 0.5 \sum_{m \in \{1, 2\}} \frac{1}{|V_m|} \sum_{t \in V_m} \frac{\|\Delta^m \hat{\mathbf{J}}_t^{\text{rel}} - \Delta^m \mathbf{J}_t^{\text{rel}}\|_1}{\sigma_d} + \frac{0.02}{17} \frac{1}{|V|} \sum_{t \in V} \|\mathbf{u}_t\|_2^2 \tag{3.5}$$

where $V$ and $V_m$ denote valid ground-truth frames and valid finite-difference stencils of order $m$. Because a proper rotation about the wrist preserves all intra-hand distances, aperture and palm-frame fingertip errors must equal the initialiser's within numerical precision. This is checked, not assumed.

*Checkpoint selection.* The eligible checkpoint minimising $\frac{2}{3}\tilde{E}_{\text{pose}} + \frac{1}{3}\tilde{E}_{\text{acc,pose}}$ is chosen, with the initialiser (epoch 0) evaluated on identical detected validation frames as the reference. Eligibility requires joint error within 110% of the initialiser, bone-length error within initialiser + 0.5 mm, and aperture error within initialiser + 0.1 mm.

*Acceptance criterion.* The learned correction must reduce joint error below both the initialiser and the training-fitted constant-rotation control, while leaving aperture and palm-frame fingertip errors unchanged.

### 3.7.3 RQ3: Wrist-Movement Correction

*Independent variables:* method (structured_init, wrist_refined, refined). *Dependent variables:* wrist position, depth, velocity and acceleration errors; displacement errors over 1, 3 and 10 frames; speed ratios; slow-motion speed; wrist lag.

The correction is supervised on trajectory shape after subtracting each training window's mean prediction-to-ground-truth error:

$$\mathcal{L}_{\text{wrist}} = \frac{1}{|V|} \sum_{t \in V} \frac{\|(\hat{\mathbf{p}}_t - \mathbf{p}_t) - \overline{(\hat{\mathbf{p}} - \mathbf{p})}_V\|_1}{\sigma_w} + 0.5 \sum_{m \in \{1, 2\}} \frac{1}{|V_m|} \sum_{t \in V_m} \frac{\|\Delta^m \hat{\mathbf{p}}_t - \Delta^m \mathbf{p}_t\|_1}{\sigma_w} + \frac{0.02}{17} \frac{1}{|V|} \sum_{t \in V} \|\mathbf{u}_t\|_2^2 \tag{3.6}$$

with $\sigma_w = 0.005\text{ m}$. Subtracting the window mean removes pressure to learn a subject-specific constant depth offset, which development experiments showed to produce inconsistent depth shifts across subjects when absolute wrist supervision was used. At inference, the mean predicted correction over each supported segment $[a, b)$ is subtracted so that average segment placement remains that of the initialiser without ground truth:

$$\hat{\mathbf{p}}_t^{\text{anchored}} = \hat{\mathbf{p}}_t - \frac{1}{b - a} \sum_{\tau = a}^{b - 1} \left(\hat{\mathbf{p}}_\tau - \mathbf{p}_\tau^{\text{init}}\right) \tag{3.7}$$

This whole-segment anchoring makes the method offline.

*Checkpoint selection.* The eligible checkpoint minimising equal-weighted normalised wrist velocity and acceleration errors is chosen. Eligibility requires wrist position error within the initialiser + 0.5 mm, speed-ratio deviation from one within the initialiser's deviation + 0.05, and the joint, bone and aperture limits above.

*Assembly.* The selected wrist-relative pose is combined with the selected wrist trajectory, so that translation preserves the selected relative geometry. Orientation-only and wrist-only outputs are reported as component comparisons.

*Acceptance criterion.* Velocity and acceleration errors must fall without the speed ratio moving further from one beyond tolerance, and without worsening wrist placement beyond tolerance. Initialiser fallback is a valid, recorded outcome.

### 3.7.4 RQ4: Subject-Grouped Robustness

*Independent variables:* fold; method. *Dependent variables:* all metrics, aggregated within subject and then equally over the nine subjects.

The full procedure of Sections 3.7.1 to 3.7.3 (constant-rotation fit, 20-trial tuning per family, training of both corrections, guarded selection, policy freezing) is repeated independently in each fold (Table 3.3). All policies are frozen before any outer-test scoring begins. Paired differences against the structured initialiser are bootstrapped over subjects. The report states, per subject and per fold, which checkpoints were selected and where initialiser fallback occurred.

## 3.8 Evaluation Metrics Summary

**Table 3.7** Evaluation metrics

| Aspect | Metric | Definition |
| --- | --- | --- |
| Pose | Wrist-relative joint error (`mpjpe20`, mm) | Mean error of the 20 non-wrist joints after subtracting each pose's own wrist; no alignment or scale fitting; camera-aligned |
| Pose stability | Non-wrist joint velocity and acceleration error (mm/s, mm/s²) | Norm of first- and second-difference errors across the 20 non-wrist joints; valid derivative stencils only |
| Orientation | Root-orientation geodesic error (degrees) | Mean SO(3) geodesic angle $\theta = \arccos\!\left(\frac{\operatorname{tr}(R_{\text{GT}}^\top R_{\text{pred}}) - 1}{2}\right)$ between ARCTIC MANO root orientation and predicted MANO root matrix, after mapping both to a common camera frame for scoring only |
| Pose | Palm-frame fingertip error (mm) | Fingertip error in a palm frame built independently for prediction and ground truth from the wrist-to-middle-base direction and the orthogonalised little-to-index-base direction; removes whole-hand rotation without fitting |
| Geometry | Aperture error (mm) | Mean error of the four thumb-to-fingertip distances |
| Geometry | Bone-length error (mm) | Mean absolute error of the 20 bone lengths |
| Wrist placement | Wrist position error (mm), depth MAE and signed depth bias (mm) | Camera-space wrist error and its depth component |
| Wrist movement | Wrist velocity and acceleration error (mm/s, mm/s²) | Norm of the differenced error at 30 Hz; requires uninterrupted valid stencils |
| Wrist movement | Displacement error at 1, 3 and 10 frames (mm) | Error of the wrist's displacement over each horizon |
| Preservation | Wrist speed ratio (overall; when ground-truth speed exceeds 0.1 m/s) and predicted speed when ground-truth speed is below 0.02 m/s | Prediction speed over ground-truth speed; 1 matches ground truth |
| Preservation | Wrist lag (frames over ±5) | Offset minimising velocity mismatch; positive means the prediction trails ground truth |
| Coverage | Valid outputs over finite ground-truth frames | Reported before accuracy exclusions |
| Visibility | Clear and occluded strata | Detected frames where every non-wrist joint is known to be externally visible and in frame (clear), or at least one non-wrist joint has a known external occluder (occluded). Unknown and ambiguous frames are excluded from both |
| Inference | Recording-paired and subject-paired bootstrap | 2,000 draws, seed 42, percentile 95% interval of mean differences against the initialiser |

Aggregation follows Section 1.4.4. Intervals describe variation among the evaluated recordings or subjects. They do not establish generalisation to a population.

## 3.9 Integration Methodology

The refined output is exported as one compressed NumPy archive per recording and method (hand axis ordered left, right), in metres with x right, y down and z forward. The principal arrays are shown below.

**Table 3.8** Trajectory export schema (principal arrays; T = source frames)

| Array | Shape | Description |
| --- | --- | --- |
| `joints_camera` | T × 2 × 21 × 3 | Refined camera-space OpenPose-21 joints |
| `joints_relative` | T × 2 × 21 × 3 | The same joints with each wrist subtracted |
| `wrist_camera` | T × 2 × 3 | Camera-space wrist translation |
| `joints_raw_camera` | T × 2 × 21 × 3 | Original estimator coordinates |
| `confidence`, `available`, `valid`, `reconstructed` | T × 2 | Input confidence, detection present, refined output supported, bounded interpolation |
| `mano_rotations` | T × 2 × 16 × 3 × 3 | Canonical-right MANO rotation matrices with camera orientation folded into the root |
| `wrist_rotation_camera` | T × 2 × 3 × 3 | Camera-space wrist rotation |
| `betas` | T × 2 × 10 | Refined MANO shape |
| `frame_indices`, `timestamps`, `meta` | T, T, scalar | Source frame IDs, seconds at 30 Hz, JSON metadata |

Unsupported values are NaN, and consumers must use the validity masks and preserve timestamp gaps. Camera-space output includes egocentric camera movement, so a world- or robot-frame consumer must apply its own transform. Local wrist-to-fingertip vectors are recommended for consumers concerned with finger configuration, because absolute depth retains a measurable bias.

A downstream evaluation (not performed here) should fix one solver, robot model and coordinate mapping, apply it to ground truth, raw WiLoR and the refined tracks on matching contiguous support, and take the robot trajectory generated from ground-truth motion as reference.

## 3.10 Tools, Frameworks, and Hardware

* **Language and environment:** Python 3.10 with a locked `uv` environment (Linux), PyTorch with CUDA 11.7 wheels, `xformers`, NumPy (below 2), SciPy, pandas.
* **Estimator:** WiLoR-mini official release and weights.
* **Hand model:** `smplx` MANO layer with the licensed MANO asset.
* **Tuning:** Optuna (TPE sampler, SQLite study storage) (Akiba et al., 2019).
* **Evaluation and reporting:** custom metrics and HTML report generation (Matplotlib, Plotly).
* **Demonstration:** Streamlit, OpenCV (checkerboard calibration with a pinhole-plus-distortion model), FFmpeg for resampling to 30 Hz.
* **Testing and quality:** pytest and ruff.
* **Hardware:** Intel Core i7-8700 CPU, NVIDIA Quadro P2000 GPU, 128 GB RAM and a 1 TB SSD, running Windows with WSL. The driver reports CUDA 13.0, while the PyTorch and `xformers` packages in the locked environment are CUDA 11.7 builds, chosen for package compatibility.
* **Version control:** Git repository with locked dependencies (`uv.lock`) and the ARCTIC upstream as a submodule.

## 3.11 Validation and Reproducibility Plan

Every reported figure states the dataset split, the number of recordings or subjects, the aggregation unit, and any threshold or hyperparameter choice. All evaluation is deterministic given fixed weights. Training uses fixed seeds. Before any test scoring, a policy file freezes the tuned settings, selected checkpoints, training and validation recording identifiers, split manifest, and SHA-256 hashes of model files, selection files, source modules and parameter files. Full-provenance verification checks that complete manifest during protocol audits, whereas runtime inference, refinement and evaluation verify the frozen weights and matching tuned parameters by content so that deployed bundles can execute independently of the original training split. For the subject-grouped assessment, a protocol file records fold assignments, budgets, source hashes and paired-data hashes, and each fold is frozen before computing outer-test scores. Where a parameter is chosen empirically (smoothing strengths, checkpoint epoch), the search records and training histories are retained, not only the final value.

## 3.12 Ethical and Data-Use Considerations

This project uses only an existing, previously ethics-approved third-party dataset (ARCTIC) and the MANO model under their respective research licences, with no new human-subject data collection, consistent with Chapter 1. No data or MANO assets are redistributed. The dataset's recordings show people performing manipulation tasks. No identifying information is processed beyond what the release already contains. In the demonstration, footage supplied by a user is processed locally and stored only under a local working folder, and the application states that results on arbitrary footage carry no accuracy claim without an independent reference.

## 3.13 Chapter Summary and Evaluation

The methodology pairs every method on the same recordings, separates subjects across folds, and evaluates pose, geometry and wrist motion with measures that expose movement suppression. Coordinate conversion, tuning and selection are frozen before test evaluation. The principal limitation is that empirical guard settings have not been calibrated against downstream robot performance.

# Chapter 4

# Implementation and Testing

This chapter summarises the implementation and reports the evidence for each research question. It gives only the implementation detail needed to understand the pipeline, reproducibility checks and measured results.

## 4.1 Implementation Overview

The `hand_motion` package provides the data pipeline, refinement methods, evaluation tools, command-line interface and trajectory export. A Streamlit application demonstrates dataset and user-footage workflows. The main implementation areas are data preparation, structured and learned refinement, evaluation, and export. The full source tree and commands are documented in the repository guide.

## 4.2 Data Pipeline

### 4.2.1 Extraction and Caching

WiLoR-mini is loaded lazily and run per frame on the resized ego frames. Frames are read ahead by a small thread pool so that the GPU is not starved. For each frame the detector returns boxes, confidence and handedness; a slim record keeps only what downstream code needs (box, confidence, handedness, crop-local 3D keypoints, weak-perspective camera, MANO global orientation, finger pose and shape). Detections are cached per recording, keyed by detection threshold and precision, so that later builds, tuning and training never re-run the network (`--cache-only`). Per frame and per side, the highest-confidence detection is selected.

### 4.2.2 Coordinate Conversion, Pairing and MANO Round-Trip Guard

The crop-local prediction is converted to the real camera using Eq. (3.1) to restore full-image translation and rotating crop-local joints by the rotation taking the optical axis to the ray through the box centre. Ground truth is reconstructed from ARCTIC's MANO parameters through the MANO layer, moved to the camera with the stored extrinsics, and reordered to OpenPose-21. Frames are paired by `frame_index − ioi_offset`, and both index arrays are stored in each recording file along with metadata and a pipeline hash. A recording is regarded as complete only if its stored hash, schema version and split label match the current configuration, so a changed setting cannot silently reuse stale pairs.

Before any MANO-based processing, the cached MANO parameters are decoded through the MANO layer and compared with the raw camera-relative joints. Any recording whose maximum absolute discrepancy exceeds 0.5 mm raises a `ValueError` and is rejected, which guards against handedness, crop-rotation and coordinate-convention errors.

## 4.3 Baselines and Structured Initialisation

**Baselines.** Linear gap filling interpolates joints across interior gaps of at most ten frames. Savitzky–Golay is applied with `scipy.signal.savgol_filter` over each supported segment. The One Euro filter follows the filtered-derivative formulation, with the derivative smoothed at a fixed 1 Hz cutoff and the main cutoff adapting to speed. Output at unsupported frames is NaN.

**Structured initialiser.** For each hand and recording:

1. One confidence-weighted median MANO shape is computed and used for all frames, so bone lengths cannot fluctuate.
2. Root and finger rotations, with the crop correction folded into the root, are interpolated across gaps by spherical interpolation and then smoothed per joint by an iteratively reweighted penalised smoother (Eq. 3.2), and projected back to proper rotations by SVD.
3. The wrist is converted to normalised ray (x/z, y/z) and log-depth, smoothed independently (depth with a stronger penalty), and reconstructed to camera-space translation.

The implementation uses an iteratively reweighted second-difference penalty with confidence weights; the equation above defines the smoother, while the repository contains its implementation.

```

Interior gap frames have zero data weight and are therefore filled by the second-difference penalty, while the supported-segment logic ensures that leading, trailing and longer gaps are never filled. Rotations are decoded through the MANO layer to obtain joints, to which the smoothed wrist is added.

## 4.4 Learned Corrections

### 4.4.1 Features and Network

For each frame the network receives 128 features: raw and stabilised wrist-relative joints (20 non-wrist joints each, scaled by 10, with left-hand x mirrored), raw and stabilised wrist ray and log-depth, confidence (zero where undetected), and an availability flag. The same small residual TCN is used for both corrections:

The network is a residual temporal convolutional model with a zero-initialised three-output head. Its receptive field and correction constraints are specified above; the implementation is maintained in the source repository.

```

Symmetric padding with dilations 1, 2, 4 and 8 gives a 31-frame receptive field (±15 frames), so the network uses 15 future frames. The zero-initialised head makes the untrained network output exactly zero correction, so epoch 0 reproduces the initialiser, which is what allows the initialiser to be an eligible checkpoint.

### 4.4.2 Orientation Correction

The three outputs are scaled by a rotation limit (0.2 rad) and applied as a rotation-vector correction through a numerically stable SO(3) exponential (using `sinc` forms so that gradients are finite at zero). Following Eq. (3.3), the correction is composed with the initialiser's root rotation only; finger rotations, shape and wrist translation are retained.

Because the correction is a proper rotation about the wrist, all intra-hand distances are preserved. The joints are produced by a compact differentiable MANO decoder that computes the 16 joints and the five fingertip vertices without skinning all 778 vertices, and an automated equivalence test compares it with the MANO layer. Training minimises Eq. (3.5).

### 4.4.3 Wrist Correction

The three outputs, scaled by (0.02, 0.02, 0.05), are added to the stabilised wrist's ray and log-depth, and the result is converted back to camera-space translation. Training minimises the mean-centred trajectory loss in Eq. (3.6). At inference, the mean correction over each supported segment is subtracted via Eq. (3.7), preserving the initialiser's average segment placement without ground truth.

### 4.4.4 Assembly

The final trajectory combines the orientation-refined, wrist-relative pose with the wrist-refined translation ($\hat{\mathbf{J}}_t^{\text{final}} = \hat{\mathbf{J}}_t^{\text{ori, rel}} + \hat{\mathbf{p}}_t^{\text{wrist}}$). Before inference, each checkpoint is checked against the motion configuration and the hash of the MANO asset it was trained with, and a mismatch is an error.

## 4.5 Tuning, Training and Policy Freezing

**Tuning.** Each smoothing family is tuned on the validation subject with Optuna (TPE sampler, seed 42, SQLite storage, 20 trials) under Eq. (3.4). The first trial is enqueued at a near-identity setting, so the reference configuration is always evaluated. If no trial satisfies the guards, tuning raises an error and nothing is deployed. Search manifests are compared on resume, so a changed objective cannot extend an old study.

**Training.** Each correction is trained separately on windows drawn from supported segments of training tracks with at least 50 detections. At each epoch the model is scored on the validation tracks, with the initialiser (epoch 0) evaluated first as the reference. A checkpoint is saved only if it satisfies all validation guard limits (Section 3.7.2 and Section 3.7.3) and improves the best selection score. Training stops after 15 epochs without such an improvement, or at 100 epochs. The checkpoint, selection record and history are written atomically.

**Policy freezing.** After both stages are trained, a policy file records stage selections, training and validation recordings, the test subject, the inference convention, and SHA-256 hashes of tuned parameter files, the split manifest, method source modules, and both stages' weights and selection records. Full policy verification recomputes every manifest hash for provenance audits, while runtime inference, refinement and evaluation verify the frozen weights and matching tuned parameters by content. The training routine refuses overlapping training and validation subjects or inclusion of the test subject, and refuses to reuse a completed stage whose settings differ. Exact CLI commands to reproduce the deployment run and three-fold study are documented in Appendix A.

## 4.6 Evaluation Implementation

All methods are scored on the same frames: detected frames common to all non-raw methods, with separate "gap" and "common" subsets for interpolated frames, and a coverage table computed before accuracy exclusions. Metrics are computed by one function shared by the evaluator, the validation loop and the demonstration, so a number means the same thing everywhere. The palm-frame fingertip error builds an orthonormal frame for prediction and ground truth independently, removing whole-hand rotation without fitting the prediction to the ground truth:

Palm-frame error is computed by independently constructing an orthonormal palm basis for prediction and ground truth, which removes global orientation without fitting one hand to the other. The metric implementation is in the evaluation module.

```

Wrist lag is the offset over ±5 frames minimising the mean squared difference between prediction and ground-truth wrist velocity, with positive values meaning the prediction trails ground truth. Derivative metrics require uninterrupted valid stencils, so a gap does not produce spurious spikes. Aggregation follows hand → recording → subject, and the paired bootstrap draws 2,000 resamples (seed 42) across recordings (deployment run) or subjects (three-fold study) to form percentile 95% confidence intervals. The report generator renders the saved tables to HTML and figures, writing the evaluation configuration, cohort, checkpoint paths and scope statements alongside the numbers.

## 4.7 Trajectory Export and Demonstration Application

The export command writes per-recording trajectory archives with camera-space joints, wrist and MANO parameters, support masks and unit/frame metadata. A Streamlit application demonstrates the pipeline on ARCTIC and user-supplied clips, with optional camera calibration. The demo is a supporting artefact: its output on new footage has no accuracy claim without an independent reference, and no retargeter is evaluated in this study.

## 4.8 Implementation Checks

Automated tests cover coordinate and handedness conventions, MANO round trips, bounded gap support, geometry preservation, ground-truth-free inference, validation guards and evidence handling in the demo. Runtime checks reject split leakage, stale or mismatched policies, invalid MANO round trips and tuning runs with no feasible candidate. These checks support implementation claims; the numerical findings are supported by the saved evaluation artefacts, not by tests alone.

## 4.9 Results and Evaluation

All results below are taken from the saved deployment-run (`work/study/eval_test/`) and three-fold (`work/cross_subject/`) evaluation artefacts. Lower errors are better; a speed ratio of one matches ground truth. Interpret subject-level results in light of the development exposure described in Section 1.3.

### 4.9.1 Held-Out Subject (Deployment Run, s06, 36 recordings)

**Table 4.1** Structured initialiser against the complete method on s06 (recording macro average, detected frames)

| Measure | Structured initialiser | Complete refinement | Change |
| --- | --- | --- | --- |
| Wrist-relative joint error (mm) | 17.990 | 11.918 | −6.072 (−33.8%) |
| Palm-frame fingertip error (mm) | 17.278 | 17.278 | 0 |
| Aperture error (mm) | 9.172 | 9.172 | 0 |
| Wrist position error (mm) | 37.276 | 36.406 | −0.870 (−2.3%) |
| Wrist velocity error (mm/s) | 82.432 | 73.611 | −8.821 (−10.7%) |
| Wrist acceleration error (mm/s²) | 1297.510 | 1259.417 | −38.093 (−2.9%) |
| Root-orientation geodesic error (degrees) | 10.465 | 7.831 | −2.634 (−25.2%) |
| Wrist speed relative to ground truth | 0.940 | 0.882 | −0.058 |

The orientation correction was selected at epoch 1 (training ran 16 epochs) and the wrist correction at epoch 5 (20 epochs), and the policy was frozen before the 36 s06 recordings were evaluated. The signed wrist depth bias is −24.21 mm. Root orientation is measured directly via the SO(3) geodesic angle in Table 3.7 between the predicted MANO root matrix and ARCTIC’s ground-truth root matrix after conversion to a common camera frame (ARCTIC’s camera rotation is used only for scoring, never supplied to the model). The fixed-rotation control scores 10.471° on this metric: despite its strong joint-error gain, it does not reduce this direct angle error (paired 95% interval for the change: −0.58° to +0.63°). The learned correction reduces the angle by 2.634° (paired 95% interval: −3.03° to −2.20° across the 36 recordings).

**Table 4.2** Method ladder on s06, detected frames common to the methods

**4.2a Pose and geometry**

| Method | Joint error (mm) | Palm fingertips (mm) | Aperture (mm) |
| --- | --- | --- | --- |
| Raw WiLoR | 18.179 | 17.560 | 9.299 |
| Linear gap filling | 18.179 | 17.560 | 9.299 |
| Savitzky–Golay (tuned) | 18.193 | 17.511 | 9.388 |
| One Euro (tuned) | 18.477 | 17.577 | 9.505 |
| Structured initialiser | 17.990 | 17.278 | 9.172 |
| Fixed-rotation control | 13.979 | 17.278 | 9.172 |
| Orientation correction | 11.918 | 17.278 | 9.172 |
| Wrist correction | 17.990 | 17.278 | 9.172 |
| Complete refinement | 11.918 | 17.278 | 9.172 |

**4.2b Wrist movement**

| Method | Wrist position (mm) | Wrist velocity (mm/s) | Wrist acceleration (mm/s²) | Speed ratio | Wrist lag (frames) |
| --- | --- | --- | --- | --- | --- |
| Raw WiLoR | 38.285 | 208.807 | 9046.661 | 1.469 | 0.097 |
| Linear gap filling | 38.285 | 208.807 | 9046.661 | 1.469 | 0.097 |
| Savitzky–Golay (tuned) | 37.981 | 102.678 | 1849.628 | 1.012 | 0.056 |
| One Euro (tuned) | 39.333 | 132.420 | 3438.429 | 1.067 | 1.056 |
| Structured initialiser | 37.276 | 82.432 | 1297.510 | 0.940 | 0.069 |
| Fixed-rotation control | 37.276 | 82.432 | 1297.510 | 0.940 | 0.069 |
| Orientation correction | 37.276 | 82.432 | 1297.510 | 0.940 | 0.069 |
| Wrist correction | 36.406 | 73.611 | 1259.417 | 0.882 | 0.083 |
| Complete refinement | 36.406 | 73.611 | 1259.417 | 0.882 | 0.083 |

Raw and linear gap filling match on this detected-frame subset because interpolation only changes missing-frame values. Pose-velocity lag is −0.014 frames for the initialiser and complete refinement. A training-fitted depth-offset control worsened s06 wrist placement; its fit and scores are retained in Appendix C.

**Figure 4.5** Projected 2D and camera-space 3D comparison for a representative held-out s06 grasp frame. Each method is shown alongside ground truth; dotted traces indicate ground-truth joints. A shared 3D scale makes wrist translation and hand orientation differences comparable across methods.

![Raw WiLoR, structured MANO initialiser, complete refinement and ground truth on a held-out s06 grasp frame.](docs/report_figures/qualitative_comparison.png)

**Figure 4.6** s06 method ladder across pose, wrist accuracy and motion-preservation metrics. The speed-ratio and lag panels use reference lines at 1 and 0.

> **[INSERT FIGURE 4.6: docs/report_figures/method_ladder.png]**

**Figure 4.7** Wrist-speed trace and nine-frame median speed ratio on a representative s06 recording. This shows the movement suppression alongside frame-level variation.

> **[INSERT FIGURE 4.7: docs/report_figures/wrist_speed.png]**

### 4.9.2 What the Control Shows (RQ1, RQ2)

The constant-rotation control lowers s06 wrist-relative joint error from 17.990 to 13.979 mm; the learned correction reaches 11.918 mm. However, the direct root-angle metric separates these effects: the fixed control is essentially unchanged from the initialiser (10.471° versus 10.465°), whereas the learned correction reaches 7.831°. The learned stage therefore improves direct root-angle error on s06 beyond what the fitted control achieves. This comparison does not isolate whether temporal context is responsible for that gain; the control is a training-fitted diagnostic and may capture persistent dataset or convention differences, so it is not a correction proposed for new footage. The learned joint-error gain also holds against the control for all nine subjects in the outer folds. Its best checkpoint was selected early, so these findings support a compact, guarded correction rather than a claim that the network learned a large general-purpose pose correction.

Aperture and palm-frame fingertip errors are identical to the initialiser's, as the design predicts for a rigid whole-hand rotation. This confirms the geometric-integrity constraint and also shows its limit: the method does not improve finger articulation, so the remaining aperture (9.2 mm) and palm-frame fingertip (17.3 mm) errors are those of the initialiser.

### 4.9.3 Three-Fold Subject-Grouped Robustness (RQ4)

Three independently tuned and trained pipelines tested all nine locally labelled subjects once (301 recordings).

**Table 4.3** Fold-level results

| Fold and test subjects | Joint error, initialiser → refined (mm) | Wrist velocity error, initialiser → refined (mm/s) | Wrist selection |
| --- | --- | --- | --- |
| 1: s01, s05, s09 | 19.60 → 14.91 | 82.00 → 67.54 | Trained correction |
| 2: s04, s06, s08 | 20.11 → 14.49 | 74.66 → 63.85 | Trained correction |
| 3: s02, s07, s10 | 20.28 → 12.88 | 68.82 → 68.82 | Initialiser (fallback) |

**Table 4.4** Nine-subject method comparison, equal-subject averages (n=9)

| Method | Joint error (mm) | Pose velocity error (mm/s) | Pose acceleration error (mm/s²) | Wrist velocity error (mm/s) | Wrist acceleration error (mm/s²) | Wrist speed ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Raw WiLoR | 20.208 | 116.504 | 5084.460 | 197.783 | 8639.892 | 1.671 |
| Savitzky–Golay | 20.036 | 64.789 | 1414.392 | 95.330 | 1626.827 | 1.152 |
| One Euro | 20.274 | 76.671 | 2331.260 | 125.690 | 3681.753 | 1.261 |
| Structured stabiliser | 19.995 | 55.681 | 1138.044 | 75.159 | 1079.206 | 1.080 |
| Complete refinement | 14.093 | 49.786 | 1095.923 | 66.736 | 1070.747 | 1.038 |

Against raw WiLoR, the structured stabiliser reduces pose acceleration error by 3,946 mm/s² (paired subject-bootstrap 95% interval −4,195 to −3,668) and wrist velocity error by 123 mm/s (−129 to −116), with both intervals based on nine subjects. Savitzky–Golay also reduces acceleration error substantially, while One Euro is less effective on these data. The complete refinement further reduces joint error from 20.208 to 14.093 mm and improves it for all nine subjects; its additional wrist-acceleration reduction over the stabiliser is small.

The separate orientation result is a reduction in subject-macro root-angle error from 12.450° to 9.530° (−23.5%). Aperture (9.128 mm) and palm-frame fingertip error (18.068 mm) are unchanged, as expected for a root-only rigid rotation.

**Figure 4.8** Wrist-relative joint error by held-out subject. The paired bars show the initialiser and complete method for all nine test subjects.

> **[INSERT FIGURE 4.8: docs/report_figures/subject_joint_error.png]**

**Figure 4.9** Subject-paired changes in error metrics with 95% bootstrap intervals. Negative values indicate lower error after refinement.

> **[INSERT FIGURE 4.9: docs/report_figures/subject_paired_intervals.png]**

Joint error improves for all nine subjects, including against the training-fitted fixed-rotation control. Wrist position and velocity improve for six subjects. In the third fold, every seed-42 wrist candidate failed the validation guards, so the initialiser was retained for its three subjects. Wrist acceleration improves for four subjects, worsens slightly for two and is unchanged for three. The subject-bootstrap interval for the overall acceleration difference is about −16.72 to −1.21 mm/s² (mean −8.46), which excludes zero but is small relative to the initialiser's 1079 mm/s². The mean absolute deviation of subject wrist-speed ratios from one decreases from 0.093 to 0.069.

Training variability was checked by retraining both networks with two further seeds (43 and 44) on the same folds (Table C.4). Joint-error variation across the three seeds is small (SD 0.021 mm). Wrist velocity varies more (SD 2.69 mm/s), while wrist-position, acceleration and speed-ratio estimates are comparatively stable.

### 4.9.4 Movement Preservation

Movement suppression is a subject-dependent limitation. On the deployment run, the wrist speed ratio moved from 0.940 to 0.882, so the refined wrist moves at about 88% of ground-truth speed. In the three-fold results subject s06 again shows suppression, with refined speed at about 89% of ground truth, although across all nine subjects the ratio's average distance from one fell from 0.093 to 0.069. Because most subjects have a speed ratio above one, the refinement moves wrist speed toward ground truth on average; refined speed falls below ground truth on s06 (0.89) and is marginally below it on s04 (0.99) and s09 (0.98). The wrist guard allowed the speed-ratio deviation to grow by at most 0.05 on the validation subject, but on s06 the deviation grew by about 0.058 (0.060 to 0.118). Tightening the tolerance to 0.02 did not change the outcome: it selected the same wrist checkpoints as the original run in every fold (Tables D.3 and D.4), and the s06 ratio stayed at 0.893, a deviation of 0.107 from one. Guards evaluated on one validation subject do not guarantee movement preservation on a new subject. Because lower velocity and acceleration errors can reflect attenuation as well as accuracy, these gains should be read together with the speed ratios.

### 4.9.5 Refinement Runtime

Refinement-only timing was measured on the workstation described in Section 3.10, using one 24.7-second s06 recording (741 frames at 30 Hz) and reporting the median of repeated warm runs. WiLoR inference, image decoding and video I/O are excluded. The structured initialiser runs on the CPU, and the learned corrections run on the Quadro P2000.

**Table 4.5** Refinement runtime for one 24.7 s recording

| Method | Where it runs | Median time (s) | Seconds per video-second | Frames per second |
| --- | --- | --- | --- | --- |
| Structured initialiser | CPU | 0.450 | 0.0182 | 1,646 |
| Orientation correction (initialiser + network) | CPU and GPU | 0.616 | 0.0249 | 1,203 |
| Wrist correction (initialiser + network) | CPU and GPU | 0.452 | 0.0183 | 1,640 |
| Complete refinement | CPU and GPU | 0.641 | 0.0260 | 1,156 |

Complete refinement takes 0.026 seconds per second of video, about 38 times faster than real time. About 70% of that time (0.450 of 0.641 s) is the CPU-based structured initialiser. The orientation stage adds about 0.17 s, probably because it also decodes joints through the compact MANO decoder, while the wrist stage adds a negligible amount (within timing noise). The two networks have 58,371 parameters each, so the GPU offers little advantage at this size. These are batch-throughput figures for an offline method: because the networks use 15 future frames and the initialiser smooths whole segments, they do not indicate latency in a live loop.

### 4.9.6 Occlusion-Stratified Performance

All 301 cached evaluation recordings contain mesh-based object and contralateral-hand occlusion labels; the evaluator reuses these arrays without rerunning WiLoR. A frame is **occluded** when at least one non-wrist ground-truth joint has a known external occluder. A frame is **clear** only when every non-wrist joint is known externally visible and in frame. Unknown and ambiguous visibility is excluded. The detected-frame macro averages below use seven subjects with valid observations in both strata. Occlusion labels describe external mesh occlusion, not self-occlusion.

**Table 4.6** Clear and externally occluded detected-frame results, equal-subject averages (seven subjects)

| Subset | Method | Joint error (mm) | Pose acceleration error (mm/s²) | Wrist position (mm) | Wrist velocity (mm/s) | Wrist acceleration error (mm/s²) | Speed ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Clear | Raw WiLoR | 17.545 | 4822.261 | 33.768 | 178.631 | 7486.797 | 1.249 |
| Clear | Structured stabiliser | 17.517 | 1408.639 | 33.999 | 87.615 | 1265.834 | 1.034 |
| Clear | Complete refinement | 12.384 | 1288.618 | 34.571 | 76.807 | 1209.086 | 1.014 |
| Occluded | Raw WiLoR | 20.148 | 5744.360 | 43.056 | 225.230 | 10096.028 | 1.924 |
| Occluded | Structured stabiliser | 19.878 | 933.442 | 41.633 | 76.631 | 975.345 | 1.174 |
| Occluded | Complete refinement | 14.958 | 943.918 | 38.870 | 67.176 | 1007.338 | 1.101 |

Raw pose acceleration error rises by 922 mm/s² from clear to occluded frames (4822 to 5744; +19%; paired subject-bootstrap 95% interval for occluded minus clear: 199 to 1645 mm/s², n=7). Raw wrist acceleration also rises (7487 to 10096 mm/s²), but its paired interval includes zero (−176 to 5797 mm/s²). The raw wrist speed ratio increases from 1.249 to 1.924. This supports higher raw pose jitter under the available external-occlusion labels; the wrist-acceleration evidence is less conclusive. After structured stabilisation, pose and wrist acceleration errors are lower in the occluded subset than in the clear subset. The assembled wrist correction lowers wrist velocity error in both groups, while wrist placement and acceleration remain mixed. On deployment subject s06, occluded-frame joint error falls from 19.93 to 14.67 mm, but wrist speed is suppressed (ratio 0.861) and acceleration error rises from 1404 to 1449 mm/s². These results do not support a universal claim that every temporal error worsens under occlusion.

### 4.9.7 Discussion Against the Research Questions

* **RQ1.** Tuned smoothing and structured stabilisation reduce noise, and the structured initialiser provides the reference against which learned gains are measured. Table 4.2b shows that tuned Savitzky–Golay reduces wrist acceleration error substantially relative to raw WiLoR (9047 to 1850 mm/s²) while bringing the speed ratio close to one (1.012). The structured initialiser reduces acceleration error further (1298 mm/s²) and improves joint and wrist-position errors. One Euro is less effective on these s06 recordings, with 3438 mm/s² acceleration error and a 1.067 speed ratio.
* **RQ2.** The learned correction improves s06 joint error and direct root-angle error while preserving finger geometry. The fixed-rotation control improves joint error but not the direct root-angle metric on s06, so the evidence does not support describing the entire control gain as root-angle correction.
* **RQ3.** Answered conditionally. Wrist velocity error fell by about 11% and wrist position by about 4% when the trained correction was selected, but acceleration gains were small, depth bias remained, and the trained correction was rejected for one fold. The wrist correction is the least reliable component.
* **RQ4.** Wrist-relative joint error improves for all nine outer-test subjects. The direct root-angle error falls from 10.47° to 7.83° on s06 and averages 9.50° over the repeated-seed outer-fold runs (seeds 43 and 44). Wrist-movement gains depend on validation selection and show greater seed variation than joint error.


## 4.10 Results Summary

The implementation enforces split, geometry and policy checks. Evaluation shows that structured stabilisation provides the largest temporal improvement, while the orientation correction improves pose and root-angle error. Wrist correction gains are smaller and subject-dependent.

# Chapter 5

# Discussions and Conclusion

This chapter interprets the findings, assesses the objectives and states the main limitations.

## 5.1 Summary

The study evaluates a structured MANO stabiliser and two guarded learned residuals on frozen WiLoR-mini predictions. The stabiliser addresses temporal jitter and short gaps; the learned stages target residual orientation and wrist errors. Comparisons include tuned filters, movement-preservation measures and subject-grouped evaluation. Results remain exploratory because the available subjects informed earlier development.

## 5.2 Achievements

**Table 5.1** Achievement against objectives

| Objective | Outcome | Evidence |
| --- | --- | --- |
| 1. Paired data, structured initialiser and tuned baselines | Achieved | 301 paired recordings across nine subjects; verified crop-to-camera conversion with a 0.5 mm MANO round-trip guard; four baselines tuned under a shared guarded objective |
| 2. Orientation correction | Achieved | Joint error 17.99 → 11.92 mm on s06 and 19.99 → 14.09 mm across nine subjects; lower joint error than the constant-rotation control for all nine subjects; the direct root-angle metric is reported on s06; aperture and fingertip errors unchanged |
| 3. Wrist correction and assembly | Partially achieved | Velocity error −10.7% (s06) and −11.2% (nine subjects); small position and acceleration gains; speed ratio 0.88 on s06; initialiser retained in fold 3 |
| 4. Held-out and subject-grouped evaluation | Achieved | Held-out s06 run (36 recordings) and three-fold assessment (301 recordings), with subject-paired bootstrap intervals |
| 5. Export and demonstration | Achieved | Documented trajectory schema; Streamlit application with dataset and footage modes and guided calibration. Not evaluated with a retargeter |

The main result is the reduction in s06 wrist acceleration error from 9,047 to 1,298 mm/s² after structured stabilisation. Across nine subjects, the learned orientation stage reduces mean joint error from 19.995 to 14.093 mm while preserving aperture and palm-frame fingertip geometry. Wrist correction is only partially successful: velocity error improves modestly, but movement is suppressed for s06 and the learned stage falls back to the stabiliser in one fold.

## 5.3 Contributions

The contribution is a hand-specific refinement pipeline that separates temporal stabilisation from constrained residual correction. Fixed MANO shape and root-only rotation preserve hand geometry by construction, while the guarded selection policy allows the learned stages to make no correction. The evaluation pairs pose accuracy with temporal and movement-preservation measures. The project does not establish improved robot performance because retargeting is outside the evaluated scope.

## 5.4 Limitations and Future Work

The evaluation is exploratory because the available subjects informed development and ARCTIC's official test subject has no released ground truth (Section 1.3). Evidence is limited to WiLoR-mini on ARCTIC egocentric view 0. The method is offline and camera-space; finger articulation and absolute depth bias are not corrected, and wrist correction can suppress movement on a held-out subject. Clear-versus-occluded performance is reported, but occlusion severity and occluder type are not separated. No downstream robot evaluation is available.

The highest-value next steps are to test on additional subjects or datasets, run a receptive-field ablation to determine whether temporal context contributes to the learned orientation gain, and evaluate raw and refined trajectories with one fixed retargeter. A causal version and independent reference data for new footage are longer-term extensions.

## 5.5 Implementation Lessons

Several early defects show why the protocol matters: crop-to-camera conversion and frame pairing had to be verified before evaluating accuracy; a rotation convention mismatch required a round-trip check; and an acceleration-only objective favoured over-smoothed motion. The final pipeline therefore uses explicit coordinate checks, shared fidelity guards and movement metrics alongside acceleration. A training-fitted constant-rotation control also helps distinguish joint-error gains from direct root-angle improvement. The practical lesson is to validate coordinate conventions and smoothing objectives before relying on model complexity.

## 5.6 Conclusion

Frozen WiLoR-mini predictions are temporally unstable on the evaluated egocentric recordings. On s06, the structured MANO stabiliser reduces wrist acceleration error from 9,047 to 1,298 mm/s² and velocity error from 209 to 82 mm/s, outperforming tuned classical filters on acceleration. The learned orientation stage further reduces s06 joint error from 17.99 to 11.92 mm and root-angle error from 10.47° to 7.83°; across nine subjects, joint error falls from 19.995 to 14.093 mm for every subject. Finger geometry is preserved, while wrist correction has modest and conditional benefits and suppresses s06 movement. The method is an offline, camera-space refinement study; whether these improvements benefit a retargeted robot remains untested.


---

# References

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). ACM. [https://doi.org/10.1145/3292500.3330701](https://doi.org/10.1145/3292500.3330701)

Bai, S., Kolter, J. Z., & Koltun, V. (2018). *An empirical evaluation of generic convolutional and recurrent networks for sequence modeling* (arXiv:1803.01271). arXiv. [https://doi.org/10.48550/arXiv.1803.01271](https://doi.org/10.48550/arXiv.1803.01271)

Casiez, G., Roussel, N., & Vogel, D. (2012). 1€ filter: A simple speed-based low-pass filter for noisy input in interactive systems. In *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems* (pp. 2527–2530). Association for Computing Machinery. [https://doi.org/10.1145/2207676.2208415](https://doi.org/10.1145/2207676.2208415)

Chao, Y.-W., Yang, W., Xiang, Y., Molchanov, P., Handa, A., Tremblay, J., Narang, Y. S., Van Wyk, K., Iqbal, U., Birchfield, S., Kautz, J., & Fox, D. (2021). DexYCB: A benchmark for capturing hand grasping of objects. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 9044–9053). IEEE. [https://doi.org/10.1109/CVPR46437.2021.00893](https://doi.org/10.1109/CVPR46437.2021.00893)

Eilers, P. H. C. (2003). A perfect smoother. *Analytical Chemistry, 75*(14), 3631–3636. [https://doi.org/10.1021/ac034173t](https://doi.org/10.1021/ac034173t)

Fan, Z., Taheri, O., Tzionas, D., Kocabas, M., Kaufmann, M., Black, M. J., & Hilliges, O. (2023). ARCTIC: A dataset for dexterous bimanual hand-object manipulation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 12943–12954). IEEE. [https://doi.org/10.1109/CVPR52729.2023.01244](https://doi.org/10.1109/CVPR52729.2023.01244)

Hampali, S., Rad, M., Oberweger, M., & Lepetit, V. (2020). HOnnotate: A method for 3D annotation of hand and object poses. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 3196–3206). IEEE. [https://doi.org/10.1109/CVPR42600.2020.00326](https://doi.org/10.1109/CVPR42600.2020.00326)

Handa, A., Van Wyk, K., Yang, W., Liang, J., Chao, Y.-W., Wan, Q., Birchfield, S., Ratliff, N. D., & Fox, D. (2020). DexPilot: Vision-based teleoperation of dexterous robotic hand-arm system. In *2020 IEEE International Conference on Robotics and Automation (ICRA)* (pp. 9164–9170). IEEE. [https://doi.org/10.1109/ICRA40945.2020.9196720](https://doi.org/10.1109/ICRA40945.2020.9196720)

Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics, 35*(1), 73–101. [https://doi.org/10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732)

Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering, 82*(1), 35–45. [https://doi.org/10.1115/1.3662552](https://doi.org/10.1115/1.3662552)

Pavlakos, G., Shan, D., Radosavovic, I., Kanazawa, A., Fouhey, D., & Malik, J. (2024). Reconstructing hands in 3D with transformers. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 9826–9836). IEEE. [https://doi.org/10.1109/CVPR52733.2024.00938](https://doi.org/10.1109/CVPR52733.2024.00938)

Potamias, R. A., Zhang, J., Deng, J., & Zafeiriou, S. (2024). *WiLoR: End-to-end 3D hand localization and reconstruction in-the-wild* (arXiv:2409.12259). arXiv. [https://doi.org/10.48550/arXiv.2409.12259](https://doi.org/10.48550/arXiv.2409.12259)

Qin, Y., Yang, W., Huang, B., Van Wyk, K., Su, H., Wang, X., Chao, Y.-W., & Fox, D. (2023). AnyTeleop: A general vision-based dexterous robot arm-hand teleoperation system. In *Robotics: Science and Systems XIX*. Robotics: Science and Systems Foundation. [https://doi.org/10.15607/RSS.2023.XIX.015](https://doi.org/10.15607/RSS.2023.XIX.015)

Romero, J., Tzionas, D., & Black, M. J. (2017). Embodied hands: Modeling and capturing hands and bodies together. *ACM Transactions on Graphics, 36*(6), Article 245. [https://doi.org/10.1145/3130800.3130883](https://doi.org/10.1145/3130800.3130883)

Savitzky, A., & Golay, M. J. E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry, 36*(8), 1627–1639. [https://doi.org/10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047)

Warmshao. (n.d.). *WiLoR-mini* [Computer software]. GitHub. [https://github.com/warmshao/WiLoR-mini](https://github.com/warmshao/WiLoR-mini)

Zeng, A., Yang, L., Ju, X., Li, J., Wang, J., & Xu, Q. (2022). SmoothNet: A plug-and-play network for refining human poses in videos. In S. Avidan, G. Brostow, M. Cissé, G. M. Farinella, & T. Hassner (Eds.), *Computer Vision – ECCV 2022* (Vol. 13677, pp. 625–642). Springer. [https://doi.org/10.1007/978-3-031-19781-9_36](https://doi.org/10.1007/978-3-031-19781-9_36)

Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C.-L., & Grundmann, M. (2020). *MediaPipe Hands: On-device real-time hand tracking* (arXiv:2006.10214). arXiv. [https://doi.org/10.48550/arXiv.2006.10214](https://doi.org/10.48550/arXiv.2006.10214)

Zhang, Z. (2000). A flexible new technique for camera calibration. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 22*(11), 1330–1334. [https://doi.org/10.1109/34.888718](https://doi.org/10.1109/34.888718)

Zimmermann, C., Ceylan, D., Yang, J., Russell, B., Argus, M., & Brox, T. (2019). FreiHAND: A dataset for markerless capture of hand pose and shape from single RGB images. In *Proceedings of the IEEE/CVF International Conference on Computer Vision* (pp. 813–822). IEEE. [https://doi.org/10.1109/ICCV.2019.00090](https://doi.org/10.1109/ICCV.2019.00090)

---

# Appendices

## Appendix A: Reproduction Guide

**Environment.** Linux, Python 3.10, `uv sync --locked --group dev`. Obtain ARCTIC and the licensed MANO assets through their upstream procedures. The defaults are `third_party/arctic/data/arctic_data/data` and `third_party/arctic/data/body_models`, which can be overridden with `ARCTIC_ROOT` and `MANO_DIR`. `WORK_DIR` defaults to `work`.

**Data.**

```bash
.venv/bin/python scripts/01_build_dataset.py --cap 0 --cache-only

```

For external mesh visibility, first install the optional `trimesh` and `rtree` packages, then annotate the paired cache without rerunning WiLoR or rebuilding GT:

```python
from pathlib import Path
from hand_motion._core.config import Config
from hand_motion._core.data.visibility import annotate_sequences

annotate_sequences(
    Path("work/seqs"),
    Config(),
    Path("work/report_additions/placeholders/visibility_annotation"),
)
```

The reported run used eight size-balanced worker batches with numerical-library threads limited to one. The per-recording annotation summary is saved as `work/report_additions/placeholders/visibility_annotation/annotation.json`.

**Deployment run.**

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python scripts/02_tune_motion.py --trials 20
.venv/bin/python scripts/03_train_neural.py
.venv/bin/python scripts/04_evaluate.py --split val  --output work/study/eval_val
.venv/bin/python scripts/04_evaluate.py --split test --output work/study/eval_test
.venv/bin/python -m hand_motion.cli report work/study/eval_test

```

**Three-fold study.**

```bash
MPLCONFIGDIR=/tmp/fyp-matplotlib OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -u scripts/06_cross_subject.py

```

**Supplemental analyses.**

```bash
.venv/bin/python scripts/04_evaluate.py --split test --output work/report_additions/eval_test_orientation
.venv/bin/python scripts/07_report_extensions.py --mode depth-control
.venv/bin/python scripts/07_report_extensions.py --mode runtime
.venv/bin/python scripts/07_report_extensions.py --mode seeds --seeds 43 44
.venv/bin/python scripts/10_fill_report_placeholders.py
.venv/bin/python scripts/11_occlusion_analysis.py
.venv/bin/python scripts/12_subject_temporal_analysis.py

```

**Export.**

```bash
.venv/bin/python -m hand_motion.cli refine --split test --methods refined --output work/study/refined

```

**Table A.1** Evaluation outputs

| File | Meaning |
| --- | --- |
| `summary.csv`, `summary.txt` | Recording-macro-average results |
| `tracks.csv`, `recordings.csv`, `subjects.csv` | Hand, recording and subject results |
| `paired.csv` (`paired_subjects.csv` in the three-fold study) | Paired bootstrap differences against the structured initialiser |
| `coverage.csv`, `coverage_summary.csv` | Output support before accuracy exclusions |
| `evaluation.json`, `protocol.json` | Cohort, configurations, checkpoints, assignments, budgets and hashes |
| `report.html`, `figures/` | Report rendered from saved tables |
| `work/report_additions/provenance/` | Pre-extension study policy and fold-protocol manifests, retaining their original source hashes |
| `work/report_additions/eval_test_orientation/summary.csv`, `paired.csv` | s06 direct MANO root-angle metric and paired recording bootstrap |
| `work/report_additions/depth_offset/summary.csv`, `fit.json` | Training-fitted log-depth control and its train-only fit |
| `work/report_additions/refinement_runtime.json` | Refinement timing per method (initialiser on CPU, learned stages on GPU), with frame count and repeat protocol |
| `work/report_additions/seeds/fold_seed_macro.csv`, `variability_summary.csv` | Per-fold seed metrics and across-seed variability summary |
| `work/report_additions/seeds/` | Supplemental seed 43/44 checkpoints, scores and selections |
| `work/report_additions/placeholders/dataset_coverage.csv` | Corpus coverage and mesh-derived visibility labels for Table 3.1 |
| `work/report_additions/placeholders/visibility_annotation/annotation.json` | Per-recording and per-hand summary of the 301 mesh-visibility annotations |
| `work/report_additions/placeholders/seed42_fold_subjects.csv`, `seed42_root_angle_folds.csv`, `root_angle_macro.csv` | Frozen seed-42 fold evaluation of root-orientation geodesic error |
| `work/report_additions/placeholders/` | Fold-level CSVs generated by `scripts/10_fill_report_placeholders.py` |
| `work/report_additions/occlusion/occlusion_methods.csv` | Subject-macro clear/occluded method metrics, including raw WiLoR |
| `work/report_additions/occlusion/occlusion_paired_contrasts.csv` | Paired subject-bootstrap intervals for occluded-minus-clear changes |
| `work/report_additions/temporal/temporal_methods.csv` | Nine-subject temporal metrics for raw, tuned filters, stabiliser and complete refinement |
| `work/report_additions/temporal/temporal_paired_vs_raw.csv` | Paired subject-bootstrap intervals for method changes from raw WiLoR |
| `docs/report_figures/qualitative_comparison.png` | Held-out s06 2D and 3D comparison for Figure 4.5 |

**Provenance of the reported results.**

The values below identify the saved study run as originally frozen. They do not describe the current source snapshot: later code and report updates changed the repository. Treat the run artifacts and their recorded weights and tuned parameters as the provenance for the published numbers; a full current-source provenance claim requires rerunning and freezing the protocol against the final commit.


| Item | Value |
| --- | --- |
| Base repository commit | `ca7096cfca9956cba1bdc0c8d899cc78fafdc108` (working tree contained uncommitted changes when these additions were generated) |
| Pair files and visibility labels | 301 cached sequences in `work/seqs/`, accumulated from multiple prediction-cache shards and prior builds; the original builder configs had mesh mining disabled. External object/other-hand visibility labels were subsequently added to all 301 cached files with a 1 mm depth tolerance, without rebuilding WiLoR predictions or policies. |
| Main study policy timestamp | 7 December 2026, 10:42:25 +08:00 (`work/study/models/policy.json`) |
| Locked environment (`uv.lock` SHA-256) | `e33dff55e23258b8c158cddeb6dd9f997f2ecbb030e595bebeba196fcdad2ccc` |
| Visibility tooling | `trimesh 5.2.2` and `rtree 1.4.1` installed from the local uv cache into the ignored `.venv`; these optional packages are not included in `uv.lock`. |
| Machine | Intel Core i7-8700, Quadro P2000, 128 GB RAM, WSL (Section 3.10) |

## Appendix B: Trajectory Reader Example

```python
import json, sys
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

## Appendix C: Supplementary Results Tables

All values use detected frames from each subject’s outer-test fold model (not the single s06 deployment model). Subject rows are equally weighted; full hand- and recording-level outputs remain in the CSV files under `work/cross_subject/`.

**Table C.1** Per-subject initialiser and complete-refinement results

| Subject | Joint error (mm) | Wrist position (mm) | Wrist velocity (mm/s) | Wrist acceleration (mm/s²) | Speed ratio |
| --- | --- | --- | --- | --- | --- |
| s01 | 19.12 → 16.23 | 45.13 → 43.81 | 81.62 → 66.08 | 1092.73 → 1084.47 | 1.20 → 1.14 |
| s02 | 19.46 → 14.87 | 40.78 → 40.78 | 68.78 → 68.78 | 928.52 → 928.52 | 1.16 → 1.16 |
| s04 | 17.21 → 13.44 | 29.93 → 25.66 | 76.62 → 62.37 | 998.12 → 974.76 | 1.04 → 0.99 |
| s05 | 25.09 → 16.69 | 45.16 → 43.21 | 92.83 → 77.41 | 1272.93 → 1277.28 | 1.14 → 1.06 |
| s06 | 17.99 → 12.33 | 37.28 → 36.21 | 82.43 → 73.97 | 1297.51 → 1274.19 | 0.94 → 0.89 |
| s07 | 23.51 → 11.70 | 26.88 → 26.88 | 62.29 → 62.29 | 877.55 → 877.55 | 1.04 → 1.04 |
| s08 | 25.11 → 17.69 | 60.14 → 59.67 | 64.92 → 55.20 | 1044.33 → 1045.64 | 1.12 → 1.08 |
| s09 | 14.58 → 11.82 | 31.75 → 27.77 | 71.55 → 59.12 | 1149.19 → 1122.34 | 1.07 → 0.98 |
| s10 | 17.88 → 12.06 | 27.35 → 27.35 | 75.39 → 75.39 | 1051.97 → 1051.97 | 1.01 → 1.01 |

**Table C.2** Tuned smoothing parameters by fold

| Fold | Savitzky–Golay window / order | One Euro minimum cutoff / beta | Pose / wrist-XY / wrist-depth smoothness |
| --- | --- | --- | --- |
| 1 | 15 / 2 | 3.560 / 12.395 | 10 / 1 / 10 |
| 2 | 15 / 3 | 3.169 / 2.074 | 10 / 1 / 100 |
| 3 | 15 / 3 | 2.547 / 9.078 | 10 / 1 / 100 |

**Table C.3** Neural checkpoint selection by fold

| Fold | Orientation selected epoch / trained epochs | Wrist selected epoch / trained epochs | Wrist fallback to initializer |
| --- | --- | --- | --- |
| 1 | 12 / 27 | 9 / 24 | No |
| 2 | 5 / 20 | 7 / 22 | No |
| 3 | 1 / 16 | 0 / 15 | Yes |

**Table C.4** Across-fold seed variability. Each seed value is the equal-subject macro average over the three outer folds. Lower error is better; speed ratio is prediction / ground truth.

| Metric | Seed 42 | Seed 43 | Seed 44 | SD across available seeds |
| --- | --- | --- | --- | --- |
| Joint error (mm) | 14.093 | 14.076 | 14.118 | 0.021 (n=3) |
| Root-orientation geodesic error (degrees) | 9.530 | 9.525 | 9.472 | 0.032 (n=3) |
| Wrist position error (mm) | 36.816 | 35.651 | 35.631 | 0.678 (n=3) |
| Wrist velocity error (mm/s) | 66.736 | 61.849 | 62.342 | 2.691 (n=3) |
| Wrist acceleration error (mm/s²) | 1070.747 | 1064.877 | 1069.417 | 3.078 (n=3) |
| Wrist speed ratio | 1.038 | 1.013 | 1.015 | 0.014 (n=3) |
| Wrist lag (frames) | 0.065 | 0.087 | 0.060 | 0.014 (n=3) |

Method coverage is available in `work/cross_subject/coverage_summary.csv`; per-recording and per-subject tables are in `recordings.csv` and `subjects.csv`. The supplemental direct-angle, depth-control, runtime and repeated-seed outputs are listed in Appendix A.
