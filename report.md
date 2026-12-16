# Structured Offline Refinement of Monocular 3D Hand Motion for Dexterous Humanoid Hand Retargeting: Learned Whole-Hand Orientation and Wrist-Movement Correction of WiLoR Predictions on ARCTIC

## Abstract

Vision-based motion capture offers a low-cost way to give dexterous humanoid hands human demonstrations, but monocular 3D hand estimates can have whole-hand orientation error and unreliable wrist movement. Temporal smoothing reduces jitter but cannot correct systematic orientation error and can suppress genuine motion, while unconstrained learned refiners risk distorting the finger geometry that retargeting depends on. This project develops an offline refinement method for frozen WiLoR-mini predictions that preserves stabilised finger articulation. It processes single-camera egocentric footage of both hands from ARCTIC in camera coordinates; retargeter training and robot-space evaluation are excluded. A structured MANO initialiser fixes one confidence-weighted hand shape per recording, robustly smooths joint rotations and wrist ray and log-depth, and bridges gaps of up to ten frames. Two small temporal convolutional networks then learn independent corrections: a bounded rotation applied only to the MANO root, which leaves bone lengths and thumb-to-fingertip apertures intact, and a wrist-trajectory correction supervised on mean-centred shape. Validation guards select checkpoints and permit fallback to the initialiser. Tuned Savitzky–Golay, One Euro and structured smoothing serve as baselines, alongside training-fitted constant-rotation and depth-offset controls. Evaluation uses camera-aligned joint error, direct MANO root-angle error, palm-frame fingertip and aperture errors, and wrist position, velocity, acceleration, speed-ratio and lag measures, with paired bootstrap intervals. On held-out subject s06, joint error fell from 17.99 to 11.92 mm and root-angle error from 10.47° to 7.83°. Across a three-fold subject-grouped assessment of nine subjects and 301 recordings, joint error fell from 19.99 to 14.09 mm, improving for every subject, while aperture and fingertip errors matched the initialiser. Wrist velocity error fell by 11%, but position and acceleration gains were small, depth bias persisted, and wrist speed was suppressed on s06. The findings are exploratory because all subjects informed earlier development.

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


* 1.5 Chapter Summary and Evaluation

2. Literature Review

* 2.1 Monocular 3D Hand Pose and Mesh Estimation
* 2.2 Datasets, Evaluation Conventions, and Hand Representation
* 2.3 Temporal Refinement and Retargeting Requirements
* 2.4 Chapter Summary and Evaluation

3. Methodology

* 3.1 Research Design and Overall Approach
* 3.2 System Requirements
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
* 4.8 Testing
* 4.9 Results and Evaluation
* 4.10 Requirements Verification
* 4.11 Chapter Summary and Evaluation

5. Discussions and Conclusion

* 5.1 Summary
* 5.2 Achievements
* 5.3 Contributions
* 5.4 Limitations and Future Improvements
* 5.5 Issues and Solutions
* 5.6 Conclusion

References · Appendices

---

# Chapter 1

# Introduction

Section 1.1 describes the background of vision-based control of dexterous humanoid hands and the role that monocular hand pose estimation plays within it. Section 1.2 identifies the problem this project addresses and formalises it into a problem statement, an aim, a statement of contribution, four research questions and five objectives. Section 1.3 states the evidential status of the results, given that every available subject informed earlier development of the method. Section 1.4 defines the scope of the project, stating explicitly which functions are included and which are excluded. Section 1.5 summarises and evaluates the chapter.

## 1.1 Background of the Study

Dexterous humanoid hands are multi-fingered robotic end-effectors designed to approximate the kinematic structure and manipulation capability of the human hand. Controlling such a hand is difficult for the same reason it is useful: it has a high number of actuated degrees of freedom. Programming joint trajectories directly for a hand with twenty or more degrees of freedom is impractical for most tasks. This has motivated learning from human demonstration, in which a person performs the task and the robot reproduces the motion, either live through teleoperation or offline from recorded demonstrations.

Traditional demonstration interfaces for multi-fingered hands rely on specialised hardware such as data gloves, exoskeletons or motion-capture rigs. These are accurate but expensive and intrusive. Vision-based approaches observe the operator's bare hand with an ordinary camera and infer the required robot commands from video. Handa et al. (2020) demonstrated the viability of this approach with DexPilot, a low-cost depth-based system that controlled a 23-degree-of-actuation robotic hand-arm platform purely by observing the bare human hand. Subsequent systems such as AnyTeleop (Qin et al., 2023) generalised the idea across robot hands and camera configurations.

### 1.1.1 The Vision-Based Retargeting Pipeline

A vision-based pipeline for driving a dexterous hand from video can be decomposed into three stages:

1. **Perception.** A monocular video stream of the human hand is converted into a structured description of its configuration, typically 3D joint positions or a parametric hand mesh, together with the wrist's position and orientation.
2. **Refinement.** The raw per-frame estimates are corrected and stabilised over time to remove jitter, systematic bias and short detection dropouts.
3. **Retargeting.** The human hand configuration is mapped onto the joint space of the target robot hand, which has different proportions, degrees of freedom and joint limits.

This project addresses Stage 2. It takes the output of a frozen, pretrained perception model, WiLoR-mini, and produces refined hand trajectories for a downstream retargeting stage. It forms the perception and refinement component of a two-member project; this study exports trajectories for a downstream retargeter but does not assess the integrated robot task. The stages are connected by a documented trajectory file containing camera-space joints, wrist translation and rotation, MANO rotation matrices, shape, and validity masks (Section 3.9).

The distinguishing characteristic of this setting, compared with the benchmark settings for which hand pose estimators were designed, is that the output feeds a motion-reproduction process. Errors that are tolerable when annotating individual images become consequential here. A constant error in whole-hand orientation rotates every fingertip vector that the retargeter will try to reproduce. Noise in wrist position becomes noise in arm motion. Aggressive smoothing that removes this noise can also remove the operator's intended movement.

## 1.2 Problem Statement, Aim, and Objectives

### 1.2.1 Problem Statement

Monocular 3D hand pose and mesh estimation has advanced rapidly. Lightweight pipelines such as MediaPipe Hands (Zhang et al., 2020) achieve real-time inference on mobile hardware, while large transformer-based models such as HaMeR (Pavlakos et al., 2024) and its successor WiLoR (Potamias et al., 2024) have improved reconstruction accuracy and robustness by scaling model capacity and training data.

These models are nevertheless developed and evaluated against an objective only partially aligned with the needs of motion retargeting. The dominant convention reports per-frame geometric accuracy, typically Mean Per Joint Position Error (MPJPE) and its Procrustes-aligned variant (PA-MPJPE), on benchmarks such as FreiHAND (Zimmermann et al., 2019). This convention leaves five requirements of the retargeting use case unaddressed:

* **Whole-hand orientation bias.** PA-MPJPE removes global rotation, scale and translation before measuring error, so a persistent error in how the whole hand is rotated is invisible to it. In egocentric footage, where the camera moves with the wearer and hand orientation relative to the camera changes continuously, such bias directly corrupts the wrist-to-fingertip vectors a retargeter consumes.
* **Wrist trajectory quality.** The wrist's camera-space position and movement determine arm and hand placement. Monocular depth is ambiguous, so wrist estimates carry noise and a persistent depth bias that per-frame metrics expressed relative to the wrist do not reveal.
* **The smoothing trade-off.** Temporal filters reduce jitter, but a filter strong enough to be useful can also suppress genuine motion. Zeng et al. (2022) note that low-pass filtering with a long window reduces jitter at the cost of precision, and a lower acceleration error alone can therefore reflect over-smoothing rather than improvement. Smoothing methods need to be tuned fairly and judged against measures that expose movement suppression.
* **Geometric integrity.** A learned refiner that edits joint coordinates freely can alter bone lengths and finger apertures, the very quantities a retargeter needs to reproduce grasp configuration. A refinement should improve what it targets without silently degrading what it should preserve.
* **Generalisation across people.** Learned refinement is easily evaluated on subjects it has effectively already seen. Whether corrections transfer to a person excluded from training and checkpoint selection is the relevant question for any practical use.

The problem this project addresses can therefore be stated as follows:

> Frozen monocular hand pose estimators produce egocentric hand trajectories whose whole-hand orientation and wrist movement are inaccurate in ways that per-frame benchmark metrics and generic temporal smoothing do not resolve. There is no established method that improves orientation and wrist-movement accuracy beyond tuned smoothing while preserving finger geometry and movement amplitude, and whose benefit has been tested on people excluded from training and checkpoint selection.

### 1.2.2 Aim

To develop and evaluate an offline refinement method that improves the whole-hand orientation accuracy and wrist-movement fidelity of frozen WiLoR-mini hand-motion predictions, relative to tuned temporal smoothing, while preserving stabilised finger geometry, for use as input to dexterous-hand motion retargeting.

### 1.2.3 Statement of Contribution

The project's primary contributions are the following artefacts and the evidence that evaluates them:

1. **A structured MANO initialiser.** It uses one confidence-weighted hand shape per hand and recording, robustly smoothed joint rotations projected back to proper rotations, independently smoothed wrist ray and log-depth, and bounded gap filling that never extrapolates.
2. **Two independent learned corrections.** A whole-hand orientation correction restricted to the MANO root rotation, and a wrist-movement correction supervised on mean-centred trajectory shape. Each is a small temporal convolutional network (58,371 parameters) with a zero-initialised head, so the untrained model reproduces the initialiser exactly. Each is selected independently under validation guards that allow fallback to the initialiser.
3. **A guarded, fair baseline protocol.** Savitzky–Golay, One Euro and structured smoothing are tuned on validation data with the same budget and the same fidelity-guarded objective. A constant rotation fitted on training data controls for persistent orientation bias.
4. **An evaluation protocol** that measures what retargeting needs: camera-aligned wrist-relative joint error, direct MANO root-orientation geodesic error, palm-frame fingertip error, aperture error, and wrist velocity, acceleration, speed-ratio, displacement and lag, with clear-versus-occluded stratification. It aggregates equally over hands, recordings and subjects, and reports subject-paired bootstrap intervals.
5. **A documented trajectory handoff and demonstration application** that process ARCTIC recordings or new footage (with guided camera calibration) and export refined trajectories in a fixed schema.

The reported accuracy results quantify how well these artefacts work. They do not claim that the method improves robot performance, which is outside this project's scope.

This project is also aligned with the United Nations Sustainable Development Goals, contributing primarily to SDG 9 (Industry, Innovation and Infrastructure). It advances the perception infrastructure on which low-cost, vision-based programming of dexterous robotic hands depends, a technology relevant to flexible automation in manufacturing and to manipulation in hazardous environments.

### 1.2.4 Research Questions

* **RQ1:** How much do tuned temporal smoothing and structured MANO stabilisation improve frozen WiLoR-mini predictions on held-out recordings, and what do they cost in preserved movement amplitude and timing?
* **RQ2:** Can a learned correction restricted to whole-hand orientation reduce wrist-relative joint error beyond a training-fitted constant rotation, while leaving finger aperture and palm-frame fingertip geometry unchanged?
* **RQ3:** Can a learned wrist-movement correction improve wrist velocity and acceleration accuracy beyond the structured initialiser without suppressing movement or worsening wrist placement?
* **RQ4:** Do the gains of the assembled method hold for subjects excluded from training, tuning and checkpoint selection, across subject-grouped folds?

### 1.2.5 Objectives

1. To build a paired dataset of ARCTIC ground truth and frozen WiLoR-mini predictions in a verified camera-frame convention; to implement the structured initialiser; and to implement and tune four baselines (raw, linear gap filling, Savitzky–Golay, One Euro) under a common guarded objective, reporting their accuracy and movement-preservation behaviour (RQ1).
2. To design, train and select a whole-hand orientation correction that acts only on the MANO root rotation, and to evaluate it against the structured initialiser and a training-fitted constant-rotation control, scoring orientation directly with a MANO root-angle metric as well as through joint error (RQ2).
3. To design, train and select a wrist-movement correction supervised on mean-centred trajectory shape, to assemble it with the orientation correction, and to evaluate wrist position, velocity, acceleration, speed ratio and lag (RQ3).
4. To evaluate the frozen assembled pipeline on a held-out subject and in a three-fold subject-grouped assessment covering every locally labelled subject, reporting per-subject results and subject-paired bootstrap intervals (RQ4).
5. To provide a documented trajectory export and a demonstration application, including guided camera calibration and a video adapter, so that the refined output can be consumed by a retargeting stage and shown on new footage.

## 1.3 Note on Evidence Status and Prior Subject Exposure

The subjects used to evaluate the final method also informed earlier exploratory development: model variants, loss weights and architectural choices were compared on them before the final protocol was fixed. The evaluations reported in this report are therefore **fixed-protocol robustness evidence, not a confirmatory test on untouched data**. The official ARCTIC test subject (s03) has withheld ground truth, so no locally scorable subject has been entirely unseen. Training variability is estimated with three seeds per fold, but this does not remove the exploratory status of the subject-level evaluation. These constraints are stated here so that the results in Chapter 4 are read at their proper strength, and they are revisited in Chapter 5.

## 1.4 Project Scope

### 1.4.1 In Scope

* **Paired dataset construction.** Pairing frozen WiLoR-mini predictions with ARCTIC ground truth for egocentric view 0 at 30 Hz, in camera-frame metres and OpenPose-21 joint order, using the original frame numbers and each subject's annotation offset.
* **Baselines.** Raw WiLoR-mini output, linear gap filling, Savitzky–Golay and One Euro filtering, each tuned on a validation subject.
* **Structured initialisation.** Fixed per-recording hand shape, robust rotation smoothing, wrist ray and log-depth smoothing, and bounded gap filling.
* **Learned refinement.** A whole-hand orientation correction and a wrist-movement correction, each selected independently under validation guards, and their assembly.
* **Controls.** A training-fitted constant rotation (the fixed-rotation control) and the structured initialiser as the reference for paired comparisons.
* **Evaluation.** A held-out-subject evaluation (s06) and a three-fold subject-grouped robustness assessment of all nine locally labelled subjects (301 recordings).
* **Export and demonstration.** Trajectory export in a documented schema, a Streamlit demonstration for ARCTIC recordings and new footage, a video adapter, and guided camera calibration.
* **Visibility-stratified analysis.** Detected-frame results reported separately for clear and externally occluded frames, using the cached mesh-based object and contralateral-hand visibility labels.

### 1.4.2 Out of Scope

* Design or implementation of the retargeting stage, and any evaluation in robot space, in a physics simulator or on physical hardware.
* Training or fine-tuning a pose estimator. Only the publicly released pretrained WiLoR-mini weights are used, unmodified.
* Real-time or strictly causal operation. The method uses future frames (a 15-frame look-ahead in the networks and whole-segment smoothing and anchoring), so it is an offline method. Live processing is discussed as future work only.
* Correction of articulated finger pose and of absolute wrist depth bias. Finger articulation is stabilised but not learned, and depth bias is measured and reported, not corrected.
* World-frame refinement. Refinement and evaluation use camera coordinates, which include egocentric camera movement. A world- or robot-frame consumer must supply its own camera transform.
* Human-subject studies of any kind, and collection of new labelled data.
* Estimator comparison. A single estimator is refined. Other estimators (for example MediaPipe Hands) are discussed in the literature review but are not evaluated.
* Occlusion severity analysis, per-occluder (object versus other hand) breakdowns and occlusion-aware training. Only a clear versus externally-occluded split is reported.

### 1.4.3 Support and Eligibility Criteria (for Objectives 1 to 4)

A frame is *detected* if WiLoR-mini returned a hand of the given side with finite joints and positive wrist depth. A frame is *supported* if it is detected, or if it lies inside an interior gap of at most ten frames bounded by detections on both sides. Leading, trailing and longer gaps remain unsupported and are output as NaN. Accuracy is scored on detected frames shared by all compared methods. Short-gap frames are reported separately, and coverage is reported before accuracy exclusions. A hand track enters accuracy evaluation only if it has at least 50 detections.

### 1.4.4 Metric and Aggregation Protocol (for Objectives 1 to 4)

All accuracy metrics are computed without fitting the prediction to ground truth (no Procrustes alignment, no scale fitting). Frames are averaged within each hand, hands within each recording, and recordings equally within a subject. In the subject-grouped assessment, subjects then receive equal weight. Paired differences against the structured initialiser are summarised with 2,000 bootstrap draws (seed 42). The resampling unit is the recording in the deployment run and the subject in the three-fold assessment. Metric definitions are given in Section 3.8.

### 1.4.5 Data Used

ARCTIC (Fan et al., 2023) is used under its research licence and the MANO hand model (Romero et al., 2017) under its licence, for benchmarking and offline evaluation only. No data or MANO assets are redistributed. No new human-subject data are collected beyond the use of this existing, previously ethics-approved dataset. For user-supplied footage in the demonstration, processing is local and nothing is uploaded.

## 1.5 Chapter Summary and Evaluation

This chapter established that vision-based control of dexterous hands depends on refined motion estimates, and that the mainstream evaluation of hand pose estimators does not measure the properties retargeting needs: orientation-sensitive accuracy, wrist-movement fidelity, preserved finger geometry and movement amplitude, and behaviour on unseen subjects. The problem was stated as the absence of a refinement method that improves orientation and wrist movement beyond tuned smoothing while preserving finger geometry. The contribution was stated as a structured initialiser, two independently selected learned corrections, a fair baseline protocol, a retargeting-oriented evaluation protocol, and a documented handoff and demonstration.

The principal strength of this framing is that each requirement is testable offline with a public dataset that supplies MANO ground truth, a frozen public estimator and no robot hardware, which suits the constraints of an undergraduate final year project. The objectives map onto the research questions, and each yields a distinct, reportable result. At the same time, scoping the evaluation to offline camera-space accuracy on a single frozen estimator leaves downstream robot-space impact untested and ties error characteristics to WiLoR-mini. These deliberate scope boundaries are revisited when interpreting the results in Chapter 5.

The following chapter reviews the literature underlying each element of the problem statement.

---

# Chapter 2

# Literature Review

This chapter reviews the work relevant to the problem identified in Chapter 1. Section 2.1 surveys monocular 3D hand pose and mesh estimation, in order to justify the choice of a single frozen estimator. Section 2.2 examines the datasets and evaluation conventions of the field, why they cannot expose the errors this project targets, and the kinematic representation (MANO) on which the method is built. Section 2.3 reviews classical and learned temporal refinement and the requirements imposed by retargeting systems, and consolidates the review into a gap analysis. Section 2.4 summarises and evaluates the chapter.

## 2.1 Monocular 3D Hand Pose and Mesh Estimation

Recovering the three-dimensional configuration of a hand from a single RGB image is ill-posed. Depth is ambiguous, the hand has many degrees of freedom within a small image region, and self-occlusion and hand-object occlusion are frequent. Approaches divide broadly into those that regress sparse keypoints and those that fit a parametric hand model.

### 2.1.1 Lightweight Landmark-Based Pipelines

The most widely deployed real-time approach is MediaPipe Hands (Zhang et al., 2020). It uses a two-stage design: a palm detector localises the hand, and a landmark model predicts the hand skeleton within the detected region. The authors report real-time inference on mobile GPUs from a single RGB camera. Its intended application was augmented and virtual reality interaction, where responsiveness is the binding constraint. Its output is a sparse skeleton described by the original work as 2.5D pose, with no parametric shape or articulation parameters. This makes it unsuitable as a base for the structured, MANO-based refinement in this project, because there is no hand shape to hold fixed and no joint rotations to smooth or correct.

### 2.1.2 Transformer-Based Hand Mesh Reconstruction

A second line of work fits the MANO parametric hand model (Romero, Tzionas, & Black, 2017) to the image, producing an articulated mesh. MANO factorises hand geometry into shape parameters, which describe an individual's proportions, and pose parameters, which describe articulation.

HaMeR (Pavlakos et al., 2024) established the current scaling-driven approach. It uses a fully transformer-based architecture built on a large Vision Transformer and attributes its performance primarily to scaling both network capacity and training data across multiple datasets. The authors report consistent improvement over prior baselines, including reconstruction under occlusion during hand-object and hand-hand interaction from both third-person and egocentric viewpoints.

WiLoR (Potamias, Zhang, Deng, & Zafeiriou, 2024) addresses hand localisation and reconstruction in the wild in an end-to-end formulation, building on the same architectural family. It predicts MANO shape, per-joint rotations, a global orientation and a weak-perspective camera for a cropped hand image. This project uses **WiLoR-mini**, an open-source repackaging of the WiLoR detector and reconstruction network (Warmshao, n.d.), with its released weights and no fine-tuning.

### 2.1.3 Implications for Estimator Selection

Two properties of WiLoR make it the appropriate single estimator. First, it exposes MANO parameters, so the refinement can operate on a fixed shape and on rotations that are projected back onto the rotation group, and a whole-hand correction can be applied as a rigid rotation that cannot alter hand geometry. Second, it is a strong, publicly available egocentric-capable model, so improvements obtained over it are not an artefact of a weak baseline. The cost is that conclusions concern WiLoR-mini's particular error structure, and a different estimator could be biased differently. This is a limitation of scope and is discussed in Chapter 5.

Because WiLoR predicts in a crop-local virtual camera, its outputs cannot be compared with camera-frame ground truth without converting the crop translation and crop-ray rotation back to the real camera. This conversion is non-trivial, and an error in it was one of the defects found and corrected during development (Chapter 5). It is specified and validated explicitly in this project (Sections 3.4.1 and 4.2).

## 2.2 Datasets, Evaluation Conventions, and Hand Representation

### 2.2.1 Benchmark Datasets and What They Measure

Progress in this field is organised around annotated benchmarks. FreiHAND (Zimmermann et al., 2019) provides RGB images with 3D hand pose and shape annotations and is the standard benchmark for single-hand reconstruction, but it is dominated by isolated, non-sequential hands. HO-3D (Hampali et al., 2020) targets hand-object interaction, and DexYCB (Chao et al., 2021) captures grasping of objects across multiple subjects. These benchmarks are valuable for accuracy, but the first is not sequential and the others record from third-person viewpoints.

**ARCTIC** (Fan et al., 2023) is a dataset of dexterous bimanual hand-object manipulation, with MANO annotations for both hands, articulated-object poses, multiple subjects, and one egocentric camera alongside several exocentric views. It is the dataset used here for four reasons. Its egocentric view matches the viewpoint of a wearable or head-mounted capture used for demonstration collection. Its sequences are continuous at 30 Hz, so temporal metrics are meaningful. It carries MANO ground truth from which camera-frame joints can be reconstructed. And its multi-subject structure allows subject-grouped evaluation. A limitation is that ground truth for its official test subject (s03) is withheld, so only nine subjects can be scored locally.

### 2.2.2 Kinematic Representation of Hand Configuration

The MANO model (Romero et al., 2017) separates shape from pose, so articulation can be expressed independently of an individual's proportions. This separation underpins the design of the method. If one shape is fixed per hand and recording, then bone lengths cannot fluctuate from frame to frame, which removes one of the main sources of jitter in joint-coordinate estimates. And a correction applied only to the root rotation is a rigid rotation about the wrist, which by construction preserves every distance between joints of the same hand, including all thumb-to-fingertip distances (apertures). The method exploits this to improve orientation without risking the geometry retargeting depends on.

### 2.2.3 Evaluation Conventions and Their Blind Spots

The evaluation convention across hand benchmarks is per-frame geometric error, reported as MPJPE and, after removing global similarity transforms, PA-MPJPE. This is appropriate for reconstruction, but it has four consequences for this project:

* PA-MPJPE removes global rotation, so a persistent whole-hand orientation error contributes nothing to it. Orientation error must be measured with a camera-aligned metric that does not fit the prediction to ground truth.
* Evaluation is per-frame and unordered, so temporal properties such as velocity, acceleration, timing and movement amplitude are not assessed.
* Scores aggregate over subjects and frames, so whether a method helps a subject it has not seen is not isolated.
* Wrist position is removed by wrist-relative evaluation, so errors in the wrist trajectory, including depth bias, are not measured.

This project therefore uses camera-aligned wrist-relative joint error without Procrustes fitting, a palm-frame fingertip error that removes whole-hand rotation without fitting the prediction to ground truth (so that finger geometry can be assessed independently of orientation), aperture error, and wrist trajectory metrics (Section 3.8).

## 2.3 Temporal Refinement and Retargeting Requirements

### 2.3.1 Classical Filtering and the Smoothing Trade-Off

Classical filtering is the standard baseline for jitter reduction. The Savitzky–Golay filter (Savitzky & Golay, 1964) fits a low-order polynomial in a sliding window and preserves the shape of smooth signals better than a moving average. Kalman filtering (Kalman, 1960) provides a recursive estimator under linear-Gaussian assumptions. The One Euro filter (Casiez, Roussel, & Vogel, 2012) was designed for interactive systems: it adapts its cutoff frequency to the signal's speed to trade jitter against lag. All three share a limitation central to this project. Smoothing strength trades noise against fidelity, and a setting tuned for low jitter can attenuate fast but genuine movement. Zeng et al. (2022) make the same point for low-pass filtering with a long window. Fair comparison therefore requires that every method is tuned on held-out data with the same objective and that movement preservation is measured alongside error. The structured initialiser in this project also uses a penalised smoother (a second-difference penalty in the style of Eilers, 2003) with a robust, reweighted data term derived from the pseudo-Huber loss (Huber, 1964), so that isolated detection outliers are down-weighted instead of followed.

### 2.3.2 Learned Temporal Refinement

The most directly relevant learned approach is SmoothNet (Zeng et al., 2022). The authors characterise jitter in video pose estimation as highly unbalanced: most frames suffer slight jitter, while large, persistent jitter concentrates in runs of difficult frames. They decompose error into jitter and bias components, and note that jitter manifests principally as acceleration error. Their proposed solution is a temporal-only refinement network that learns the long-range temporal relations of each joint independently. They report that a simple fully connected network with a long receptive field outperformed temporal convolutional networks and vanilla transformers for this task, which cautions against assuming that a higher-capacity architecture smooths better.

Temporal convolutional networks (Bai, Kolter, & Koltun, 2018) remain an attractive, lightweight choice for sequence refinement because dilated convolutions give a long receptive field with few parameters. This project uses a small residual TCN with dilations 1, 2, 4 and 8 and a 31-frame receptive field. The SmoothNet result is treated as a hypothesis, not a transfer guarantee. This project's setting differs from SmoothNet's in four ways. It concerns hands, whose articulation density and self-occlusion exceed those of the body. The refiner corrects structured quantities (a root rotation and a wrist trajectory) on top of a structured initialiser, rather than refining each joint coordinate independently. Its selection is guarded by explicit geometry and movement-preservation constraints. And it is evaluated on subjects excluded from training.

A further difference concerns causality. The method here is offline: the network sees 15 future frames, and the initialiser smooths whole supported segments. This is appropriate for processing recorded demonstrations. It is not applicable to live teleoperation, and the project does not claim otherwise.

### 2.3.3 Requirements Imposed by Retargeting and Teleoperation Systems

DexPilot (Handa et al., 2020) established that a bare human hand observed by a depth camera can drive a 23-degree-of-actuation hand-arm system, and evaluated the system by speed and reliability, a stance notably different from the accuracy-only convention of vision benchmarks. AnyTeleop (Qin et al., 2023) subsequently generalised vision-based control across robot hands and camera setups.

This literature makes clear that hand estimation is a component feeding a motion-reproduction process. Retargeting typically consumes local finger configuration (for example wrist-to-fingertip vectors and thumb-to-fingertip relationships) together with a wrist pose. What matters is therefore whether local geometry is correct and stable, whether wrist movement is faithful, and whether either is distorted by the processing between them. The relationship between per-frame accuracy and these properties is not characterised in the benchmark literature.

### 2.3.4 Gap Analysis

**Table 2.1** Coverage of the properties required of a hand-motion refinement stage for retargeting (author's reading of the cited works).

| Representative work | Orientation-sensitive accuracy | Wrist-movement fidelity | Finger geometry preserved by construction | Smoothing cost (movement suppression) reported | Learned refinement tested on held-out subjects |
| --- | --- | --- | --- | --- | --- |
| MediaPipe Hands (Zhang et al., 2020) | ✗ | ✗ | ✗ | ✗ | ✗ |
| WiLoR / HaMeR (Potamias et al., 2024; Pavlakos et al., 2024) | ◐ | ✗ | ◐ | ✗ | ✗ |
| Benchmarks: FreiHAND, HO-3D, DexYCB, ARCTIC | ◐ | ✗ | ✗ | ✗ | ✗ |
| One Euro / Savitzky–Golay / Kalman filtering | ✗ | ◐ | ✗ | ◐ | ✗ |
| SmoothNet (Zeng et al., 2022) | ✗ | ✗ | ✗ | ◐ | ◐ |
| Teleoperation systems (Handa et al., 2020; Qin et al., 2023) | ✗ | ◐ | ◐ | ✗ | ✗ |
| **This project** | ✓ | ✓ | ✓ | ✓ | ✓ |

Legend: ✓ addressed and reported; ◐ partially addressed or reported without a comparable protocol; ✗ not addressed.

The pattern is that each property is addressed somewhere, but no existing work addresses them together, and the combination is what a refinement stage for retargeting requires. Estimator papers report accuracy that is blind to orientation bias and wrist movement. Temporal refinement work quantifies jitter but does not treat movement suppression or geometric integrity as a cost. Teleoperation work evaluates at system level, leaving the contribution of the perception stage unresolved. This substantiates the four research questions posed in Section 1.2.4.

## 2.4 Chapter Summary and Evaluation

This chapter reviewed three bodies of work. Section 2.1 established that monocular hand pose estimation divides into lightweight landmark pipelines and transformer-based MANO reconstruction, and justified WiLoR-mini as the single frozen estimator because it exposes the MANO parameters the method needs. Section 2.2 established that benchmark conventions measure aggregate per-frame accuracy that is blind to whole-hand orientation, temporal behaviour, wrist trajectory and unseen-subject generalisation. It also explained why MANO's separation of shape from pose, together with root-only correction, can preserve finger geometry by construction. Section 2.3 established that classical filters trade noise against fidelity, that the closest learned prior work (SmoothNet) is joint-wise, body-focused and offline, and that retargeting systems need correct and stable local geometry and faithful wrist movement.

The principal strength of the literature is maturity: reliable pretrained estimators, well-documented datasets with MANO ground truth and an established parametric model exist, so this project can build on solid foundations. The weakness the review exposes is a misalignment of objectives across sub-fields, which leaves the refinement stage for retargeting under-characterised.

Three caveats temper this conclusion. First, part of the gap is a matter of reporting convention. Practitioners may know informally that estimator orientation bias exists and that smoothing suppresses motion, so the contribution is best understood as a rigorous, guarded characterisation with an accompanying method and not the discovery of an unsuspected phenomenon. Second, SmoothNet is close prior art, and the distinctions drawn here (hand-specific, MANO-structured, root-only and wrist-only corrections, guarded selection, movement-preservation reporting, subject-held-out evaluation) must be preserved carefully in the experimental design. Its finding that a simple fully connected model can outperform convolutional ones is a hypothesis this project does not test. Third, the project is offline, so comparison with causal filters concerns accuracy and fidelity, not suitability for live control.

The methodology developed in the following chapter is constructed to address the gaps identified in Table 2.1 while respecting these caveats.

---

# Chapter 3

# Methodology

This chapter specifies how each of the four research questions and five objectives set out in Chapter 1 is answered. Section 3.1 states the overall research design. Section 3.2 sets out the functional and non-functional requirements with a traceability matrix. Section 3.3 presents the system architecture. Section 3.4 describes the dataset, exploratory summary statistics, frame pairing and coordinate conversion, the deployment split and the three-fold subject-grouped protocol. Section 3.5 specifies the frozen estimator and the mathematical formulation of the initialiser and learned corrections. Section 3.6 lists the methods compared. Section 3.7 gives the experimental design for each research question, including tuning, selection guards and acceptance criteria. Section 3.8 consolidates the evaluation metrics. Section 3.9 specifies the trajectory handoff interface. Section 3.10 lists tools, frameworks and hardware. Section 3.11 sets out validation and reproducibility measures. Section 3.12 restates the ethical and data-use position. Section 3.13 summarises and evaluates the chapter.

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

## 3.2 System Requirements

### 3.2.1 Functional Requirements

**Table 3.1** Functional Requirements

| ID | Requirement |
| --- | --- |
| FR1 | The system shall load ARCTIC egocentric view-0 RGB sequences at 30 Hz and pair them with ground truth using the original frame numbers and each subject's annotation offset. |
| FR2 | The system shall run the frozen WiLoR-mini detector and reconstruction network per frame, cache the detections, and select the highest-confidence detection per side. |
| FR3 | The system shall convert predictions to camera-frame metres in OpenPose-21 joint order, restoring the crop translation and crop-ray rotation, and shall reject recordings whose MANO round trip disagrees with the raw joints by more than 0.5 mm. |
| FR4 | The system shall implement the raw, linear gap-filling, Savitzky–Golay and One Euro baselines. |
| FR5 | The system shall implement the structured initialiser: one confidence-weighted shape per hand and recording, robust rotation smoothing with projection to proper rotations, independent wrist ray and log-depth smoothing, and gap filling of at most ten frames without extrapolation. |
| FR6 | The system shall tune each smoothing family on a validation subject with 20 Optuna TPE trials under a common fidelity-guarded objective. |
| FR7 | The system shall implement a learned whole-hand orientation correction that modifies only the MANO root rotation. |
| FR8 | The system shall implement a learned wrist-movement correction supervised on mean-centred trajectory shape and anchored at inference to the initialiser's segment mean. |
| FR9 | The system shall select each correction's checkpoint independently under validation guards, treating the untrained initialiser (epoch 0) as an eligible checkpoint. |
| FR10 | The system shall assemble the selected wrist-relative pose with the selected wrist trajectory and shall freeze all tuned settings, selections, split manifests and file hashes in a policy file that is verified before evaluation or export. |
| FR11 | The system shall evaluate pose, aperture, wrist placement, wrist movement and movement-preservation metrics on matched detected frames, with hand, recording and subject aggregation and subject- or recording-paired bootstrap intervals. |
| FR12 | The system shall run a three-fold subject-grouped assessment in which every locally labelled subject is tested exactly once by independently tuned and trained pipelines. |
| FR13 | The system shall export per-recording trajectory archives with joints, wrist translation and rotation, MANO rotations and shape, validity masks and metadata. |
| FR14 | The system shall provide a demonstration application for ARCTIC recordings and new footage, including a video adapter, guided checkerboard calibration with lens-distortion correction, and the same metrics as the evaluator. |

### 3.2.2 Non-Functional Requirements

**Table 3.2** Non-Functional Requirements

| ID | Requirement | Rationale |
| --- | --- | --- |
| NFR1 | **No ground-truth leakage.** Ground truth is used only for supervision and scoring. Inference uses predictions, confidence, timing, crop geometry and the MANO asset. Training, validation and test subjects are disjoint. | Prevents optimistic estimates and makes the pipeline deployable on footage without ground truth. |
| NFR2 | **Geometric integrity.** The orientation correction shall be a proper rigid rotation, so bone lengths, apertures and palm-frame fingertip geometry are unchanged. | Retargeting depends on finger configuration. |
| NFR3 | **Honest support.** Unsupported frames are output as NaN, gaps longer than ten frames are never filled, and unsupported values are never converted to zero targets. | Prevents fabricated motion reaching the retargeter. |
| NFR4 | **Movement preservation reporting.** Every improvement in acceleration or velocity error shall be reported together with displacement, speed ratio and lag. | Lower acceleration alone can reflect over-smoothing. |
| NFR5 | **Reproducibility.** Seeds, tuned parameters, checkpoint selections, split manifests, source hashes and locked dependencies are recorded. | Enables checking and repetition. |
| NFR6 | **Fair comparison.** All smoothing families share the validation subject, trial budget, search objective and guards. | Prevents a tuned method from competing against an untuned one. |
| NFR7 | **Licence compliance.** ARCTIC and MANO assets are obtained through their upstream procedures and not redistributed. | Stated in Chapter 1 scope. |
| NFR8 | **Testability and modularity.** Functionality is exposed through a command-line interface and separable modules with automated tests. | Supports verification of FR1 to FR14. |
| NFR9 | **Portability.** The pipeline shall run on a single-GPU workstation with a locked Python environment. | Reproducibility with commodity hardware. |

### 3.2.3 Requirements Traceability Matrix

**Table 3.3** Requirements Traceability Matrix

| Requirement(s) | Objective | Research Question |
| --- | --- | --- |
| FR1 to FR6, NFR1, NFR3, NFR6 | Objective 1 | RQ1 |
| FR7, FR9, NFR2 | Objective 2 | RQ2 |
| FR8, FR9, FR10, NFR4 | Objective 3 | RQ3 |
| FR11, FR12, NFR1 | Objective 4 | RQ4 |
| FR13, FR14, NFR3 | Objective 5 | (supports use of RQ1 to RQ4 outputs) |
| NFR5, NFR7, NFR8, NFR9 | (cross-cutting) | applies to all RQs |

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

Table 3.4 summarises the corpus-level frame counts, detection coverage, short-gap interpolation support and visibility stratification across all 301 paired recordings (602 left/right hand tracks) prior to accuracy exclusions.

**Table 3.4** Dataset summary and coverage statistics across the 301 paired recordings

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

**Table 3.5** Deployment-run partitions

| Partition | Subjects | Recordings | Purpose |
| --- | --- | --- | --- |
| Training | s01, s02, s04, s07, s08, s09, s10 | 231 | Fit correction models and the constant-rotation control |
| Validation | s05 | 34 | Tune smoothing; select checkpoints |
| Test | s06 | 36 | Evaluate the frozen complete pipeline |
| Excluded | s03 | 0 | Ground truth withheld by ARCTIC |

### 3.4.4 Three-Fold Subject-Grouped Protocol

The nine locally labelled subjects are partitioned by a seeded permutation (seed 42) into three outer test groups of three. Each fold has five training subjects, one validation subject and three test subjects. Calibration, smoothing parameters and model weights are fitted independently inside every fold with the same budget, architecture, objectives, seed and stopping rules, and all three policies are frozen before any outer-test score is viewed.

The primary three-fold results use seed 42. A supplemental sensitivity run repeats both network stages with seeds 43 and 44 on those same frozen folds, retaining the fold-specific tuned smoothing settings and validation selection rules. These repeats estimate variation from network initialization and data-window ordering; they do not constitute new subject splits or new tuning runs.

**Table 3.6** Three-fold subject-grouped assignment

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

**Table 3.7** Frozen estimator configuration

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

**Learned corrections and physical justification of bounds.** Both learned corrections share a compact 4-block residual temporal convolutional network (58,371 parameters) with zero-initialised output weights so that epoch 0 reproduces the structured initialiser identically. Action bounds are sized to the physical scale of WiLoR-mini's initial errors while preventing unphysical distortions:

* **Orientation bound ($\pm 0.2\text{ rad}$ per axis):** Corresponds to $\approx \pm 11.5^\circ$ per component, matching the empirical scale of WiLoR-mini's initial root-orientation error ($\sim 10.5^\circ$) while preventing large hand flips. The correction $\boldsymbol{\delta}_t \in \mathbb{R}^3$ updates only the MANO root rotation:

$$R_{\text{root}, t}^{\text{ref}} = R_{\text{root}, t}^{\text{init}} \exp\!\left([\boldsymbol{\delta}_t]_\times\right) \tag{3.3}$$



Because $R_{\text{root}, t}^{\text{ref}} \in SO(3)$ acts rigidly about the wrist, all intra-hand bone lengths and apertures remain invariant.
* **Wrist bounds ($\pm 0.02$ ray, $\pm 0.05$ log-depth):** Restricts normalised image-ray shifts to $\pm 0.02$ and multiplicative depth scaling ($\exp(\pm 0.05)$) to roughly $\pm 5\%$ per frame, capturing high-frequency trajectory corrections without permitting runaway depth drift.

**Table 3.8** Learned-correction configuration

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

**Table 3.9** Methods in the study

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

The full procedure of Sections 3.7.1 to 3.7.3 (constant-rotation fit, 20-trial tuning per family, training of both corrections, guarded selection, policy freezing) is repeated independently in each fold (Table 3.6). All policies are frozen before any outer-test scoring begins. Paired differences against the structured initialiser are bootstrapped over subjects. The report states, per subject and per fold, which checkpoints were selected and where initialiser fallback occurred.

## 3.8 Evaluation Metrics Summary

**Table 3.10** Evaluation metrics

| Aspect | Metric | Definition |
| --- | --- | --- |
| Pose | Wrist-relative joint error (`mpjpe20`, mm) | Mean error of the 20 non-wrist joints after subtracting each pose's own wrist; no alignment or scale fitting; camera-aligned |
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

**Table 3.11** Trajectory export schema (principal arrays; T = source frames)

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

This chapter turned the four research questions into a concrete experimental design: explicit functional and non-functional requirements with a traceability matrix, a verified pairing and coordinate-conversion procedure, dataset summary statistics, a deployment split and a three-fold subject-grouped protocol in which each subject is tested once by a pipeline that never saw it, a fair guarded tuning protocol for all smoothing families, two independently selected learned corrections with validation guards and an initialiser fallback, and a retargeting-oriented metric set that exposes movement suppression and geometric integrity.

Its principal strength is that every requirement is traceable to a measurement, and that the design makes the main failure modes visible: orientation bias (camera-aligned metric and constant-rotation control), movement suppression (speed ratio and lag), geometry damage (aperture, palm-frame fingertip and bone metrics), and unfair comparison (shared tuning objective and guards). Its primary methodological limitations are that selection weights and guard tolerances were calibrated empirically during development rather than derived analytically from a downstream retargeter, and that evaluation remains offline in camera space. These factors are revisited when interpreting the results in Chapters 4 and 5.

---

# Chapter 4

# Implementation and Testing

This chapter describes how the system specified in Chapter 3 was implemented and how it was tested, and reports the results. Section 4.1 gives an overview of the code base. Sections 4.2 to 4.7 describe the implementation, grouped by component and not in chronological order: the data pipeline, the baselines and structured initialiser, the learned corrections, tuning, training and policy freezing, the evaluation code, and the export and demonstration application. Section 4.8 presents the testing carried out. Section 4.9 reports the results against each research question. Section 4.10 verifies the requirements. Section 4.11 summarises and evaluates the chapter.

## 4.1 Implementation Overview

The system is distributed as `fyp-humanoid`, imported as `hand_motion`, and exposes the `hand-motion` command, ordered scripts, a Streamlit application and an automated test suite. The package is approximately 5,300 lines of Python, the demonstration application about 700, and the tests about 800.

**Table 4.1** Code organisation

| Path | Responsibility | Requirements |
| --- | --- | --- |
| `data/` (`build.py`, `extract.py`, `wilor.py`, `records.py`, `arctic/`) | ARCTIC discovery and ground truth, WiLoR-mini inference and caching, crop-to-camera conversion, paired-recording files | FR1 to FR3 |
| `data/visibility.py` | Object, contralateral-hand and out-of-frame visibility labels; clear/occluded evaluation subsets | FR11 (stratified analysis) |
| `geometry.py`, `constants.py` | Crop camera conversion, frame transforms, joint-order maps, MANO edges and fingertip vertices | FR3 |
| `refinement/motion.py` | Baselines, structured initialiser, MANO decoding | FR4, FR5 |
| `refinement/neural.py` | Correction networks, SO(3) exponential, compact joint decoder, losses, training and inference | FR7 to FR9 |
| `refinement/pipeline.py` | Selection guards, assembly, policy freezing and verification | FR9, FR10 |
| `refinement/export.py` | Trajectory export | FR13 |
| `evaluation/` (`metrics.py`, `tuning.py`, `evaluate.py`, `report.py`, `visualization.py`) | Metrics, Optuna tuning, evaluation tables, bootstrap, HTML reports and figures | FR6, FR11 |
| `demo/`, `demo/app.py` | Video adapter, camera calibration, dataset and footage demonstrations | FR14 |
| `scripts/01` to `07` | Ordered commands: build, tune, train, evaluate, visualise, three-fold study, supplemental analyses | FR1 to FR12 |
| `tests/` | 41 test functions (46 test cases) across 9 files | NFR8 |

> **[INSERT FIGURE 4.1: Repository / module dependency diagram]** One box per package folder, arrows following imports (data → refinement → evaluation → demo/cli).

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

```python
def robust_smooth(values, weights, strength, delta, iterations):
    n = len(values)
    if n < 3 or strength == 0:
        return values.copy()
    y = values.reshape(n, -1)
    result = y.copy()
    D = sparse.diags([np.ones(n-2), -2*np.ones(n-2), np.ones(n-2)], [0, 1, 2],
                     shape=(n-2, n), format="csc")
    penalty = strength * (D.T @ D)
    for _ in range(iterations):
        residual = np.sqrt(np.mean((result - y) ** 2, axis=1))
        w = weights * (1 / np.sqrt(1 + (residual / delta) ** 2))
        result = spsolve(sparse.diags(w + 1e-10, format="csc") + penalty, w[:, None] * y)
        result = np.asarray(result).reshape(n, -1)
    return result.reshape(values.shape)

```

Interior gap frames have zero data weight and are therefore filled by the second-difference penalty, while the supported-segment logic ensures that leading, trailing and longer gaps are never filled. Rotations are decoded through the MANO layer to obtain joints, to which the smoothed wrist is added.

## 4.4 Learned Corrections

### 4.4.1 Features and Network

For each frame the network receives 128 features: raw and stabilised wrist-relative joints (20 non-wrist joints each, scaled by 10, with left-hand x mirrored), raw and stabilised wrist ray and log-depth, confidence (zero where undetected), and an availability flag. The same small residual TCN is used for both corrections:

```python
class Block(nn.Module):
    def __init__(self, hidden, dilation):
        super().__init__()
        self.conv = nn.Conv1d(hidden, hidden, 3, padding=dilation, dilation=dilation)
        self.norm = nn.LayerNorm(hidden)
    def forward(self, x):
        return x + F.gelu(self.norm(self.conv(x.transpose(1, 2)).transpose(1, 2)))

class ResidualModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input = nn.Linear(128, config.hidden)
        self.blocks = nn.Sequential(*[Block(config.hidden, d) for d in (1, 2, 4, 8)])
        self.head = nn.Linear(config.hidden, 3)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def forward(self, x):
        return torch.tanh(self.head(self.blocks(self.input(x))))

```

Symmetric padding with dilations 1, 2, 4 and 8 gives a 31-frame receptive field (±15 frames), so the network uses 15 future frames. The zero-initialised head makes the untrained network output exactly zero correction, so epoch 0 reproduces the initialiser, which is what allows the initialiser to be an eligible checkpoint.

### 4.4.2 Orientation Correction

The three outputs are scaled by a rotation limit (0.2 rad) and applied as a rotation-vector correction through a numerically stable SO(3) exponential (using `sinc` forms so that gradients are finite at zero). Following Eq. (3.3), the correction is composed with the initialiser's root rotation only; finger rotations, shape and wrist translation are retained.

Because the correction is a proper rotation about the wrist, all intra-hand distances are preserved. The joints are produced by a compact differentiable MANO decoder that computes the 16 joints and the five fingertip vertices without skinning all 778 vertices, and a test confirms that it matches the MANO layer (Appendix E, T28). Training minimises Eq. (3.5).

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

```python
def palm_frame(joints):
    centered = joints - joints[:, :1]
    forward = unit(centered[:, 9])                       # wrist -> middle base
    across = centered[:, 5] - centered[:, 17]            # little base -> index base
    across = unit(across - (across * forward).sum(-1, keepdims=True) * forward)
    axes = np.stack((across, forward, np.cross(across, forward)), axis=-1)
    return centered @ axes

```

Wrist lag is the offset over ±5 frames minimising the mean squared difference between prediction and ground-truth wrist velocity, with positive values meaning the prediction trails ground truth. Derivative metrics require uninterrupted valid stencils, so a gap does not produce spurious spikes. Aggregation follows hand → recording → subject, and the paired bootstrap draws 2,000 resamples (seed 42) across recordings (deployment run) or subjects (three-fold study) to form percentile 95% confidence intervals. The report generator renders the saved tables to HTML and figures, writing the evaluation configuration, cohort, checkpoint paths and scope statements alongside the numbers.

## 4.7 Trajectory Export and Demonstration Application

**Export.** `hand-motion refine` writes one compressed archive per recording and method in the schema of Table 3.11, with NaN at unsupported frames and the `valid`, `available` and `reconstructed` masks. MANO rotations, wrist rotation and shape are written for the structured and learned methods. Metadata records the schema version, units, axes, joint order and motion settings.

**Demonstration application.** A Streamlit application supports two modes. In dataset mode, a recording from ARCTIC is processed by all eleven method variants, using the model of the unique fold in which that recording's subject was held out, and compared with ground truth. In footage mode, a user-supplied clip is processed by the deployment model without training.

* **Video adapter.** FFmpeg applies orientation metadata, resamples to 30 Hz, limits the longest side to 960 pixels, and supports clips of up to 60 seconds. WiLoR-mini runs per frame, and the structured initialiser and both learned stages process the whole clip.
* **Guided camera calibration.** The user prints a 9 × 6 interior-corner checkerboard (25 mm squares), captures 12 to 40 distinct views through the browser, and the application fits an OpenCV pinhole model with k1, k2, p1 and p2 (Zhang, 2000), displays per-view reprojection errors, reviews fits above 1 pixel and rejects fits above 3 pixels. The profile corrects lens distortion before inference. Without calibration, an assumed 60° field of view is used and the interface says that placement and depth are then approximate.
* **Viewers.** Synchronised projected-joint video, an interactive 3D view with a playback slider, wrist and aperture trajectories, and clip metrics from the same metric function as the evaluator. Accuracy is reported only when an independent reference with exactly matching timestamps and coordinates is supplied. No fitted alignment is applied to manufacture agreement.

> **[INSERT FIGURE 4.2: Screenshot of the demonstration application, Video & 3D tab]** Show the ARCTIC recording with raw and refined overlays side by side.
> **[INSERT FIGURE 4.3: Screenshot of the Trajectories tab]** Wrist x/y/z and thumb–index aperture for raw, initialiser and refined.
> **[INSERT FIGURE 4.4: Screenshot of guided calibration]** Corner detection feedback and reprojection error display.

## 4.8 Testing

### 4.8.1 Test Strategy

Testing combines automated unit and regression tests with protocol-integrity checks built into the pipeline. The unit tests concentrate on the places where defects found during development would otherwise recur silently: coordinate and handedness conventions, support rules, the absence of ground-truth leakage, geometry preservation, loss masking, selection guards and the demonstration's evidence rules. They use synthetic recordings and small randomly initialised networks and do not need ARCTIC or trained weights. Numerical results of the study are regenerated from saved artefacts via the reproduction commands in Appendix A.

### 4.8.2 Automated Test Suite Summary

The test suite comprises 46 test cases across 41 test functions in 9 files, summarised by functional area in Table 4.2 (full test-case inventory in Appendix E). Run with `uv run --isolated pytest`, 44 passed and 2 skipped (T8 and T23 require optional `streamlit` and `trimesh`/`rtree` packages not installed in the core test environment).

**Table 4.2** Automated test suite summary by module

| Test File | Test IDs | Requirements Verified | Scope of Verification | Result |
| --- | --- | --- | --- | --- |
| `test_build_cli.py` | T1–T3 | FR1, NFR5 | Preview safety, atomic rebuilds, stale split detection | 3/3 Passed |
| `test_calibration.py` | T4–T7 | FR14 | Synthetic focal recovery, view-count/spread checks, corner feedback, resolution scaling | 4/4 Passed |
| `test_demo_ui.py` & `test_demonstration.py` | T8–T13 | FR11, FR14, NFR1 | Matched support, reference-free safety, strict reference contract, held-out fold routing | 5/6 Passed (1 skipped†) |
| `test_motion.py` | T14–T26 | FR3–FR6, FR9, FR11, FR13, NFR1–NFR4 | Branch-cut rotation smoothing, MANO round-trip, $\le 10$-frame gap bounds, zero GT leakage, fidelity guards, constant-rotation control | 12/13 Passed (1 skipped†) |
| `test_neural.py` | T27–T31 | FR7, FR8, FR10, NFR2 | SO(3) exponential gradients, compact MANO decoder equivalence, epoch-0 identity, loss masking | 8/8 Passed (incl. parametrised) |
| `test_pipeline.py` | T32–T34 | FR8–FR10, NFR1 | Mean-centred wrist loss invariance, GT-free assembly, motion-suppression & drift guards | 3/3 Passed |
| `test_video.py` & `test_views.py` | T35–T41 | FR3, FR14 | Projection-ray invariance, invalid intrinsic rejection, video adapter conventions, 3D viewer controls | 9/9 Passed (incl. parametrised) |

### 4.8.3 Protocol-Integrity Checks

The following checks are enforced in code on every run and serve as runtime assertions of the experimental protocol.

**Table 4.3** Protocol-integrity checks

| ID | Check | Where enforced | Outcome on violation |
| --- | --- | --- | --- |
| P1 | Training, validation and test subjects are disjoint; each fold role is non-empty and matches its manifest | `06_cross_subject.py` assertions | Run aborts |
| P2 | Every locally labelled subject is tested in exactly one fold | `folds_for` assertion | Run aborts |
| P3 | Training uses only training recordings (constant-rotation fit) and tuning only validation recordings | `fit_rotation_calibration`, search manifests | Error |
| P4 | Training and validation subjects overlap, or the test subject is present | `train_pipeline` | Error |
| P5 | A completed stage is reused only if recordings, motion settings and network settings are identical | `train_pipeline` | Error |
| P6 | Every frozen artefact's SHA-256 matches the policy in full-provenance verification, and the frozen weights and tuned parameters match before inference, refinement and evaluation (runtime mode) | `verify_policy` | Error |
| P7 | Checkpoint motion configuration and MANO hash match inference settings | `predict_pipeline` | Error |
| P8 | MANO round trip within 0.5 mm of raw joints | `refine` | Error |
| P9 | Evaluation requires ground truth, while refinement does not | `evaluate` / `refine` | Error / allowed |
| P10 | No feasible tuning candidate exists | `tune` | Error, nothing deployed |

## 4.9 Results and Evaluation

All results below are taken from the saved evaluation artefacts of the deployment run (`work/study/eval_test/`) and the three-fold study (`work/cross_subject/`). Lower errors are better, and a speed ratio of one matches ground truth. Because all subjects informed earlier development (Section 1.3), these results are fixed-protocol robustness evidence, not confirmatory evidence.

### 4.9.1 Held-Out Subject (Deployment Run, s06, 36 recordings)

**Table 4.4** Structured initialiser against the complete method on s06 (recording macro average, detected frames)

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

The orientation correction was selected at epoch 1 (training ran 16 epochs) and the wrist correction at epoch 5 (20 epochs), and the policy was frozen before the 36 s06 recordings were evaluated. The signed wrist depth bias is −24.21 mm. Root orientation is measured directly via the SO(3) geodesic angle in Table 3.10 between the predicted MANO root matrix and ARCTIC’s ground-truth root matrix after conversion to a common camera frame (ARCTIC’s camera rotation is used only for scoring, never supplied to the model). The fixed-rotation control scores 10.471° on this metric: despite its strong joint-error gain, it does not reduce this direct angle error (paired 95% interval for the change: −0.58° to +0.63°). The learned correction reduces the angle by 2.634° (paired 95% interval: −3.03° to −2.20° across the 36 recordings).

**Table 4.5** Method ladder on s06, detected frames common to the methods

**4.5a Pose and geometry**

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
| Training-fitted depth-offset control | 17.990 | 17.278 | 9.172 |

**4.5b Wrist movement**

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
| Training-fitted depth-offset control | 51.878 | 83.270 | 1297.585 | 0.911 | 0.069 |

Raw and linear gap filling match on this detected-frame subset because interpolation only changes missing-frame values. Pose-velocity lag is −0.014 frames for the initialiser and complete refinement; wrist lag is shown because it directly measures the wrist trajectory timing. The depth-offset row is a supplemental control: a per-side median log-depth offset was fitted from training subjects only (231 recordings per side), then applied as a ray-preserving wrist-depth scale. It worsens s06 wrist-position error to 51.878 mm, compared with 36.406 mm for the learned wrist correction; the fitted scales are 0.974 (left) and 0.964 (right). This is consistent with a depth bias that changes across subjects.

**Figure 4.5** Projected 2D and camera-space 3D comparison for a representative held-out s06 grasp frame. Each method is shown alongside ground truth; dotted traces indicate ground-truth joints. A shared 3D scale makes wrist translation and hand orientation differences comparable across methods.

![Raw WiLoR, structured MANO initialiser, complete refinement and ground truth on a held-out s06 grasp frame.](docs/report_figures/qualitative_comparison.png)

**Figure 4.6** s06 method ladder across pose, wrist accuracy and motion-preservation metrics. The speed-ratio and lag panels use reference lines at 1 and 0.

> **[INSERT FIGURE 4.6: docs/report_figures/method_ladder.png]**

**Figure 4.7** Wrist-speed trace and nine-frame median speed ratio on a representative s06 recording. This shows the movement suppression alongside frame-level variation.

> **[INSERT FIGURE 4.7: docs/report_figures/wrist_speed.png]**

### 4.9.2 What the Control Shows (RQ1, RQ2)

The constant-rotation control lowers s06 wrist-relative joint error from 17.990 to 13.979 mm; the learned correction reaches 11.918 mm. However, the direct root-angle metric separates these effects: the fixed control is essentially unchanged from the initialiser (10.471° versus 10.465°), whereas the learned correction reaches 7.831°. The angle result therefore supports a time-varying learned orientation gain, while the control's joint-error gain should not be described as evidence that root-angle error improved. The learned joint-error gain also holds against the control for all nine subjects in the outer folds. Its best checkpoint was selected early, so these findings support a compact, guarded correction rather than a claim that the network learned a large general-purpose pose correction.

Aperture and palm-frame fingertip errors are identical to the initialiser's, as the design predicts for a rigid whole-hand rotation. This confirms the geometric-integrity requirement (NFR2) and also shows its limit: the method does not improve finger articulation, so the remaining aperture (9.2 mm) and palm-frame fingertip (17.3 mm) errors are those of the initialiser.

### 4.9.3 Three-Fold Subject-Grouped Robustness (RQ4)

Three independently tuned and trained pipelines tested all nine locally labelled subjects once (301 recordings).

**Table 4.6** Fold-level results

| Fold and test subjects | Joint error, initialiser → refined (mm) | Wrist velocity error, initialiser → refined (mm/s) | Wrist selection |
| --- | --- | --- | --- |
| 1: s01, s05, s09 | 19.60 → 14.91 | 82.00 → 67.54 | Trained correction |
| 2: s04, s06, s08 | 20.11 → 14.49 | 74.66 → 63.85 | Trained correction |
| 3: s02, s07, s10 | 20.28 → 12.88 | 68.82 → 68.82 | Initialiser (fallback) |

**Table 4.7** Subject-macro results (nine subjects weighted equally)

| Measure | Structured initialiser | Complete refinement | Change |
| --- | --- | --- | --- |
| Joint error (mm) | 19.995 | 14.093 | −5.902 (−29.5%) |
| Root-orientation geodesic error (degrees) | 12.450 | 9.530 | −2.920 (−23.5%) |
| Aperture error (mm) | 9.128 | 9.128 | 0 |
| Palm-frame fingertip error (mm) | 18.068 | 18.068 | 0 |
| Wrist position error (mm) | 38.267 | 36.816 | −1.451 (−3.8%) |
| Wrist velocity error (mm/s) | 75.159 | 66.736 | −8.423 (−11.2%) |
| Wrist acceleration error (mm/s²) | 1079.206 | 1070.747 | −8.459 (−0.8%) |
| Wrist speed ratio (prediction / GT) | 1.080 | 1.038 | −0.041 toward 1 |
| Wrist lag (frames) | 0.069 | 0.065 | −0.003 |

**Figure 4.8** Wrist-relative joint error by held-out subject. The paired bars show the initialiser and complete method for all nine test subjects.

> **[INSERT FIGURE 4.8: docs/report_figures/subject_joint_error.png]**

**Figure 4.9** Subject-paired changes in error metrics with 95% bootstrap intervals. Negative values indicate lower error after refinement.

> **[INSERT FIGURE 4.9: docs/report_figures/subject_paired_intervals.png]**

Joint error improves for all nine subjects, including against the training-fitted fixed-rotation control, and aperture and palm-frame fingertip errors match the initialiser within numerical precision. Wrist position and velocity improve for six subjects. In the third fold, every seed-42 wrist candidate failed the validation guards, so the initialiser was retained for its three subjects, which is a legitimate recorded outcome of the selection procedure. Wrist acceleration improves for four subjects, worsens slightly for two and is unchanged for three. The subject-bootstrap interval for the overall acceleration difference is about −16.72 to −1.21 mm/s² (mean −8.46), which excludes zero but is small relative to the initialiser's 1079 mm/s². The mean absolute deviation of subject wrist-speed ratios from one decreases from 0.093 to 0.069.

Training variability was checked by retraining both networks with two further seeds (43 and 44) on the same folds (Table D.5). Joint-error variation across the three seeds is small (SD 0.021 mm). Wrist velocity varies more (SD 2.69 mm/s), while wrist-position, acceleration and speed-ratio estimates are comparatively stable.

### 4.9.4 Movement Preservation

Movement suppression is a subject-dependent limitation. On the deployment run, the wrist speed ratio moved from 0.940 to 0.882, so the refined wrist moves at about 88% of ground-truth speed. In the three-fold results subject s06 again shows suppression, with refined speed at about 89% of ground truth, although across all nine subjects the ratio's average distance from one fell from 0.093 to 0.069. Because most subjects have a speed ratio above one, the refinement moves wrist speed toward ground truth on average; refined speed falls below ground truth on s06 (0.89) and is marginally below it on s04 (0.99) and s09 (0.98). The wrist guard allowed the speed-ratio deviation to grow by at most 0.05 on the validation subject, but on s06 the deviation grew by about 0.058 (0.060 to 0.118). Tightening the tolerance to 0.02 did not change the outcome: it selected the same wrist checkpoints as the original run in every fold (Tables D.3 and D.4), and the s06 ratio stayed at 0.893, a deviation of 0.107 from one. Guards evaluated on one validation subject do not guarantee movement preservation on a new subject. Because lower velocity and acceleration errors can reflect attenuation as well as accuracy, these gains should be read together with the speed ratios.

### 4.9.5 Refinement Runtime

Refinement-only timing was measured on the workstation described in Section 3.10, using one 24.7-second s06 recording (741 frames at 30 Hz) and reporting the median of repeated warm runs. WiLoR inference, image decoding and video I/O are excluded. The structured initialiser runs on the CPU, and the learned corrections run on the Quadro P2000.

**Table 4.8** Refinement runtime for one 24.7 s recording

| Method | Where it runs | Median time (s) | Seconds per video-second | Frames per second |
| --- | --- | --- | --- | --- |
| Structured initialiser | CPU | 0.450 | 0.0182 | 1,646 |
| Orientation correction (initialiser + network) | CPU and GPU | 0.616 | 0.0249 | 1,203 |
| Wrist correction (initialiser + network) | CPU and GPU | 0.452 | 0.0183 | 1,640 |
| Complete refinement | CPU and GPU | 0.641 | 0.0260 | 1,156 |

Complete refinement takes 0.026 seconds per second of video, about 38 times faster than real time. About 70% of that time (0.450 of 0.641 s) is the CPU-based structured initialiser. The orientation stage adds about 0.17 s, probably because it also decodes joints through the compact MANO decoder, while the wrist stage adds a negligible amount (within timing noise). The two networks have 58,371 parameters each, so the GPU offers little advantage at this size. These are batch-throughput figures for an offline method: because the networks use 15 future frames and the initialiser smooths whole segments, they do not indicate latency in a live loop.

### 4.9.6 Occlusion-Stratified Performance

All 301 cached evaluation recordings contain mesh-based object and contralateral-hand occlusion labels; the evaluator reuses these arrays without rerunning WiLoR. A frame is counted as **occluded** when at least one non-wrist ground-truth joint has a known external occluder. A frame is **clear** only when every non-wrist joint is known externally visible and in frame. Unknown and ambiguous visibility is excluded from both groups. These are detected-frame comparisons and the values below are macro-averaged across the nine held-out subjects.

**Table 4.9** Clear and occluded detected-frame results, subject macro averages

| Subset | Method | Joint error (mm) | Wrist position (mm) | Wrist velocity (mm/s) | Wrist acceleration (mm/s²) | Speed ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Clear | Structured initialiser | 17.517 | 33.999 | 87.615 | 1265.834 | 1.034 |
| Clear | Complete refinement | 12.384 | 34.571 | 76.807 | 1209.086 | 1.014 |
| Occluded | Structured initialiser | 19.878 | 41.633 | 76.631 | 975.345 | 1.174 |
| Occluded | Complete refinement | 14.958 | 38.870 | 67.176 | 1007.338 | 1.101 |

The learned orientation correction lowers joint error by 5.13 mm (29.3%) on clear frames and 4.92 mm (24.8%) on occluded frames. The assembled wrist correction lowers wrist velocity error in both groups (87.6 to 76.8 mm/s on clear frames, 76.6 to 67.2 mm/s on occluded frames). Wrist position improves on occluded frames (41.6 to 38.9 mm) but is slightly worse on clear frames (34.0 to 34.6 mm), and acceleration error falls on clear frames (1266 to 1209 mm/s²) but rises on occluded frames (975 to 1007 mm/s²). The speed ratio moves closer to one in each group, but remains above one for occluded frames (1.101). This supports orientation robustness under the available labelled occlusions, while the wrist correction gives a mixed result. On deployment subject s06, occluded-frame joint error falls from 19.93 to 14.67 mm, the occluded-frame wrist speed ratio is 0.861 after refinement, and acceleration error rises from 1404 to 1449 mm/s². The subject-level pattern therefore cautions against claiming universal wrist improvement under occlusion.

### 4.9.7 Discussion Against the Research Questions

* **RQ1.** Tuned smoothing and structured stabilisation reduce noise, and the structured initialiser provides the reference against which learned gains are measured. Table 4.5 shows that tuned Savitzky–Golay reduces wrist acceleration error substantially relative to raw WiLoR (9047 to 1850 mm/s²) while bringing the speed ratio close to one (1.012). The structured initialiser reduces acceleration error further (1298 mm/s²) and improves joint and wrist-position errors. One Euro is less effective on these s06 recordings, with 3438 mm/s² acceleration error and a 1.067 speed ratio.
* **RQ2.** The learned correction improves s06 joint error and direct root-angle error while preserving finger geometry. The fixed-rotation control improves joint error but not the direct root-angle metric on s06, so the evidence does not support describing the entire control gain as root-angle correction.
* **RQ3.** Answered conditionally. Wrist velocity error fell by about 11% and wrist position by about 4% when the trained correction was selected, but acceleration gains were small, depth bias remained, and the trained correction was rejected for one fold. The tighter 0.02 guard selected the same checkpoints and so left the s06 speed shortfall unchanged. The wrist correction is the least reliable component.
* **RQ4.** Wrist-relative joint error improves for all nine outer-test subjects. The direct root-angle error falls from 10.47° to 7.83° on s06 and averages 9.50° over the repeated-seed outer-fold runs (seeds 43 and 44). Wrist-movement gains depend on validation selection and show greater seed variation than joint error.

## 4.10 Requirements Verification

**Table 4.10** Requirement verification summary

| ID | Status | Evidence |
| --- | --- | --- |
| FR1, FR2 | Implemented | Section 4.2; build script and cached detections |
| FR3 | Implemented | Section 4.2.3; tests T16, T21, T37 |
| FR4, FR5 | Implemented | Section 4.3; tests T14, T15, T17, T24 |
| FR6 | Implemented | Section 4.5; test T22; per-fold search records |
| FR7 | Implemented | Sections 4.4.1 to 4.4.2; tests T27 to T29 |
| FR8 | Implemented | Section 4.4.3; tests T29, T32 |
| FR9, FR10 | Implemented | Sections 4.4.4, 4.5; tests T26, T31, T33, T34; checks P4 to P7 |
| FR11 | Implemented | Sections 4.6 and 4.9; Tables 4.4 to 4.9, including root angle, lag, depth control and visibility strata |
| FR12 | Implemented | Section 4.9.3; checks P1, P2 |
| FR13 | Implemented | Section 4.7; test T20 |
| FR14 | Implemented | Section 4.7; tests T4 to T13, T35 to T41. Accuracy only with an independent reference |
| NFR1 | Met | Tests T10, T12, T18, T33; checks P1, P3, P9 |
| NFR2 | Met | Aperture and fingertip errors unchanged by the root-only correction (Tables 4.4, 4.5a and 4.7); tests T15, T29 |
| NFR3 | Met | Test T17; NaN output convention |
| NFR4 | Met in reporting, partially in outcome | Speed ratio and lag reported throughout. Suppression remains (Section 4.9.4) |
| NFR5 | Met | Policy freezing, protocol files, locked environment |
| NFR6 | Met | Shared tuning objective and guards (Section 3.7.1) |
| NFR7 | Met | No data or assets redistributed |
| NFR8 | Met | 46 test cases summarised in Table 4.2 (full inventory in Appendix E); 44 passed and 2 skipped |
| NFR9 | Met | Locked environment on a single-GPU workstation (Quadro P2000) |

## 4.11 Chapter Summary and Evaluation

This chapter described the implementation of the data pipeline, baselines, structured initialiser, two guarded learned corrections, evaluation code, export and demonstration application, and reported tests and results. Its principal strength is that the protocol is enforced by code: disjoint subjects, frozen and hash-verified policies, a MANO round-trip guard, shared tuning objectives and a fallback to the initialiser prevent several common sources of optimistic bias. Wrist-relative joint error improves for every subject, and the s06 direct root-angle metric improves while finger geometry is preserved by construction. Wrist-movement gains are smaller and less dependable.

The fixed-rotation control explains part of the wrist-relative joint-error reduction, but the direct root-angle result shows that this is not a direct reduction in MANO root orientation. Finger articulation errors are unchanged by design, and absolute depth bias and subject-dependent movement suppression remain. Automated tests verify implementation properties rather than scientific claims, with their outcomes recorded in Section 4.8.2.

---

# Chapter 5

# Discussions and Conclusion

This chapter evaluates the project against its aims. Section 5.1 summarises the work, Section 5.2 assesses achievements against the objectives, Section 5.3 discusses the contributions, Section 5.4 states the limitations and future improvements, Section 5.5 describes the problems encountered and how they were resolved, and Section 5.6 concludes the report.

## 5.1 Summary

**Problem.** Monocular 3D hand pose estimators are evaluated on per-frame accuracy, but a dexterous-hand retargeting stage needs something different: correct whole-hand orientation, faithful wrist movement, preserved finger geometry and movement amplitude, and behaviour that holds for people the method has not seen. Procrustes-aligned benchmark metrics cannot reveal orientation bias, and generic smoothing reduces jitter at the risk of suppressing real motion.

**Proposed solution.** An offline refinement method for frozen WiLoR-mini predictions on ARCTIC egocentric footage. A structured MANO initialiser fixes one hand shape per recording, robustly smooths rotations and the wrist's ray and log-depth, and bridges short gaps. Two small temporal convolutional networks then learn independent corrections: a bounded root-rotation correction, which cannot alter finger geometry, and a wrist-trajectory correction supervised on mean-centred shape. Checkpoints are chosen under validation guards with fallback to the initialiser. Tuned Savitzky–Golay, One Euro and structured smoothing and a training-fitted constant rotation provide the comparison. The method is evaluated on a held-out subject and in a three-fold subject-grouped assessment of nine subjects.

**Justification of choices.** WiLoR-mini was chosen because it exposes MANO parameters, which makes shape fixing and rigid rotation correction possible. Restricting learning to root rotation and wrist movement follows development comparisons in which correcting all finger rotations gave a worse balance of accuracy and geometry preservation. Small TCNs were used because the corrections are low-dimensional and a 58k-parameter model is easy to guard and reproduce. Guarded selection, shared tuning objectives, a frozen and hash-verified policy and a subject-grouped protocol were chosen to prevent optimistic bias, which is the principal risk in a small-dataset learning study. Camera-aligned, fitting-free metrics were chosen because they expose the errors that PA-MPJPE hides.

## 5.2 Achievements

**Table 5.1** Achievement against objectives

| Objective | Outcome | Evidence |
| --- | --- | --- |
| 1. Paired data, structured initialiser and tuned baselines | Achieved | 301 paired recordings across nine subjects; verified crop-to-camera conversion with a 0.5 mm MANO round-trip guard; four baselines tuned under a shared guarded objective |
| 2. Orientation correction | Achieved | Joint error 17.99 → 11.92 mm on s06 and 19.99 → 14.09 mm across nine subjects; lower joint error than the constant-rotation control for all nine subjects; the direct root-angle metric is reported on s06; aperture and fingertip errors unchanged |
| 3. Wrist correction and assembly | Partially achieved | Velocity error −10.7% (s06) and −11.2% (nine subjects); small position and acceleration gains; speed ratio 0.88 on s06; initialiser retained in fold 3 |
| 4. Held-out and subject-grouped evaluation | Achieved | Held-out s06 run (36 recordings) and three-fold assessment (301 recordings), with subject-paired bootstrap intervals |
| 5. Export and demonstration | Achieved | Documented trajectory schema; Streamlit application with dataset and footage modes and guided calibration. Not evaluated with a retargeter |

**Completion.** All five objectives were pursued to a working, tested implementation, with Objective 3 only partly met in outcome because the wrist correction is less reliable than the orientation correction.

**Strengths.** Wrist-relative joint error improves for all nine subjects, and the s06 direct root-angle metric improves while finger geometry is preserved by construction. The protocol is strict about leakage, and the system is reproducible with locked environments, frozen policies and hash verification. A reusable export and an end-to-end demonstration exist.

**Weaknesses.** The wrist correction gives modest and conditional gains and reduced wrist speed on the s06 held-out subject. Finger articulation is not improved. Absolute depth bias is not corrected. The fixed-rotation control reproduces part of the joint-error gain, but the learned correction is the one that reduces direct root-angle error on s06.

## 5.3 Contributions

**Creativity and innovativeness.** The project's central idea is to constrain what is learned so that what must be preserved is preserved by construction. Instead of letting a network edit joint coordinates, it restricts learning to a rigid root rotation and a wrist trajectory on top of a structured MANO initialiser, and it makes the untrained network equal to the initialiser so that "do nothing" is always an admissible outcome. This differs from joint-wise temporal refinement (Zeng et al., 2022) in being hand-specific, structure-preserving, guarded and evaluated on unseen subjects. A second contribution is evaluative. The project pairs fitting-free metrics with a constant-rotation control: the control reduces joint error, while the direct root-angle result identifies an additional learned orientation gain. Movement suppression is reported alongside error.

**Why the system is necessary.** Retargeting from video is only as good as the hand trajectories it receives. Orientation bias and wrist noise propagate directly into robot hand and arm commands, and generic smoothing cannot remove them without degrading motion. A method that improves orientation without touching finger geometry fills a specific gap between estimators and retargeters.

**Practical and market value.** The pipeline processes recorded demonstrations offline into a documented trajectory format, with camera calibration and a visual comparison tool, without markers or gloves; the current quantitative validation remains offline and in camera space. This is relevant to low-cost demonstration collection for dexterous manipulation, to research groups building imitation-learning datasets from egocentric video, and to small robotics integrators who cannot afford motion-capture rigs. Its marketability is currently as an open research tool and a reference protocol, not a product: it has not been validated on arbitrary footage against an independent reference, and its output is in camera space.

## 5.4 Limitations and Future Improvements

**Limitations.**

1. *Evidence status.* All nine labelled subjects informed earlier development, and ARCTIC's official test subject has withheld ground truth. Three training seeds per fold provide an initial variability estimate; results remain fixed-protocol robustness evidence.
2. *Single estimator and dataset.* Conclusions concern WiLoR-mini's error structure on ARCTIC egocentric view 0, recorded in a controlled capture setting with a fixed set of objects. They may not transfer to other estimators, viewpoints, outdoor footage or unconstrained hands.
3. *Offline operation.* The networks use 15 future frames and the initialiser and wrist anchoring use whole supported segments. The method cannot run live.
4. *Camera-space output.* The refined output includes egocentric camera movement, so a world- or robot-frame consumer must apply its own camera transform.
5. *Finger articulation unchanged.* Aperture (about 9 mm) and palm-frame fingertip errors (about 17 to 18 mm) are those of the initialiser.
6. *Wrist depth bias and subject-specific movement suppression.* Signed depth bias of about −24 mm remains on s06. Wrist speed is damped to about 88 to 89% of ground truth on s06 because of a distribution mismatch across subjects: in Table D.1, eight of the nine subjects exhibit initialiser speed ratios above 1.0 (ranging from 1.01 to 1.20 due to residual high-frequency estimator jitter), whereas s06 starts below 1.0 (0.940). Consequently, the wrist TCN learns to attenuate high-frequency velocity fluctuations—which moves the eight over-energetic subjects toward 1.0, but inevitably damps s06 further below ground-truth speed. Guards calibrated on a single validation subject do not fully prevent this mismatch on a test subject whose baseline dynamics differ.
7. *Joint error and root angle are not interchangeable.* The fixed rotation reproduces part of the s06 joint-error gain, but does not lower the direct root-angle error; the learned correction lowers that angle on s06.
8. *No downstream evaluation.* Whether better orientation and wrist metrics improve retargeted robot motion is untested, and accuracy of the demonstration on arbitrary footage cannot be asserted without an independent reference.
9. *Occlusion granularity.* Mesh-based labels are cached for all 301 evaluation recordings and clear/occluded detected-frame results are reported in Section 4.9.6, but occlusion severity levels and per-occluder breakdowns are not analysed.

**Future improvements.**

* Repeat with more training seeds and evaluate on additional subjects, for example when held-out ground truth becomes available, and on additional datasets.
* Add a causal or rolling-window variant with a fixed look-ahead (for example 0.5 s), and measure latency, boundary behaviour and accuracy, to extend the method towards live teleoperation. A strictly causal design would require redesigned initialisation, one-sided smoothing and causal training.
* Integrate and validate a world-frame camera-tracking interface using a static-hand, moving-camera test against an independent ground-truth reference.
* Learn finger-articulation corrections under explicit geometric constraints, so that aperture and fingertip errors can improve without distorting hand geometry.
* Address depth bias with scale- and calibration-aware formulations, and make the wrist guard robust by validating on several subjects or conditioning velocity damping on estimated input jitter.
* Run the planned downstream evaluation with one fixed retargeting solver applied to ground truth, raw and refined tracks, and measure fingertip-vector error, robot-joint motion error and joint-limit saturation.
* Collect an independently measured reference (for example motion capture) for new footage to validate the demonstration quantitatively.
* Add severity-level occlusion stratification and uncertainty intervals.

## 5.5 Issues and Solutions

**Technical issues.**

| Issue | Cause and consequence | Resolution |
| --- | --- | --- |
| Early paired files labelled crop-local predictions as camera coordinates | A coordinate-convention defect: stored joints matched WiLoR's crop-local keypoints exactly instead of camera-frame reconstruction, so earlier results could not be trusted | The retained extractor converts crop translation and crop-ray rotation to the real camera. Older files were not used. A 0.5 mm MANO round-trip guard now rejects convention errors |
| Pairing by array position | Images and annotations paired by position could misalign wherever a subject's annotation offset applied | Pairing by numeric frame filename minus `ioi_offset`, with both index arrays stored. Rebuilt ground truth agreed with the old mapping to below 0.0003 mm where it happened to be correct |
| Rotation 6D flattening mismatch | Flattening disagreed with the inverse's column convention | Corrected and covered by a round-trip test |
| Missing mesh information read as "not occluded" | Unknown visibility treated as clear | Unknown and ambiguous labels are kept separate from clear ones. The saved evaluation separates externally occluded and clear detected frames |
| Unconstrained learned refiner set aside | A mask-aware residual TCN over wrist-relative joint coordinates (the earlier approach) risked geometric distortion. Development comparisons showed that correcting all finger rotations gave a worse balance of accuracy and geometry than root-only correction | Learning restricted to the root rotation and wrist trajectory on a structured initialiser, with a zero-initialised head and geometry guards |
| Absolute wrist supervision gave inconsistent depth shifts across subjects | The network learned subject-specific constant offsets | Mean-centred trajectory supervision and inference-time segment-mean anchoring |
| "Smooth but wrong" candidates won tuning | Acceleration-only objectives favour over-smoothing | A composite objective with accuracy, bone and aperture guards for every smoothing family (test T22) |
| Wrist correction failed guards in fold 3 | No trained candidate satisfied the validation constraints | Initialiser fallback was designed in as a valid, recorded outcome |
| Interrupted or changed training runs | Reusing partial stages would corrupt a study | Completed stages are reused only if settings match. Interrupted stages are preserved and restarted. The policy is frozen and hash-verified |
| Environment fragility | CUDA 11.7 wheels, `xformers`, a pinned git dependency for WiLoR-mini, `numpy` below 2 and `setuptools` below 81 | A locked `uv` environment and documented setup |

**Project management and team issues.**

* *Change of scope.* The project's scope was revised after the original proposal: the estimator comparison and causal stabiliser were replaced by the offline refinement study reported here. The evaluation protocol and data pipeline were fixed first, and learning was then restricted to the root rotation and wrist trajectory. The lesson is to fix the evaluation protocol and the data pipeline before investing in models.
* *Prior exposure.* Because early development used the same subjects as the final evaluation, the protocol was frozen and disclosed upfront in Section 1.3 rather than presented as confirmatory.
* *Two-member coordination.* The interface to the retargeting stage was defined as a documented trajectory file, so the two components could proceed independently. Downstream robot-space evaluation is outside this study.
* *Repository hygiene.* Generated datasets, caches, checkpoints and logs were moved out of version control into an ignored working folder, and documentation was consolidated to a methodology, a reproduction guide, a trajectory specification and a demonstration guide.

**Lessons learned.** (1) Verify coordinate conventions and data pairing first, because early, silent mismatches invalidate everything built on them. (2) Include a trivial but strong control, such as a constant rotation, before crediting a learned model. (3) Report movement preservation with every smoothness metric. (4) Build the protocol so that violations raise errors, and freeze and hash what has been decided before looking at test scores. (5) Make "do nothing" an admissible outcome of model selection. (6) State the evidential status of results precisely.

## 5.6 Conclusion

This project developed and evaluated an offline refinement method for frozen WiLoR-mini hand-motion predictions intended as input to dexterous-hand retargeting. The learned root-rotation correction reduced wrist-relative joint error from 17.99 to 11.92 mm on s06 and from 19.99 to 14.09 mm across nine subjects, while preserving aperture and palm-frame fingertip geometry. On s06, the direct MANO root-angle error fell from 10.47° to 7.83°; the fixed-rotation control reduced joint error but did not reduce this direct angle error. Learned wrist correction improved velocity error by about 11% when selected, but its position and acceleration gains were small, it reduced wrist speed on the held-out subject s06 (speed ratio 0.88) although across the nine subjects the ratio moved toward one (1.080 to 1.038), and it was rejected in one fold. The method operates offline and in camera space, and the project delivers a guarded refinement library, a documented trajectory handoff and a demonstration tool; downstream retargeter performance, finger-articulation correction, robust depth correction and world-frame output remain future work.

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
.venv/bin/python scripts/07_report_extensions.py --mode strict-guard
.venv/bin/python scripts/08_fill_report_placeholders.py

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
| `work/report_additions/strict_guard/summary.csv` | Wrist-only retrains and outer-fold scores using a 0.02 speed-ratio tolerance |
| `work/report_additions/placeholders/dataset_coverage.csv` | Corpus coverage and mesh-derived visibility labels for Table 3.4 |
| `work/report_additions/placeholders/visibility_annotation/annotation.json` | Per-recording and per-hand summary of the 301 mesh-visibility annotations |
| `work/report_additions/placeholders/seed42_fold_subjects.csv`, `seed42_root_angle_folds.csv`, `root_angle_macro.csv` | Frozen seed-42 fold evaluation of root-orientation geodesic error |
| `work/report_additions/placeholders/` | Fold-level CSVs generated by `scripts/08_fill_report_placeholders.py` |
| `docs/report_figures/qualitative_comparison.png` | Held-out s06 2D and 3D comparison for Figure 4.5 |

**Provenance of the reported results.**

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

## Appendix C: Demonstration Application User Guide

1. Install the demo requirements and start the application from the repository root: `uv pip install --python .venv/bin/python -r demo/requirements.txt`, then `.venv/bin/python -m streamlit run demo/app.py --server.address 127.0.0.1`, and open `http://localhost:8501`. FFmpeg and ffprobe must be on the path.
2. **Dataset demonstration:** choose a subject and recording, press *Load dataset recording*, and the application applies all eleven methods using the fold model in which that subject was held out.
3. **Your footage:** upload a clip of up to 60 seconds (5 to 10 seconds recommended, one person, good light, 30 fps or higher), set the detection confidence, optionally select a camera profile, and press *Process recording*.
4. **Calibrate camera (optional):** print the 9 × 6 checkerboard at 100% scale, capture 12 to 40 varied views, calculate the profile, and select *Use this profile for recordings*.
5. Inspect results in *Video & 3D*, *Trajectories* and *Clip metrics*. Download the trajectory archive for a downstream consumer.

> **[INSERT FIGURES C.1 to C.4: Annotated screenshots of each step]**

The application processes clips offline in camera coordinates. Metrics are shown only when a matching independent reference is supplied.

## Appendix D: Supplementary Results Tables

All values use detected frames from each subject’s outer-test fold model (not the single s06 deployment model). Subject rows are equally weighted; full hand- and recording-level outputs remain in the CSV files under `work/cross_subject/`.

**Table D.1** Per-subject initialiser and complete-refinement results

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

**Table D.2** Tuned smoothing parameters by fold

| Fold | Savitzky–Golay window / order | One Euro minimum cutoff / beta | Pose / wrist-XY / wrist-depth smoothness |
| --- | --- | --- | --- |
| 1 | 15 / 2 | 3.560 / 12.395 | 10 / 1 / 10 |
| 2 | 15 / 3 | 3.169 / 2.074 | 10 / 1 / 100 |
| 3 | 15 / 3 | 2.547 / 9.078 | 10 / 1 / 100 |

**Table D.3** Neural checkpoint selection by fold

| Fold | Orientation selected epoch / trained epochs | Wrist selected epoch / trained epochs | Wrist fallback to initializer |
| --- | --- | --- | --- |
| 1 | 12 / 27 | 9 / 24 | No |
| 2 | 5 / 20 | 7 / 22 | No |
| 3 | 1 / 16 | 0 / 15 | Yes |

**Table D.4** Wrist guard transfer check (speed-ratio tolerance tightened from 0.05 to 0.02)

| Test fold | Wrist-stage selection | Subjects scored | Position error (mm) | Velocity error (mm/s) | Acceleration error (mm/s²) | Speed ratio | Lag (frames) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fold 1 | Learned, epoch 9 | s01, s05, s09 | 38.216 | 67.647 | 1161.264 | 1.059 | 0.124 |
| Fold 2 | Learned, epoch 7 | s04, s06, s08 | 40.506 | 63.918 | 1100.320 | 0.986 | 0.092 |
| Fold 3 | Initialiser fallback | s02, s07, s10 | 31.672 | 68.822 | 952.681 | 1.069 | 0.000 |
| Nine-subject macro | As selected above | All nine | 36.798 | 66.796 | 1071.421 | 1.038 | 0.072 |

The wrist stages were retrained under the tighter tolerance and selected the same epochs as the original run in every fold (epochs 9 and 7 in folds 1 and 2, initialiser fallback in fold 3; Table D.3). The nine-subject metrics are close to, but not identical to, the original run (for example 36.798 versus 36.816 mm wrist position). On s06 in fold 2, position error changed from 37.276 to 36.205 mm, velocity error from 82.432 to 74.091 mm/s, and acceleration error from 1297.510 to 1276.206 mm/s², while the speed ratio moved from 0.940 to 0.893, a larger shortfall (deviation from one increased from 0.060 to 0.107). A smaller tolerance alone therefore did not address transfer to s06: the validation subject did not predict its speed behaviour.

**Table D.5** Across-fold seed variability. Each seed value is the equal-subject macro average over the three outer folds. Lower error is better; speed ratio is prediction / ground truth.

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

## Appendix E: Complete Automated Test Case Inventory

**Table E.1** Complete automated test cases (`pytest`)

| ID | Test (file :: function) | Requirement | What it verifies | Result |
| --- | --- | --- | --- | --- |
| T1 | test_build_cli :: test_preview_never_builds_or_deletes | FR1, NFR5 | The preview mode performs no build or deletion | Passed |
| T2 | test_build_cli :: test_force_rebuild_leaves_existing_pairs_for_atomic_replacement | NFR5 | A forced rebuild keeps existing pairs until atomic replacement | Passed |
| T3 | test_build_cli :: test_pair_with_old_split_is_rebuilt | FR1 | A pair with a stale split label is not treated as complete | Passed |
| T4 | test_calibration :: test_synthetic_calibration_recovers_focal_length | FR14 | Calibration recovers the focal length of a synthetic camera | Passed |
| T5 | test_calibration :: test_calibration_requires_view_count_and_spatial_diversity | FR14 | Too few or poorly spread views are rejected | Passed |
| T6 | test_calibration :: test_checkerboard_detection_and_missing_pattern_feedback | FR14 | Corners are detected, and a missing pattern gives feedback | Passed |
| T7 | test_calibration :: test_profile_resolution_scaling_and_crop_rejection | FR14 | Intrinsics rescale with resolution, and crop mismatches are rejected | Passed |
| T8 | test_demo_ui :: test_replacing_reference_hides_previous_projected_video | FR14 | A stale projected video is hidden when the reference changes | Skipped† |
| T9 | test_demonstration :: test_metrics_use_matched_support_and_preserve_constant_offset_derivatives | FR11, FR14 | Metrics use matched support, and constant offsets leave derivative errors unchanged | Passed |
| T10 | test_demonstration :: test_reference_free_mode_never_reports_accuracy | FR14, NFR1 | No accuracy is reported without a reference | Passed |
| T11 | test_demonstration :: test_uploaded_reference_requires_exact_time_and_coordinate_contract | FR14 | A reference must match timestamps, frame and metadata exactly | Passed |
| T12 | test_demonstration :: test_dataset_routing_requires_unique_held_out_fold | NFR1, FR14 | A recording is routed to exactly one fold in which it was held out | Passed |
| T13 | test_demonstration :: test_footage_result_identity_tracks_inputs_and_active_camera_settings | FR14 | A displayed result identifies its inputs and camera settings | Passed |
| T14 | test_motion :: test_linear_and_constant_motion_are_preserved | FR4, FR5 | Smoothing leaves linear and constant motion unchanged | Passed |
| T15 | test_motion :: test_rotation_branch_cut_and_proper_projection | FR5, NFR2 | Rotation smoothing handles branch cuts and returns proper rotations | Passed |
| T16 | test_motion :: test_mano_handedness_and_crop_roundtrip | FR3 | MANO decoding with handedness and crop reproduces the raw joints | Passed |
| T17 | test_motion :: test_missing_runs_are_bounded_and_not_extrapolated | FR5, NFR3 | Gaps beyond ten frames and edge gaps stay unsupported | Passed |
| T18 | test_motion :: test_inference_never_uses_gt_and_keeps_shape_fixed | NFR1, FR5 | Inference succeeds with ground truth removed, and shape is constant | Passed |
| T19 | test_motion :: test_constant_depth_bias_is_not_claimed_corrected | FR11 | A constant depth bias remains visible in the metrics | Passed |
| T20 | test_motion :: test_export_retains_parameters_when_one_hand_is_absent | FR13 | Export keeps parameters and masks when one hand is absent | Passed |
| T21 | test_motion :: test_parameter_disagreement_is_rejected | FR3 | A MANO/joint mismatch beyond tolerance raises an error | Passed |
| T22 | test_motion :: test_fidelity_guards_reject_smooth_but_wrong_motion | FR6, NFR4 | A smooth but inaccurate candidate is infeasible | Passed |
| T23 | test_motion :: test_visibility_depth_proxy_distinguishes_ambiguity | (diagnostic) | The occlusion proxy labels near-surface hits as ambiguous | Skipped† |
| T24 | test_motion :: test_one_euro_matches_filtered_derivative_reference | FR4 | One Euro matches a reference implementation | Passed |
| T25 | test_motion :: test_rotation_alignment_diagnostic_preserves_scale_and_rejects_reflection | FR11 | The rotation-alignment diagnostic neither rescales nor reflects | Passed |
| T26 | test_motion :: test_training_only_fixed_rotation_control_preserves_shape_and_wrist | FR9 | The control uses training data only and changes neither shape nor wrist | Passed |
| T27 | test_neural :: test_exponential_has_finite_zero_gradients_and_proper_rotations | FR7 | The SO(3) exponential has finite gradients at zero and yields proper rotations | Passed |
| T28 | test_neural :: test_compact_decoder_matches_mano_and_backpropagates | FR7 | The compact decoder equals MANO and is differentiable | Passed |
| T29 | test_neural :: test_identity_chunking_and_geometry_preservation (orientation, wrist) | FR7, FR8, NFR2 | The untrained model is the identity, chunked inference matches, and geometry is preserved | Passed |
| T30 | test_neural :: test_loss_masks_invalid_gt_and_backpropagates (orientation, wrist) | FR7, FR8 | Invalid ground truth is masked, and gradients are finite | Passed |
| T31 | test_neural :: test_correction_type_survives_checkpoint_loading | FR10 | The saved objective is restored on loading | Passed |
| T32 | test_pipeline :: test_centered_wrist_loss_ignores_constant_offset_and_has_finite_gradient | FR8 | The wrist loss ignores a constant offset | Passed |
| T33 | test_pipeline :: test_assembly_preserves_selected_pose_and_wrist_without_gt | FR10, NFR1 | Assembly keeps the selected pose and wrist without ground truth | Passed |
| T34 | test_pipeline :: test_wrist_selection_rejects_motion_suppression_and_position_drift | FR9 | Guards reject candidates that suppress motion or drift in position | Passed |
| T35 | test_video :: test_calibration_resizes_without_changing_projection_rays | FR14 | Rescaling intrinsics preserves projection rays | Passed |
| T36 | test_video :: test_invalid_intrinsics_are_rejected (parametrised) | FR14 | Invalid intrinsics are refused | Passed |
| T37 | test_video :: test_video_adapter_preserves_wilor_conventions_and_missing_hand | FR3, FR14 | The adapter keeps WiLoR conventions and handles a missing hand | Passed |
| T38 | test_video :: test_footage_signature_includes_hand_confidence_threshold | FR14 | Cached results are keyed by the detection threshold | Passed |
| T39 | test_video :: test_empty_recording_is_rejected | FR14 | A clip with no usable frames is refused | Passed |
| T40 | test_views :: test_projection_anchor_centres_hand_in_detection_box | FR14 | The display anchor centres the hand in its detection box | Passed |
| T41 | test_views :: test_pose_sequence_has_playback_slider_and_solid_hand_traces | FR14 | The 3D viewer exposes playback controls and hand traces | Passed |

## Appendix F: Supporting Documents

> Meeting minutes with the supervisor, the interface agreement with the second project member, and any progress tracking sheets, if required by the faculty template.

---

# Figure and Table Placement Guide

Everything marked **INSERT** in the text, in order. "Generate" means produce it from existing artefacts. "Draw" means create it with a diagramming tool, and most have a Mermaid draft in the text.

| Location | Item | Type | Source or how to obtain |
| --- | --- | --- | --- |
| 2.3.4 | Table 2.1 Gap analysis | Table | In text; re-verify ratings |
| 3.1 | Figure 3.1 Research stages | Draw | Mermaid draft in text |
| 3.3 | Figure 3.2 System architecture | Draw | Mermaid draft in text |
| 3.4.2 | Table 3.4 Dataset summary statistics | Table | Generated from paired `.npz` files & `coverage.csv` |
| 3.4.4 | Figure 3.3 Fold assignment grid | Draw | 9 × 3 grid from Table 3.6 |
| 4.1 | Figure 4.1 Module dependency diagram | Draw | From `src/hand_motion/` imports |
| 4.7 | Figures 4.2 to 4.4 Demo screenshots | Screenshot | Streamlit app: Video & 3D, Trajectories, calibration |
| 4.9.1 | Figure 4.5 Qualitative visual comparison | Generated | `docs/report_figures/qualitative_comparison.png`: projected and 3D overlays for raw, initializer, refinement and ground truth |
| 4.9.1 | Figure 4.6 Method ladder | Insert | `docs/report_figures/method_ladder.png` |
| 4.9.1 | Figure 4.7 Wrist speed trace | Insert | `docs/report_figures/wrist_speed.png` |
| 4.9.3 | Figure 4.8 Joint error by subject | Insert | `docs/report_figures/subject_joint_error.png` |
| 4.9.3 | Figure 4.9 Subject-paired intervals | Insert | `docs/report_figures/subject_paired_intervals.png` |
| Appendix C | Figures C.1 to C.4 | Screenshot | Demo application |
| Appendix D | Tables D.1 to D.5 | Table | `work/cross_subject/` and `work/report_additions/` CSV files |
| Appendix E | Table E.1 Complete test inventory | Table | In text |
