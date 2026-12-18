# Temporal Refinement of Frozen WiLoR Hand Motion: Structured MANO Stabilization with Learned Orientation and Wrist Correction

## Abstract

Single-camera hand estimators such as WiLoR predict each video frame independently, so their egocentric trajectories can exhibit jitter, short detection gaps, and frame-to-frame shape drift. This study evaluates an offline refinement pipeline for frozen WiLoR-mini predictions, meaning that the estimator's released weights remain unchanged. Offline processing operates on recorded sequences rather than live video. Its structured stabilizer uses MANO, a parametric hand model that represents hand shape and joint pose, to fix a hand shape for each recording, giving greater weight to frames with higher detection confidence. It smooths joint rotations, the wrist ray (the wrist's direction from the camera), and log-depth (the logarithm of the wrist's depth along the camera's forward axis), and bridges detection gaps of up to ten frames. On held-out subject s06, this stage reduces wrist acceleration error from 9,047 to 1,298 mm/s² and velocity error from 209 to 82 mm/s, outperforming tuned Savitzky-Golay and One Euro filters on acceleration. Two guarded temporal convolutional networks, which learn from neighboring frames, then target remaining errors: a bounded correction to the MANO root rotation and a wrist-trajectory correction trained on path shape after its average offset is removed. Restricting the orientation correction to the root preserves bone lengths and finger apertures (thumb-to-fingertip distances) by construction; validation also allows either network to fall back to the stabilizer. Evaluation on ARCTIC egocentric footage covers nine subjects and 301 recordings, with metrics for camera-aligned joint and root-angle error, palm-frame fingertip and aperture error, and wrist position and motion. On s06, the learned orientation stage reduces joint error from 17.99 to 11.92 mm and root-angle error from 10.47° to 7.83°. Across three subject-grouped folds, joint error falls from 19.99 to 14.09 mm for every subject, while aperture and fingertip errors remain unchanged. Mean wrist-velocity error improves, but wrist-acceleration gains are small and wrist speed is suppressed on s06.

---

## Acknowledgement

I would like to thank my supervisor, Assoc. Prof. Ts. Dr Yu Yong Poh, for his guidance and expertise throughout this project. His insights helped shape this work and bring it to completion. I also thank the Centre for Business Incubation and Entrepreneurial Ventures (CBIEV) for providing the computing resources used in this research.

I am grateful to my family and friends for their support and encouragement throughout this work. Their encouragement continues to motivate me as I pursue my career goals.

---

## Table of Contents

1. Introduction

* 1.1 Background of the Study
* 1.1.1 From Per-Frame Prediction to Hand-Motion Trajectories


* 1.2 Problem Statement, Aim, and Objectives
* 1.2.1 Problem Statement
* 1.2.2 Aim
* 1.2.3 Statement of Proposed Contributions
* 1.2.4 Research Questions
* 1.2.5 Objectives


* 1.3 Evaluation-Population Limitation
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
* 2.3 Temporal Refinement Methods and Evidence Gap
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
* 4.10 Prototype Demonstration
* 4.11 Results Summary

5. Discussions and Conclusion

* 5.1 Summary
* 5.2 Achievements
* 5.3 Contributions
* 5.4 Limitations and Future Work
* 5.5 Issues and Solutions
* 5.6 Conclusion

References · Appendices

---

# Chapter 1

# Introduction

Section 1.1 introduces vision-based hand-motion capture and the temporal errors that arise when frame-level predictions are used as trajectories. Section 1.2 defines the stabilization problem, the residual errors to be studied, and the research questions and objectives. Section 1.3 states the limits of the available evaluation population. Section 1.4 defines the proposed scope and evaluation protocol, and Section 1.5 summarizes the chapter.

## 1.1 Background of the Study

A hand-motion estimator converts each video frame into a three-dimensional hand pose. In motion capture, frame-level predictions must form a coherent trajectory. Rotational noise appears as fingertip jitter, changing shape estimates alter apparent bone lengths, wrist noise inflates speed, and missed detections create gaps. This project examines how to stabilize frozen WiLoR-mini predictions while preserving genuine movement and hand geometry.

### 1.1.1 From Per-Frame Prediction to Hand-Motion Trajectories

A video-based hand-motion pipeline has two relevant stages:

1. **Perception.** A monocular video stream is converted into a structured description of hand configuration, such as 3D joint positions or a parametric hand mesh, together with wrist position and orientation.
2. **Temporal refinement.** Frame-level estimates are corrected and stabilized over time to reduce jitter, shape drift and short detection gaps while preserving genuine movement.

This project evaluates temporal refinement of frozen WiLoR-mini predictions and exports camera-space trajectories containing joints, wrist pose, MANO parameters, and validity masks (Section 3.9). Camera-space positions are measured relative to the camera; validity masks indicate which frames contain usable output.

The goal is a coherent motion trajectory built from frame-level estimates. Fixing hand shape and applying structured smoothing can address several sources of temporal noise, although smoothing alone cannot correct a persistent orientation mismatch. Stronger filtering can also attenuate genuine movement. The method therefore separates temporal stabilization from bounded residual corrections for orientation and wrist motion.

## 1.2 Problem Statement, Aim, and Objectives

### 1.2.1 Problem Statement

Monocular 3D hand estimators have improved, but their per-frame predictions do not always form stable trajectories. In video, small pose fluctuations appear as jitter, changing shape estimates alter apparent bone lengths, and missed detections create gaps. This project studies how to convert frozen WiLoR-mini predictions into a usable trajectory without retraining the estimator or suppressing real movement. Smoothing does not resolve every error: a temporal filter cannot remove a persistent whole-hand orientation mismatch. Wrist placement and movement also remain uncertain, particularly in depth.

The evaluation compares linear gap filling, tuned Savitzky–Golay and One Euro filters, and a structured MANO stabilizer. It measures pose and wrist errors alongside movement amplitude, lag, and placement so that error reductions can be interpreted in light of possible motion attenuation.

The study also evaluates a learned root-rotation correction against a training-fitted constant-rotation control. This control serves as a diagnostic for persistent orientation offsets; it is neither intended as a correction for arbitrary footage nor evidence about the cause of an offset. Direct root-angle scores accompany joint-error measurements. A learned wrist correction is assessed separately for placement and movement preservation.

### 1.2.2 Aim

To characterize temporal instability in frozen WiLoR-mini predictions on egocentric video and evaluate an offline structured MANO stabilizer and guarded learned residuals that reduce instability and residual orientation error while preserving finger geometry and measuring movement suppression.

### 1.2.3 Statement of Proposed Contributions

The study makes four contributions: (1) a characterization of temporal errors in frozen WiLoR-mini predictions on egocentric video; (2) a structured MANO stabilizer that fixes shape, smooths rotations and wrist motion, and bridges short gaps; (3) guarded learned corrections to the initial estimates, limited to root orientation and wrist trajectory, with the stabilizer available as a fallback; and (4) an evaluation protocol comparing tuned filters and controls across accuracy, geometry, movement preservation, visibility groups, and subject-grouped performance. The trajectory API and demonstration application support inspection of refined output on dataset recordings and new footage.

### 1.2.4 Research Questions

* **RQ1 (temporal instability):** How much do tuned temporal filters and a structured MANO stabilizer reduce pose and wrist instability in frozen WiLoR-mini predictions, and what do they cost in movement amplitude, timing and placement?
* **RQ2 (residual orientation):** After stabilization, does a learned correction restricted to the MANO root reduce orientation-sensitive joint and direct root-angle error while preserving finger geometry, and how does it compare with a training-fitted constant-rotation diagnostic?
* **RQ3 (wrist residual):** Does a learned wrist correction improve wrist placement and movement beyond the stabilizer, and are any error reductions accompanied by movement suppression?
* **RQ4 (subject and visibility robustness):** To what extent do the methods' gains hold across subject-grouped folds and clear versus externally occluded frames?

### 1.2.5 Objectives

1. To build a paired dataset of ARCTIC ground truth and frozen WiLoR-mini predictions in a verified camera-frame convention; to characterize temporal instability; and to compare raw output, linear gap filling, tuned Savitzky-Golay, One Euro and structured MANO stabilization using accuracy and movement-preservation measures (RQ1).
2. To design, train and select a whole-hand orientation correction that acts only on the MANO root rotation, and to evaluate it against the structured initializer and a training-fitted constant-rotation control, scoring orientation directly with a MANO root-angle metric as well as through joint error (RQ2).
3. To design, train and select a wrist-movement correction supervised on mean-centered trajectory shape, to assemble it with the orientation correction, and to evaluate wrist position, velocity, acceleration, speed ratio and lag (RQ3).
4. To evaluate the frozen pipeline in a held-out-subject run and a three-fold subject-grouped assessment, and to compare selected methods on clear and externally occluded frames, reporting per-subject results and subject-paired bootstrap intervals (RQ4).
5. To provide a documented trajectory export and a demonstration application, including guided camera calibration and a video adapter, so that the refined output can be inspected on new footage.

## 1.3 Evaluation-Population Limitation

The nine subjects with locally available scores did not form an untouched test population; they informed earlier development of model variants, losses, and architecture. The subject-grouped assessment therefore measures robustness under a fixed protocol, not performance on previously unseen subjects. ARCTIC’s official test subject (s03) has no released ground truth and cannot be included in local scoring.

## 1.4 Project Scope

### 1.4.1 In Scope

The study pairs frozen WiLoR-mini predictions with ARCTIC egocentric view-0 annotations, compares tuned classical filters with a structured MANO stabilizer, and evaluates guarded orientation and wrist corrections. It includes a held-out s06 run, three subject-grouped folds across nine labeled subjects, and a clear-versus-occluded analysis. A prototype demonstrates a local video-to-trajectory workflow for inspecting refined hand motion.

### 1.4.2 Out of Scope

The study will not train or compare pose estimators. The refinement pipeline will be offline and camera-space, with no causal or world-frame output. It will stabilize but not learn finger articulation, and will measure but not correct absolute depth bias. No new human data will be collected; occlusion will be reported as a clear/externally-occluded split without severity or occluder-specific analysis.

### 1.4.3 Support and Eligibility Criteria

A frame is *detected* if WiLoR-mini returned a hand of the given side with finite joints and positive wrist depth. A frame is *supported* if it is detected, or if it lies inside an interior gap of at most ten frames bounded by detections on both sides. Leading, trailing and longer gaps remain unsupported and are output as NaN. Accuracy is scored on detected frames shared by all compared methods. Short-gap frames are reported separately, and coverage is reported before accuracy exclusions. A hand track enters accuracy evaluation only if it has at least 50 detections.

### 1.4.4 Metric and Aggregation Protocol

All accuracy metrics will be computed without fitting predictions to ground truth (no Procrustes alignment or scale fitting). Frames will be averaged within each hand, hands within each recording, and recordings equally within each subject. In the subject-grouped assessment, subjects will then receive equal weight. Paired differences against the structured initializer will be summarized with 2,000 bootstrap draws (seed 42). In each draw, recordings in the deployment run or subjects in the three-fold assessment are sampled with replacement to estimate uncertainty in the mean difference. Metric definitions are given in Section 3.8.

### 1.4.5 Data Used

ARCTIC (Fan et al., 2023) and the MANO hand model (Romero et al., 2017) are used under their respective licenses for benchmarking and offline evaluation. No data or MANO assets are redistributed, and no new human-subject data are collected. User-supplied footage in the demonstration is processed locally and is not uploaded.

## 1.5 Chapter Summary

This chapter frames the proposed work as temporal refinement of frozen hand predictions and defines its methods, evaluation constraints and scope.

---

# Chapter 2

# Literature Review

This chapter reviews the literature needed to understand and address temporal instability in monocular hand predictions. Section 2.1 establishes why WiLoR-mini's MANO output is suitable for structured refinement. Section 2.2 reviews dataset and evaluation conventions and explains the role of MANO. Section 2.3 compares classical and learned temporal refinement and identifies the evidence gap addressed here. Section 2.4 summarizes the argument.

## 2.1 Monocular 3D Hand Pose and Mesh Estimation

Recovering the three-dimensional configuration of a hand from a single RGB image is ill-posed, meaning that multiple 3D hand poses can explain the same image. Depth is ambiguous, the hand has many degrees of freedom within a small image region, and self-occlusion and hand-object occlusion are frequent. Approaches divide broadly into those that predict a set of keypoint coordinates and those that fit a parametric hand model.

### 2.1.1 Lightweight Landmark-Based Pipelines

Lightweight landmark pipelines such as MediaPipe Hands (Zhang et al., 2020) prioritize responsive 2.5D skeleton prediction from RGB. Here, 2.5D means that the model predicts image-plane position plus an estimated depth coordinate, rather than reconstructing a complete hand mesh. These pipelines support interactive tracking but do not expose MANO shape or joint rotations. Because this method requires those parameters to fix shape and smooth articulation, MediaPipe is included as context rather than as an evaluated baseline.

### 2.1.2 Transformer-Based Hand Mesh Reconstruction

A second line of work fits the MANO parametric hand model (Romero, Tzionas, & Black, 2017) to the image, producing an articulated mesh. MANO factorizes hand geometry into shape parameters, which describe an individual's proportions, and pose parameters, which describe articulation.

HaMeR (Pavlakos et al., 2024) established the current scaling-driven approach. It uses a fully transformer-based architecture built on a large Vision Transformer and attributes its performance primarily to scaling both network capacity and training data across multiple datasets. The authors report consistent improvement over prior baselines, including reconstruction under occlusion during hand-object and hand-hand interaction from both third-person and egocentric viewpoints.

WiLoR (Potamias, Zhang, Deng, & Zafeiriou, 2024) addresses hand localization and reconstruction in unconstrained settings through an end-to-end formulation that builds on the same architectural family. For each cropped hand image, it predicts MANO shape, per-joint rotations, global orientation, and a weak-perspective camera. This project uses **WiLoR-mini**, an open-source repackaging of the WiLoR detector and reconstruction network (Warmshao, n.d.), with its released weights and no fine-tuning.

### 2.1.3 Implications for Estimator Selection

WiLoR-mini was selected because it exposes MANO parameters and is publicly available for use with egocentric imagery. This representation supports fixed shape, valid-rotation smoothing, and a rigid root correction that preserves within-hand distances. The study evaluates one frozen estimator, so its findings may not transfer to other estimators.

WiLoR predicts in a crop-local virtual camera. Its outputs must therefore be converted from crop translation and crop-ray rotation to the real camera frame before comparison with camera-frame ground truth. The data pipeline specifies this conversion and checks it against the MANO reconstruction (Section 3.4.1).

## 2.2 Datasets, Evaluation Conventions, and Hand Representation

### 2.2.1 Benchmark Datasets and What They Measure

FreiHAND (Zimmermann et al., 2019), HO-3D (Hampali et al., 2020) and DexYCB (Chao et al., 2021) support important per-frame and interaction studies, but do not provide the same egocentric sequential evaluation setting used here. ARCTIC (Fan et al., 2023) supplies continuous 30 Hz bimanual manipulation sequences, MANO annotations, an egocentric view and multiple labeled subjects. These properties support trajectory metrics and subject-grouped evaluation. Ground truth for official test subject s03 is withheld, limiting local scoring to nine subjects.

### 2.2.2 Kinematic Representation of Hand Configuration

The MANO model (Romero et al., 2017) separates shape from pose, allowing articulation to be expressed independently of an individual's proportions. This separation underpins the method. Fixing one shape per hand and recording prevents bone lengths from fluctuating across frames, removing one source of jitter in joint-coordinate estimates. A correction applied only to the root rotation produces a rigid rotation about the wrist and therefore preserves every distance between joints of the same hand, including thumb-to-fingertip distances (apertures). This lets the method improve orientation while preserving hand geometry.

### 2.2.3 Evaluation Conventions and Their Blind Spots

Per-frame MPJPE (mean per-joint position error) and PA-MPJPE (the same error after Procrustes alignment, which fits the prediction to the reference by rotation, translation, and scale) are useful reconstruction measures, but neither describes a trajectory. PA-MPJPE also removes global rotation, while wrist-relative scores omit wrist placement. Accordingly, the evaluation pairs camera-aligned wrist-relative joint error with direct MANO root-angle error, palm-frame fingertip and aperture measures, and wrist position and temporal metrics. Predictions are not aligned to ground truth for scoring (Section 3.8).

## 2.3 Temporal Refinement Methods and Evidence Gap

### 2.3.1 Classical Filtering and the Smoothing Trade-Off

Savitzky-Golay filtering (Savitzky & Golay, 1964) smooths with a local polynomial, while the One Euro filter (Casiez, Roussel, & Vogel, 2012) adapts its cutoff to signal speed to balance jitter and lag. Kalman filtering (Kalman, 1960) is another established approach. All trade noise against fidelity: stronger smoothing can attenuate genuine fast movement. Zeng et al. (2022) make this cost explicit for long-window low-pass filtering. Comparisons should therefore report movement preservation alongside error and tune methods under a shared protocol. The structured stabilizer uses robust penalized smoothing to reduce the influence of isolated outliers relative to ordinary least squares.

### 2.3.2 Learned Temporal Refinement

SmoothNet (Zeng et al., 2022) is a relevant learned approach. It treats pose jitter as a temporal error that often appears as acceleration and reports that a long-receptive-field temporal model can reduce it, while warning that smoothing can remove useful motion. Its joint-wise body-pose design does not directly address hand shape, MANO structure or wrist trajectory. Temporal convolutional networks (Bai, Kolter, & Koltun, 2018) use convolution operations across neighboring time points to learn patterns in a sequence. The proposed method uses a residual TCN, a temporal convolutional network that predicts adjustments to an existing estimate, with a 31-frame receptive field (the number of frames it can use at once) to predict bounded corrections to structured MANO quantities rather than unconstrained joint coordinates. The network architecture alone does not establish that temporal context is responsible for a gain: a constant-rotation control is also needed to identify what can be explained by a persistent offset. That control is fitted on training subjects and is diagnostic, not a proposed correction for new footage. Checkpoint selection will use validation guards, with the untrained network (equivalent to no correction) eligible for selection.

The method operates offline. Its networks use 15 future frames, and the stabilizer smooths supported segments; it is not designed for live processing.

### 2.3.3 Gap Analysis

**Table 2.1** Coverage of temporal and geometric properties in hand-motion methods (author's reading of the cited works).

| Representative work | Temporal stability measured | Movement suppression measured | Orientation bias measured directly | Hand geometry preserved by design | Held-out-subject evaluation |
| --- | --- | --- | --- | --- | --- |
| MediaPipe Hands (Zhang et al., 2020) | ◐ | ✗ | ✗ | ✗ | ✗ |
| WiLoR / HaMeR (Potamias et al., 2024; Pavlakos et al., 2024) | ✗ | ✗ | ◐ | ◐ | ✗ |
| Benchmarks: FreiHAND, HO-3D, DexYCB, ARCTIC | ✗ | ✗ | ◐ | ✗ | ◐ |
| One Euro / Savitzky-Golay / Kalman filtering | ✓ | ◐ | ✗ | ✗ | ✗ |
| SmoothNet (Zeng et al., 2022) | ✓ | ◐ | ✗ | ✗ | ◐ |
| **This proposed study** | planned | planned | planned | planned | planned |

For prior-work rows, ✓ indicates an addressed and reported property, ◐ indicates partial or non-comparable coverage, and ✗ indicates no coverage. In the proposed-study row, “planned” identifies a planned evaluation or design property, not a completed result.

Prior work rarely evaluates frozen hand predictions as trajectories while considering temporal stability, movement suppression, residual orientation error, geometry preservation, and subject-level robustness together. This study addresses that gap for one estimator and dataset through an empirical structured-refinement evaluation. It does not claim that no prior method has combined these properties.

## 2.4 Chapter Summary

Prior work establishes strong per-frame estimators and useful temporal refiners, but trajectory stability, movement preservation, MANO geometry, and subject-level evaluation have rarely been examined together for egocentric hand motion. This study examines that combination for one frozen estimator and dataset.

---

# Chapter 3

# Methodology

This chapter describes the paired evaluation, structured stabilizer, learned residuals, and subject-grouped protocol. It defines the methodological choices used to support reproducibility and interpretation; software and setup details are summarized where relevant.

## 3.1 Research Design and Overall Approach

The study uses an empirical, quantitative, comparative design. It evaluates refinement stages applied to one frozen, pretrained estimator against tuned classical baselines and a control, using shared data, splits, and metrics.

The design is **paired within recordings**: every method uses the same recordings and matched detected frames. It is **between-subjects across folds**: each locally labeled subject is tested once using a pipeline tuned and trained without that subject.

The research proceeds through the stages below, with each stage using the previous stage's output. In the figure, GT is shorthand for ground truth, the reference annotations against which predictions are evaluated.

> **[INSERT FIGURE 3.1: Sequence of research stages]** Draft (redraw in draw.io or PowerPoint):
> ```mermaid
> flowchart LR
>   A[Pair ARCTIC GT with frozen WiLoR-mini predictions] --> B[Tune baselines on validation subject]
>   B --> C[Structured MANO initializer]
>   C --> D[Train orientation and wrist corrections]
>   D --> E[Select checkpoints under guards and freeze policy]
>   E --> F[Evaluate on held-out subject s06]
>   F --> G[Three-fold subject-grouped assessment]
>   G --> H[Export trajectories and demonstrate]
> 
> ```
> 
> 

RQ1 (baselines and initializer) provides the foundation for RQ2 and RQ3: both learned corrections are trained on the structured initializer's output and compared against it. The corrections are trained independently and then assembled. RQ4 repeats the procedure within three subject-grouped folds. The export and demonstration (Objective 5) use the frozen policy.

## 3.2 Design Constraints

Five requirements guide the method: preserve camera-frame pairing and MANO conventions; keep training, validation, and test subjects separate; stabilize pose and wrist motion while leaving unsupported gaps invalid; constrain learned pose correction to a rigid root rotation; and compare methods under a shared validation protocol that reports movement preservation alongside error. Frozen configurations and source hashes support reproducibility. Sections 3.4–3.8 describe the data, model, split, and metric procedures.

## 3.3 System Architecture

The proposed system will consist of a data pipeline, a refinement pipeline, an evaluation pipeline and a delivery layer. The delivery layer will export trajectory archives and provide a Streamlit application for inspecting dataset and user-supplied recordings.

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
>     P --> S[Structured initializer: fixed shape, robust rotations, wrist ray + log-depth]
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
>   A --> D[Streamlit demo + video adapter + calibration]
> 
> ```
> 
> 

Three configurations of the system will be run, corresponding to the research questions:

* **Baseline and initializer configuration (RQ1):** estimator output through the four baselines and the structured initializer, each tuned on validation, evaluated on the test subject(s).
* **Learned-correction configuration (RQ2, RQ3):** the initializer's output through the orientation correction, the wrist correction and their assembly, with checkpoints selected on validation and a constant-rotation control fitted on training data.
* **Subject-grouped configuration (RQ4):** the two configurations above repeated independently inside each of three folds, with all policies frozen before any outer-test score is viewed.

## 3.4 Dataset and Data Preparation

### 3.4.1 Pairing, Coordinate Conversion and Joint Order

ARCTIC egocentric view 0 images (2800 × 2000 pixels) are resized by 0.3 to 840 × 600, and the camera intrinsics, which describe the camera's focal lengths and image center, are scaled accordingly. Prediction and ground-truth arrays are paired using the numeric image filename minus the subject's annotation offset (`ioi_offset`), not by array position, and both index arrays are stored. Ground-truth joints are reconstructed from the MANO parameters in ARCTIC's annotations, transformed to the camera frame using the stored extrinsics (the camera's position and orientation relative to the scene), and mapped to OpenPose-21 order, a convention for labeling 21 hand joints (wrist 0; thumb 1 to 4; index 5 to 8; middle 9 to 12; ring 13 to 16; little 17 to 20; fingertips 4, 8, 12, 16, 20). All coordinates are in metres with x right, y down, and z forward.

WiLoR predicts coordinates relative to a virtual camera centered on a cropped hand image. Given a padded square bounding box of side $b = s_{\text{pad}} \max(x_2 - x_1, y_2 - y_1)$, focal length $f = (K_{0,0} + K_{1,1}) / 2$, principal point $(c_x, c_y)$, and weak-perspective camera output $(s, t_x, t_y)$, the full-image camera translation $\mathbf{t}$ is recovered using a weak-perspective approximation, which applies one scale to the cropped hand:

$$\mathbf{t} = \begin{bmatrix} \frac{2(\bar{x} - c_x)}{b s} + t_x, & \frac{2(\bar{y} - c_y)}{b s} + t_y, & \frac{2 f}{b s} \end{bmatrix}^\top \tag{3.1}$$

The superscript $\top$ means transpose, which writes the three listed values as a column vector. Here, $x_1,y_1$ and $x_2,y_2$ are the box's top-left and bottom-right pixel coordinates; $s_{\text{pad}}$ is the padding factor; and $b$ is the padded box width and height. $K_{0,0}$ and $K_{1,1}$ are the horizontal and vertical focal lengths in the camera-intrinsic matrix $K$, and $(c_x,c_y)$ is its principal point, the pixel location where the camera's optical axis meets the image plane. The model outputs scale $s$ and crop-relative translations $t_x,t_y$; $(\bar{x},\bar{y})$ is the box center. The vector $\mathbf{t}$ is the recovered camera-space wrist translation. The optical axis is the camera's forward direction, and the ray through the box center is the line from the camera center through that pixel. The crop-local joints are rotated from the crop coordinate frame into the full camera frame. A recording is accepted only if decoding the cached MANO parameters through the MANO layer reproduces the raw camera-relative joints to within 0.5 mm, which guards against handedness, crop, and coordinate-convention errors.

### 3.4.2 Dataset Summary Statistics

Table 3.1 summarizes the corpus-level frame counts, detection coverage, short-gap interpolation support and visibility stratification across all 301 paired recordings (602 left/right hand tracks) prior to accuracy exclusions.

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

Detection and support percentages use finite GT (ground-truth) hand-frames as their denominator; visibility percentages use detected hand-frames. Visibility is classified using 3D meshes of ARCTIC objects and the opposite hand, with a 1 mm tolerance when comparing camera-to-joint depth. This classification measures external mesh occlusion only, not self-occlusion. Unknown includes out-of-frame or ambiguous/incomplete mesh evidence and must not be interpreted as clear.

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

The nine locally labeled subjects will be partitioned by a seeded permutation (seed 42) into three outer test groups of three. A fold is one round of training, validation, and testing; grouping by subject keeps every recording from one person in the same partition. Each fold will have five training subjects, one validation subject, and three test subjects. Calibration, smoothing parameters and model weights will be fitted independently inside every fold with the same budget, architecture, objectives, seed and stopping rules; all three policies will be frozen before any outer-test score is viewed.

The proposed primary three-fold assessment will use seed 42. Fold-specific smoothing settings and validation selection rules will be retained throughout the assessment.

**Table 3.3** Three-fold subject-grouped assignment

| Fold | Training | Validation | Test |
| --- | --- | --- | --- |
| 1 | s04, s06, s07, s08, s10 | s02 | s01, s05, s09 |
| 2 | s01, s02, s07, s09, s10 | s05 | s04, s06, s08 |
| 3 | s01, s04, s05, s08, s09 | s06 | s02, s07, s10 |

Together the folds cover 301 recordings (231 + 34 + 36 in the deployment split, redistributed across roles). Subjects receive equal weight in the combined results.

> **[INSERT FIGURE 3.3: Fold assignment diagram]** A 9 × 3 grid (subjects × folds) colored train / validation / test, to show that each subject is tested exactly once.

### 3.4.5 Support and Eligibility

The support and eligibility rules of Section 1.4.3 apply: interior gaps of at most ten frames are bridged (linear interpolation estimates translation along a straight line; spherical interpolation estimates a smooth path between rotations), and tracks with fewer than 50 detections are excluded from accuracy scoring but remain in the coverage tables.

## 3.5 Estimator and Model Configuration

WiLoR represents each rotation in axis-angle form: a three-component vector whose direction gives the rotation axis and whose length gives the rotation angle.

**Table 3.4** Frozen estimator configuration

| Property | Setting |
| --- | --- |
| Estimator | WiLoR-mini detector and reconstruction network, official released weights, no fine-tuning |
| Output used | OpenPose-21 camera-relative joints, MANO root and finger rotations (axis-angle), MANO shape (10 coefficients), detection confidence, detector box |
| Detection threshold | 0.15 |
| Box padding | 2.5 × the longer detector box side |
| Precision | float32 |
| Hand selection | Highest-confidence detection per side per frame |

**Structured initializer.** For each hand and recording, one confidence-weighted median MANO shape $\hat{\boldsymbol{\beta}}$ (the estimated vector of shape coefficients) is fixed across all frames. For a temporal sequence $\{\mathbf{y}_t\}_{t=1}^T$ (joint rotations or wrist ray/log-depth) with confidence weights $w_t$ (set to $0$ at interior gap frames), the iteratively reweighted penalized smoother solves the following objective. It balances fidelity to observations against smoothness by penalizing large second differences, or rapid changes in velocity:

$$\min_{\{\mathbf{z}_t\}} \sum_{t=1}^{T} \tilde{w}_t^{(k)} \|\mathbf{z}_t - \mathbf{y}_t\|_2^2 + \lambda \sum_{t=1}^{T-2} \|\mathbf{z}_{t+2} - 2\mathbf{z}_{t+1} + \mathbf{z}_t\|_2^2, \qquad \tilde{w}_t^{(k)} = \frac{w_t}{\sqrt{1 + \left(r_t^{(k-1)} / \delta\right)^2}} \tag{3.2}$$

Here, $t$ indexes frames from 1 to $T$; $\mathbf{y}_t$ is the observed value and $\mathbf{z}_t$ its smoothed estimate. The weight $w_t$ represents detection confidence, while $\tilde{w}_t^{(k)}$ is that confidence adjusted at iteration $k$ to reduce the influence of large residuals. The residual $r_t^{(k-1)}$ is the root-mean-square difference between observation and estimate from the previous iteration; $\delta$ is the robust scale ($0.15$ for rotations, $0.03$ for wrist coordinates), and $\lambda$ controls smoothing strength (defaults before tuning: $10$ for rotations and wrist ray, $50$ for wrist log-depth, across $4$ reweighting iterations). The notation $\|\cdot\|_2$ is the Euclidean norm, or straight-line magnitude. Smoothed rotation matrices are projected back onto $SO(3)$, the set of valid three-dimensional rotation matrices, using singular value decomposition (SVD), a matrix factorization used here to find the nearest valid rotation.

**Learned corrections and output bounds.** Both learned corrections share a compact 4-block residual temporal convolutional network (58,371 parameters) with zero-initialized output weights so that epoch 0 reproduces the structured initializer identically. The proposed output bounds constrain corrections while retaining a useful search range; they are design limits rather than values derived from a physical model or the mean initial error:

* **Orientation bound ($\pm 0.2\text{ rad}$ per axis):** This is approximately $\pm 11.5^\circ$ per component. The correction $\boldsymbol{\delta}_t \in \mathbb{R}^3$ is a three-component rotation vector, with one component for each axis. It updates only the MANO root rotation, which rotates the whole hand around the wrist:

$$R_{\text{root}, t}^{\text{ref}} = R_{\text{root}, t}^{\text{init}} \exp\!\left([\boldsymbol{\delta}_t]_\times\right) \tag{3.3}$$



In Equation (3.3), $R_{\text{root}, t}^{\text{init}}$ is the initializer's root-rotation matrix and $R_{\text{root}, t}^{\text{ref}}$ is the corrected matrix. The exponential maps the rotation vector to a rotation matrix; $[\boldsymbol{\delta}_t]_\times$ is the skew-symmetric matrix representing the cross product with that vector. Since the corrected matrix belongs to $SO(3)$, it is a valid rigid rotation about the wrist, so all intra-hand bone lengths and apertures remain invariant.
* **Wrist bounds ($\pm 0.02$ ray, $\pm 0.05$ log-depth):** Restricts normalized image-ray shifts to $\pm 0.02$ and multiplicative depth scaling ($\exp(\pm 0.05)$) to roughly $\pm 5\%$ per frame.

**Table 3.5** Learned-correction configuration

| Property | Orientation correction | Wrist correction |
| --- | --- | --- |
| Input | 128 features per frame: raw and stabilized wrist-relative joints (60 + 60), raw and stabilized wrist ray and log-depth (3 + 3), confidence, availability | same |
| Architecture | Linear 128 → 64; four residual blocks (Conv1D kernel 3, dilations 1, 2, 4, 8; LayerNorm; GELU); linear 64 → 3, zero-initialized | same |
| Parameters | 58,371 | 58,371 |
| Receptive field | 31 frames (±15 frames, about 1.03 s at 30 Hz) | same |
| Output | Root rotation-vector correction, tanh-bounded to ±0.2 rad per component, applied via Eq. (3.3) | Correction to wrist ray (±0.02) and log-depth (±0.05), then segment-mean anchoring |
| Training windows | 31 supervised central frames with 15 context frames each side; stride 5 | same |
| Supervision | Wrist-relative joint error (scale 0.03) plus first and second differences (weight 0.5 each, scale 0.003) | Mean-centered wrist trajectory error (scale 0.005) plus first and second differences (weight 0.5 each, scale 0.005) |
| Regularisation | Bounded-output term, coefficient 0.02/17 | same |
| Optimiser | AdamW, lr 3e-4, weight decay 1e-4, batch 32, gradient clip 1 | same, with ReduceLROnPlateau (factor 0.5, patience 5, minimum 1e-6) |
| Stopping | 15 epochs without an eligible improvement, maximum 100 | same |
| Seed | 42 | 42 |

In Table 3.5, Conv1D applies learned filters across adjacent frames; dilation spaces out the frames sampled by a filter so it can use wider context. A residual block adds its input to the transformed signal, helping preserve the original estimate. LayerNorm (layer normalization) rescales intermediate values, and GELU (Gaussian error linear unit) is the nonlinear function applied between layers. The tanh function maps outputs to a bounded range, which enforces the correction limits. Zero-initialized output weights make the initial network predict no correction. An epoch is one pass through the training examples. AdamW is the algorithm used to update model weights during training; its learning rate controls the update size, weight decay discourages unnecessarily large weights, batch size is the number of training examples processed together, and gradient clipping limits unusually large updates. ReduceLROnPlateau lowers the learning rate when validation performance stops improving.

No model other than the two small correction networks is trained. WiLoR-mini is used strictly as released.

## 3.6 Methods Compared

**Table 3.6** Methods in the study

| Method | Description | Role |
| --- | --- | --- |
| raw | WiLoR-mini output on detected frames only | Reference for estimator error |
| linear | Linear gap filling, no smoothing | Reference for tuning guards |
| savgol | Linear fill plus Savitzky-Golay (window 5 to 31, order 2 to 4), tuned | Classical baseline |
| one_euro | Linear fill plus One Euro filter (cutoff 0.3 to 30 Hz, speed coefficient 0 to 20), tuned | Classical baseline |
| structured_init | Structured MANO initializer | Reference for paired comparisons and input to learned stages |
| const_rot_control | Structured initializer plus a constant proper rotation about the wrist fitted on training recordings (six trainable scalars) | Control for persistent orientation bias |
| depth-offset control | Structured wrist plus a per-side constant log-depth offset fitted on training recordings, preserving the camera ray | Control for a fixed subject-independent depth bias |
| orientation_refined | Initialiser plus learned root-rotation correction | Component (RQ2) |
| wrist_refined | Initialiser plus learned wrist correction | Component (RQ3) |
| refined | Assembly: orientation-refined pose with wrist-refined trajectory | Complete method |


## 3.7 Experimental Design

### 3.7.1 RQ1: Baselines and Structured Initialiser

*Independent variables:* method (raw, linear, savgol, one_euro, structured_init); subject. *Dependent variables:* the metrics of Section 3.8.

*Tuning protocol.* Each smoothing family is tuned on the validation subject with 20 Optuna TPE trials (seed 42). Savitzky-Golay searches odd windows 5 to 31 and orders 2 to 4. One Euro searches cutoff 0.3 to 30 Hz (log scale) and speed coefficient 0 to 20. The structured initializer searches each of its three smoothing strengths over {0, 0.1, 1, 10, 100}. Every family minimizes the same normalized score relative to linear interpolation on detected frames. Optuna's TPE sampler (tree-structured Parzen estimator) proposes new parameter settings based on the results of earlier trials:

$$S_{\text{tune}} = 0.25\,\tilde{E}_{\text{pose}} + 0.15\,\tilde{E}_{\text{ap}} + 0.10\,\tilde{E}_{\text{acc,pose}} + 0.25\,\tilde{E}_{\text{vel,wrist}} + 0.25\,\tilde{E}_{\text{acc,wrist}} \tag{3.4}$$

In Equation (3.4), $E_{\text{pose}}$ is joint-pose error, $E_{\text{ap}}$ is aperture error, $E_{\text{acc,pose}}$ is pose-acceleration error, and $E_{\text{vel,wrist}}$ and $E_{\text{acc,wrist}}$ are wrist-velocity and wrist-acceleration errors. A tilde marks each error normalized by its corresponding linear-interpolation baseline. The coefficients are the weights assigned to the five normalized measures. Candidates are feasible only if pose, wrist, and depth errors stay within 110% of linear interpolation, bone-length error within linear + 0.5 mm, and aperture error within linear + 0.1 mm. If no candidate is feasible, tuning fails rather than deploying a setting that violates the guards.

### 3.7.2 RQ2: Whole-Hand Orientation Correction

*Independent variables:* method (structured_init, const_rot_control, orientation_refined). *Dependent variables:* wrist-relative joint error, direct MANO root-orientation geodesic error, palm-frame fingertip error, aperture error and bone-length error.

The correction acts only on the MANO root rotation of the initializer, retaining finger rotations, shape, and wrist translation. Training minimizes the scale-normalized wrist-relative joint error ($\sigma_p = 0.03\text{ m}$) plus first- and second-difference temporal errors ($\sigma_d = 0.003\text{ m}$, weight $0.5$ each) and a bounded-output penalty on the raw network logits $\mathbf{u}_t$, the network's values before they are mapped to bounded corrections. In Equation (3.5), $\hat{\mathbf{J}}_t^{\text{rel}}$ denotes the predicted wrist-relative joint coordinates at frame $t$, and $\mathbf{J}_t^{\text{rel}}$ denotes the ground-truth coordinates. The hat marks a prediction; “relative” means each pose has had its own wrist position subtracted. $V$ is the set of valid frames, $|V|$ is the number of those frames, and $V_m$ is the set of valid frame sequences for the $m$th finite difference. The operator $\Delta^m$ computes the finite difference of order $m$: the first difference measures change, and the second measures change in change. The $L_1$ norm, written $\|\cdot\|_1$, sums absolute coordinate errors. The scales $\sigma_p$ and $\sigma_d$ put position and temporal errors on defined reference scales.

$$\mathcal{L}_{\text{ori}} = \frac{1}{|V|} \sum_{t \in V} \frac{\|\hat{\mathbf{J}}_t^{\text{rel}} - \mathbf{J}_t^{\text{rel}}\|_1}{\sigma_p} + 0.5 \sum_{m \in \{1, 2\}} \frac{1}{|V_m|} \sum_{t \in V_m} \frac{\|\Delta^m \hat{\mathbf{J}}_t^{\text{rel}} - \Delta^m \mathbf{J}_t^{\text{rel}}\|_1}{\sigma_d} + \frac{0.02}{17} \frac{1}{|V|} \sum_{t \in V} \|\mathbf{u}_t\|_2^2 \tag{3.5}$$

where $V$ and $V_m$ denote valid ground-truth frames and valid finite-difference stencils of order $m$. Because a proper rotation about the wrist preserves all intra-hand distances, aperture and palm-frame fingertip errors must equal the initializer's within numerical precision. This is checked, not assumed.

*Checkpoint selection.* The eligible checkpoint minimizing $\frac{2}{3}\tilde{E}_{\text{pose}} + \frac{1}{3}\tilde{E}_{\text{acc,pose}}$ is chosen, with the initializer (epoch 0) evaluated on identical detected validation frames as the reference. Eligibility requires joint error within 110% of the initializer, bone-length error within initializer + 0.5 mm, and aperture error within initializer + 0.1 mm.

*Acceptance criterion.* The learned correction must reduce joint error below both the initializer and the training-fitted constant-rotation control, while leaving aperture and palm-frame fingertip errors unchanged.

### 3.7.3 RQ3: Wrist-Movement Correction

*Independent variables:* method (structured_init, wrist_refined, refined). *Dependent variables:* wrist position, depth, velocity and acceleration errors; displacement errors over 1, 3 and 10 frames; speed ratios; slow-motion speed; wrist lag.

The correction is supervised on trajectory shape after subtracting each training window's mean prediction-to-ground-truth error. In Equation (3.6), $\hat{\mathbf{p}}_t$ is the predicted wrist position and $\mathbf{p}_t$ its ground-truth position; the overbar is the average prediction error across valid frames $V$. The scale $\sigma_w$ normalizes wrist-position errors, and $\mathbf{u}_t$ again denotes the network's unbounded output. The loss therefore emphasizes changes in the wrist path rather than a constant offset.

$$\mathcal{L}_{\text{wrist}} = \frac{1}{|V|} \sum_{t \in V} \frac{\|(\hat{\mathbf{p}}_t - \mathbf{p}_t) - \overline{(\hat{\mathbf{p}} - \mathbf{p})}_V\|_1}{\sigma_w} + 0.5 \sum_{m \in \{1, 2\}} \frac{1}{|V_m|} \sum_{t \in V_m} \frac{\|\Delta^m \hat{\mathbf{p}}_t - \Delta^m \mathbf{p}_t\|_1}{\sigma_w} + \frac{0.02}{17} \frac{1}{|V|} \sum_{t \in V} \|\mathbf{u}_t\|_2^2 \tag{3.6}$$

with $\sigma_w = 0.005\text{ m}$. Subtracting the window mean prevents the training objective from fitting a subject-specific constant depth offset. At inference, the mean predicted correction over each supported segment $[a, b)$ will be subtracted so that average segment placement remains that of the initializer without ground truth. In Equation (3.7), $a$ is the first frame in the segment and $b$ is the first frame after it; $\tau$ indexes each frame from $a$ through $b-1$. The value $\hat{\mathbf{p}}_t$ is the corrected wrist position before anchoring, and $\mathbf{p}_t^{\text{init}}$ is the initializer's wrist position. The anchored position subtracts the segment's average correction:

$$\hat{\mathbf{p}}_t^{\text{anchored}} = \hat{\mathbf{p}}_t - \frac{1}{b - a} \sum_{\tau = a}^{b - 1} \left(\hat{\mathbf{p}}_\tau - \mathbf{p}_\tau^{\text{init}}\right) \tag{3.7}$$

This whole-segment anchoring uses the full segment, including later frames, so the method is offline.

*Checkpoint selection.* The eligible checkpoint minimizing equal-weighted normalized wrist velocity and acceleration errors is chosen. Eligibility requires wrist position error within the initializer + 0.5 mm, speed-ratio deviation from one within the initializer's deviation + 0.05, and the joint, bone and aperture limits above.

*Assembly.* The selected wrist-relative pose is combined with the selected wrist trajectory, so that translation preserves the selected relative geometry. Orientation-only and wrist-only outputs will be reported as component comparisons.

*Acceptance criterion.* Velocity and acceleration errors must fall without the speed ratio moving further from one beyond tolerance, and without worsening wrist placement beyond tolerance. Initialiser fallback is a valid, recorded outcome.

### 3.7.4 RQ4: Subject-Grouped Robustness

*Independent variables:* fold; method. *Dependent variables:* all metrics, aggregated within subject and then equally over the nine subjects.

The full procedure of Sections 3.7.1 to 3.7.3 (constant-rotation fit, 20-trial tuning per family, training of both corrections, guarded selection and policy freezing) will be repeated independently in each fold (Table 3.3). All policies will be frozen before outer-test scoring. Paired differences against the structured initializer will be bootstrapped over subjects. The results chapter will report, per subject and fold, which checkpoints were selected and where initializer fallback occurred.

## 3.8 Evaluation Metrics Summary

A geodesic rotation error is the smallest angle needed to rotate one orientation into the other. In the formula in Table 3.7, $R_{\text{GT}}$ is the ground-truth rotation matrix, $R_{\text{pred}}$ is the predicted rotation matrix, $\operatorname{tr}$ is the sum of the diagonal entries, and $\arccos$ is the inverse cosine; together they give angle $\theta$. The superscript $\top$ means matrix transpose. MAE means mean absolute error, the average size of the absolute differences. The metrics below also measure position, shape, motion, and data coverage.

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
| Preservation | Wrist lag (frames over ±5) | Offset minimizing velocity mismatch; positive means the prediction trails ground truth |
| Coverage | Valid outputs over finite ground-truth frames | Reported before accuracy exclusions |
| Visibility | Clear and occluded strata | Detected frames where every non-wrist joint is known to be externally visible and in frame (clear), or at least one non-wrist joint has a known external occluder (occluded). Unknown and ambiguous frames are excluded from both |
| Inference | Recording-paired and subject-paired bootstrap | 2,000 draws, seed 42, percentile 95% interval of mean differences against the initializer |

Aggregation follows Section 1.4.4. Intervals describe variation among the evaluated recordings or subjects. They do not establish generalization to a population.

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

Unsupported values are NaN, and consumers must use the validity masks and preserve timestamp gaps. Camera-space output includes egocentric camera movement. Absolute depth may retain bias, so the archive will preserve both camera-space joints and wrist-relative joints for inspection.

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

Every reported figure will state the dataset split, number of recordings or subjects, aggregation unit, and any threshold or hyperparameter choice. Evaluation will be deterministic given fixed weights, and training will use fixed seeds. Before test scoring, a policy file will freeze tuned settings, selected checkpoints, training and validation recording identifiers, the split manifest, and SHA-256 hashes of model files, selection files, source modules and parameter files. Full-provenance verification will check this manifest during protocol audits; runtime inference, refinement and evaluation will verify frozen weights and matching tuned parameters by content so deployed bundles can execute independently of the original training split. For the subject-grouped assessment, a protocol file will record fold assignments, budgets, source hashes and paired-data hashes, and each fold will be frozen before outer-test scoring. Search records and training histories will be retained for empirically chosen parameters such as smoothing strengths and checkpoint epochs.

## 3.12 Ethical and Data-Use Considerations

The study will use ARCTIC and the MANO model under their respective terms for pose evaluation. No data or MANO assets will be redistributed, and no new human-subject data will be collected. The dataset recordings show people performing manipulation tasks. In the demonstration, user footage is processed locally; results on arbitrary footage carry no accuracy claim without an independent reference.

## 3.13 Chapter Summary and Evaluation

The proposed methodology will pair every pose-refinement method on the same ARCTIC recordings, separate subjects across folds, and evaluate pose, geometry and wrist motion with measures that expose movement suppression. Coordinate conversion, tuning and selection will be frozen before test evaluation.

# Chapter 4

# Implementation and Testing

This chapter summarizes the implementation and reports the evidence for each research question. It gives only the implementation detail needed to understand the pipeline, reproducibility checks and measured results.

## 4.1 Implementation Overview

The `hand_motion` package provides the data pipeline, refinement methods, evaluation tools, command-line interface and trajectory export. A Streamlit application demonstrates dataset and user-footage workflows. The main implementation areas are data preparation, structured and learned refinement, evaluation, and export. The full source tree and commands are documented in the repository guide.

Two sensitivity analyses were added beyond the primary protocol in Chapter 3. Both learned stages were repeated with seeds 43 and 44 on the same frozen folds, with smoothing settings and validation selection rules unchanged, to assess sensitivity to network initialization and data-window ordering (Appendix C). A separate run tightened the wrist-guard tolerance from 0.05 to 0.02; its results and fold policies are reported in Section 4.9.4.

## 4.2 Data Pipeline

### 4.2.1 Extraction and Caching

WiLoR-mini is loaded lazily and run per frame on the resized ego frames. Frames are read ahead by a small thread pool so that the GPU is not starved. For each frame the detector returns boxes, confidence and handedness; a slim record keeps only what downstream code needs (box, confidence, handedness, crop-local 3D keypoints, weak-perspective camera, MANO global orientation, finger pose and shape). Detections are cached per recording, keyed by detection threshold and precision, so that later builds, tuning and training never re-run the network (`--cache-only`). Per frame and per side, the highest-confidence detection is selected.

### 4.2.2 Coordinate Conversion, Pairing and MANO Round-Trip Guard

The crop-local prediction is converted to the real camera using Eq. (3.1) to restore full-image translation and rotating crop-local joints by the rotation taking the optical axis to the ray through the box center. Ground truth is reconstructed from ARCTIC's MANO parameters through the MANO layer, moved to the camera with the stored extrinsics, and reordered to OpenPose-21. Frames are paired by `frame_index − ioi_offset`, and both index arrays are stored in each recording file along with metadata and a pipeline hash. A recording is regarded as complete only if its stored hash, schema version and split label match the current configuration, so a changed setting cannot silently reuse stale pairs.

Before any MANO-based processing, the cached MANO parameters are decoded through the MANO layer and compared with the raw camera-relative joints. Any recording whose maximum absolute discrepancy exceeds 0.5 mm raises a `ValueError` and is rejected, which guards against handedness, crop-rotation and coordinate-convention errors.

## 4.3 Baselines and Structured Initialisation

**Baselines.** Linear gap filling interpolates joints across interior gaps of at most ten frames. Savitzky-Golay is applied with `scipy.signal.savgol_filter` over each supported segment. The One Euro filter follows the filtered-derivative formulation, with the derivative smoothed at a fixed 1 Hz cutoff and the main cutoff adapting to speed. Output at unsupported frames is NaN.

**Structured initializer.** For each hand and recording:

1. One confidence-weighted median MANO shape is computed and used for all frames, so bone lengths cannot fluctuate.
2. Root and finger rotations, with the crop correction folded into the root, are interpolated across gaps by spherical interpolation and then smoothed per joint by an iteratively reweighted penalized smoother (Eq. 3.2), and projected back to proper rotations by SVD.
3. The wrist is converted to normalized ray (x/z, y/z) and log-depth, smoothed independently (depth with a stronger penalty), and reconstructed to camera-space translation.

The implementation uses an iteratively reweighted second-difference penalty with confidence weights; the equation above defines the smoother, while the repository contains its implementation.

Interior gap frames have zero data weight and are therefore filled by the second-difference penalty, while the supported-segment logic ensures that leading, trailing and longer gaps are never filled. Rotations are decoded through the MANO layer to obtain joints, to which the smoothed wrist is added.

## 4.4 Learned Corrections

### 4.4.1 Features and Network

For each frame the network receives 128 features: raw and stabilized wrist-relative joints (20 non-wrist joints each, scaled by 10, with left-hand x mirrored), raw and stabilized wrist ray and log-depth, confidence (zero where undetected), and an availability flag. The same small residual TCN is used for both corrections:

The network is a residual temporal convolutional model with a zero-initialized three-output head. Its receptive field and correction constraints are specified above; the implementation is maintained in the source repository.

Symmetric padding with dilations 1, 2, 4 and 8 gives a 31-frame receptive field (±15 frames), so the network uses 15 future frames. The zero-initialized head makes the untrained network output exactly zero correction, so epoch 0 reproduces the initializer, which is what allows the initializer to be an eligible checkpoint.

### 4.4.2 Orientation Correction

The three outputs are scaled by a rotation limit (0.2 rad) and applied as a rotation-vector correction through a numerically stable SO(3) exponential (using `sinc` forms so that gradients are finite at zero). Following Eq. (3.3), the correction is composed with the initializer's root rotation only; finger rotations, shape and wrist translation are retained.

Because the correction is a proper rotation about the wrist, all intra-hand distances are preserved. The joints are produced by a compact differentiable MANO decoder that computes the 16 joints and the five fingertip vertices without skinning all 778 vertices, and an automated equivalence test compares it with the MANO layer. Training minimizes Eq. (3.5).

### 4.4.3 Wrist Correction

The three outputs, scaled by (0.02, 0.02, 0.05), are added to the stabilized wrist's ray and log-depth, and the result is converted back to camera-space translation. Training minimizes the mean-centered trajectory loss in Eq. (3.6). At inference, the mean correction over each supported segment is subtracted via Eq. (3.7), preserving the initializer's average segment placement without ground truth.

### 4.4.4 Assembly

The final trajectory combines the orientation-refined, wrist-relative pose with the wrist-refined translation ($\hat{\mathbf{J}}_t^{\text{final}} = \hat{\mathbf{J}}_t^{\text{ori, rel}} + \hat{\mathbf{p}}_t^{\text{wrist}}$). Before inference, each checkpoint is checked against the motion configuration and the hash of the MANO asset it was trained with, and a mismatch is an error.

## 4.5 Tuning, Training and Policy Freezing

**Tuning.** Each smoothing family is tuned on the validation subject with Optuna (TPE sampler, seed 42, SQLite storage, 20 trials) under Eq. (3.4). The first trial is enqueued at a near-identity setting, so the reference configuration is always evaluated. If no trial satisfies the guards, tuning raises an error and nothing is deployed. Search manifests are compared on resume, so a changed objective cannot extend an old study.

**Training.** Each correction is trained separately on windows drawn from supported segments of training tracks with at least 50 detections. At each epoch the model is scored on the validation tracks, with the initializer (epoch 0) evaluated first as the reference. A checkpoint is saved only if it satisfies all validation guard limits (Section 3.7.2 and Section 3.7.3) and improves the best selection score. Training stops after 15 epochs without such an improvement, or at 100 epochs. The checkpoint, selection record and history are written atomically.

**Policy freezing.** After both stages are trained, a policy file records stage selections, training and validation recordings, the test subject, the inference convention, and SHA-256 hashes of tuned parameter files, the split manifest, method source modules, and both stages' weights and selection records. Full policy verification recomputes every manifest hash for provenance audits, while runtime inference, refinement and evaluation verify the frozen weights and matching tuned parameters by content. The training routine refuses overlapping training and validation subjects or inclusion of the test subject, and refuses to reuse a completed stage whose settings differ. Exact CLI commands to reproduce the deployment run and three-fold study are documented in Appendix A.

## 4.6 Evaluation Implementation

All methods are scored on the same frames: detected frames common to all non-raw methods, with separate "gap" and "common" subsets for interpolated frames, and a coverage table computed before accuracy exclusions. The evaluator, validation loop, and demonstration share one metric function, so each metric is computed consistently. Palm-frame fingertip error uses independently constructed orthonormal bases for prediction and ground truth, removing whole-hand rotation without fitting one hand to the other.

Wrist lag is the offset over ±5 frames that minimizes the mean squared difference between predicted and ground-truth wrist velocity; positive values indicate that the prediction trails ground truth. Derivative metrics require uninterrupted valid stencils, so gaps do not produce spurious spikes. Aggregation follows hand → recording → subject. The paired bootstrap draws 2,000 resamples (seed 42) across recordings (deployment run) or subjects (three-fold study) to form percentile 95% confidence intervals. The report generator renders the saved tables as HTML and figures, with the evaluation configuration, cohort, checkpoint paths, and scope statements alongside the results.

## 4.7 Trajectory Export and Demonstration Application

For visual inspection, the demonstration computes two additional intermediates: fixed hand shape, and fixed shape with rotation smoothing. These are not part of the saved quantitative study.

The export command writes per-recording trajectory archives with camera-space joints, wrist and MANO parameters, support masks and unit/frame metadata. The Streamlit prototype provides a workflow for selecting an ARCTIC recording or user-supplied clip, processing it with the available refinement stages, inspecting the resulting hand motion in projected video and 3D views, and exporting the trajectories. Guided camera calibration is available for user-supplied footage. Section 4.10 describes the demonstration interface and its outputs in more detail. New-footage results have no accuracy claim without an independent reference.


## 4.8 Implementation Checks

Automated tests cover coordinate and handedness conventions, MANO round trips, bounded gap support, geometry preservation, ground-truth-free inference, validation guards and evidence handling in the demo. Runtime checks reject split leakage, stale or mismatched policies, invalid MANO round trips and tuning runs with no feasible candidate. These checks support implementation claims; the numerical findings are supported by the saved evaluation artefacts, not by tests alone.

## 4.9 Results and Evaluation

All results below are taken from the saved deployment-run (`work/study/eval_test/`) and three-fold (`work/cross_subject/`) evaluation artefacts. In comparative tables, bold marks the best value within each metric: lower errors, speed ratios closest to one, and wrist lag closest to zero. Paired ties are bolded on both sides. Interpret subject-level results in light of the development exposure described in Section 1.3.

### 4.9.1 Held-Out Subject (Deployment Run, s06, 36 recordings)

**Table 4.1** Structured initializer against the complete method on s06 (recording macro average, detected frames)

| Measure | Structured initializer | Complete refinement | Change |
| --- | --- | --- | --- |
| Wrist-relative joint error (mm) | 17.990 | **11.918** | −6.072 (−33.8%) |
| Palm-frame fingertip error (mm) | **17.278** | **17.278** | 0 |
| Aperture error (mm) | **9.172** | **9.172** | 0 |
| Wrist position error (mm) | 37.276 | **36.406** | −0.870 (−2.3%) |
| Wrist velocity error (mm/s) | 82.432 | **73.611** | −8.821 (−10.7%) |
| Wrist acceleration error (mm/s²) | 1297.510 | **1259.417** | −38.093 (−2.9%) |
| Root-orientation geodesic error (degrees) | 10.465 | **7.831** | −2.634 (−25.2%) |
| Wrist speed relative to ground truth | **0.940** | 0.882 | −0.058 |

The orientation correction was selected at epoch 1 (training ran 16 epochs) and the wrist correction at epoch 5 (20 epochs), and the policy was frozen before the 36 s06 recordings were evaluated. The signed wrist depth bias is −24.21 mm. Root orientation is measured directly via the SO(3) geodesic angle in Table 3.7 between the predicted MANO root matrix and ARCTIC’s ground-truth root matrix after conversion to a common camera frame (ARCTIC’s camera rotation is used only for scoring, never supplied to the model). The fixed-rotation control scores 10.471° on this metric: despite its strong joint-error gain, it does not reduce this direct angle error (paired 95% interval for the change: −0.58° to +0.63°). The learned correction reduces the angle by 2.634° (paired 95% interval: −3.03° to −2.20° across the 36 recordings).

**Table 4.2** Method ladder on s06, detected frames common to the methods

**4.2a Pose and geometry**

| Method | Joint error (mm) | Palm fingertips (mm) | Aperture (mm) |
| --- | --- | --- | --- |
| Raw WiLoR | 18.179 | 17.560 | 9.299 |
| Linear gap filling | 18.179 | 17.560 | 9.299 |
| Savitzky-Golay (tuned) | 18.193 | 17.511 | 9.388 |
| One Euro (tuned) | 18.477 | 17.577 | 9.505 |
| Structured initializer | 17.990 | **17.278** | **9.172** |
| Fixed-rotation control | 13.979 | **17.278** | **9.172** |
| Orientation correction | **11.918** | **17.278** | **9.172** |
| Wrist correction | 17.990 | **17.278** | **9.172** |
| Complete refinement | **11.918** | **17.278** | **9.172** |

**4.2b Wrist movement**

| Method | Wrist position (mm) | Wrist velocity (mm/s) | Wrist acceleration (mm/s²) | Speed ratio | Wrist lag (frames) |
| --- | --- | --- | --- | --- | --- |
| Raw WiLoR | 38.285 | 208.807 | 9046.661 | 1.469 | 0.097 |
| Linear gap filling | 38.285 | 208.807 | 9046.661 | 1.469 | 0.097 |
| Savitzky-Golay (tuned) | 37.981 | 102.678 | 1849.628 | **1.012** | **0.056** |
| One Euro (tuned) | 39.333 | 132.420 | 3438.429 | 1.067 | 1.056 |
| Structured initializer | 37.276 | 82.432 | 1297.510 | 0.940 | 0.069 |
| Fixed-rotation control | 37.276 | 82.432 | 1297.510 | 0.940 | 0.069 |
| Orientation correction | 37.276 | 82.432 | 1297.510 | 0.940 | 0.069 |
| Wrist correction | **36.406** | **73.611** | **1259.417** | 0.882 | 0.083 |
| Complete refinement | **36.406** | **73.611** | **1259.417** | 0.882 | 0.083 |

Raw and linear gap filling match on this detected-frame subset because interpolation only changes missing-frame values. Pose-velocity lag is −0.014 frames for the initializer and complete refinement. A training-fitted depth-offset control worsened s06 wrist placement; its fit and scores are retained in Appendix C.

**Figure 4.5** 2D and camera-space 3D hand-pose comparison for s06 microwave-grasp frame 460.

![Zoomed 2D and 3D overlays for raw, initialized, refined, and ground-truth poses at frame 460.](docs/report_figures/qualitative_comparison.png)

Frame 460 was selected across s06 recordings from high-scoring structural candidates where refinement reduced projected, wrist-relative, and absolute camera-space joint errors; it had the largest absolute camera-space reduction. Screening required both hands to be detected and labeled externally visible, at least 18 of 21 joints per hand within a 12-pixel image margin, minimum hand-size and inter-hand separation, and a grasp-like thumb–index configuration. Mean camera-space error across 21 joints per hand is 58.2 mm for raw WiLoR and 34.5 mm after complete refinement; wrist-relative error is 16.5 mm and 10.7 mm, respectively. Mean 2D reprojection error across the 20 non-wrist joints per hand is 8.8 pixels and 7.6 pixels, respectively. Solid colored traces show predictions; outlined white markers and dotted traces show ground truth. Thin red segments connect raw and refined joints to ground truth in the 3D panels. A shared 3D scale makes wrist translation and hand orientation differences comparable across methods.

**Figure 4.6** s06 method ladder for pose, wrist-accuracy, and movement-preservation metrics.

![s06 method ladder across pose, wrist accuracy and motion preservation metrics.](docs/report_figures/method_ladder.png)

The speed-ratio panel marks 1 as a match to ground truth, and the lag panel marks zero offset.

**Figure 4.7** Wrist-speed comparison for s06 capsule-machine grasp.

![Mean wrist-speed traces and initializer/refinement speed ratios for both hands in s06 capsule-machine grasp.](docs/report_figures/wrist_speed.png)

The traces average both hands over intervals valid for ground truth, the initializer, and complete refinement. The lower panel shows each method's centered nine-frame median speed ratio to ground truth when mean ground-truth speed is at least 0.02 m/s. This recording's bilateral ratios (initializer 0.943; complete refinement 0.881) closely match the s06 averages (0.940; 0.882). The comparison shows refinement reducing some initializer overshoots while lowering average speed further below ground truth.

### 4.9.2 What the Control Shows (RQ1, RQ2)

The constant-rotation control lowers s06 wrist-relative joint error from 17.990 to 13.979 mm; the learned correction reaches 11.918 mm. However, the direct root-angle metric separates these effects: the fixed control is essentially unchanged from the initializer (10.471° versus 10.465°), whereas the learned correction reaches 7.831°. The learned stage therefore improves direct root-angle error on s06 beyond what the fitted control achieves. This comparison does not isolate whether temporal context is responsible for that gain; the control is a training-fitted diagnostic and may capture persistent dataset or convention differences, so it is not a correction proposed for new footage. The learned joint-error gain also holds against the control for all nine subjects in the outer folds. Its best checkpoint was selected early, so these findings support a compact, guarded correction rather than a claim that the network learned a large general-purpose pose correction.

Aperture and palm-frame fingertip errors are identical to the initializer's, as the design predicts for a rigid whole-hand rotation. This confirms the geometric-integrity constraint and also shows its limit: the method does not improve finger articulation, so the remaining aperture (9.2 mm) and palm-frame fingertip (17.3 mm) errors are those of the initializer.

### 4.9.3 Three-Fold Subject-Grouped Robustness (RQ4)

Three independently tuned and trained pipelines tested all nine locally labeled subjects once (301 recordings).

**Table 4.3** Fold-level results

| Fold and test subjects | Joint error, initializer → refined (mm) | Wrist velocity error, initializer → refined (mm/s) | Wrist selection |
| --- | --- | --- | --- |
| 1: s01, s05, s09 | 19.60 → **14.91** | 82.00 → **67.54** | Trained correction |
| 2: s04, s06, s08 | 20.11 → **14.49** | 74.66 → **63.85** | Trained correction |
| 3: s02, s07, s10 | 20.28 → **12.88** | **68.82** → **68.82** | Initialiser (fallback) |

In fold 3, every trained wrist checkpoint failed the validation speed-ratio guard. With an initializer ratio of 0.9403 and a 0.05 tolerance, the allowed range was 0.8903–1.1097; trained checkpoints ranged from 0.8799 to 0.8885. The selector therefore retained the zero-correction initializer, leaving test wrist velocity unchanged at 68.82 mm/s.

**Table 4.4** Nine-subject method comparison, equal-subject averages (n=9)

| Method | Joint error (mm) | Pose velocity error (mm/s) | Pose acceleration error (mm/s²) | Wrist velocity error (mm/s) | Wrist acceleration error (mm/s²) | Wrist speed ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Raw WiLoR | 20.208 | 116.504 | 5084.460 | 197.783 | 8639.892 | 1.671 |
| Savitzky-Golay | 20.036 | 64.789 | 1414.392 | 95.330 | 1626.827 | 1.152 |
| One Euro | 20.274 | 76.671 | 2331.260 | 125.690 | 3681.753 | 1.261 |
| Structured stabilizer | 19.995 | 55.681 | 1138.044 | 75.159 | 1079.206 | 1.080 |
| Complete refinement | **14.093** | **49.786** | **1095.923** | **66.736** | **1070.747** | **1.038** |

Against raw WiLoR, the structured stabilizer reduces pose acceleration error by 3,946 mm/s² (paired subject-bootstrap 95% interval −4,195 to −3,668) and wrist velocity error by 123 mm/s (−129 to −116), with both intervals based on nine subjects. Savitzky-Golay also reduces acceleration error substantially, while One Euro is less effective on these data. The complete refinement further reduces joint error from 20.208 to 14.093 mm and improves it for all nine subjects; its additional wrist-acceleration reduction over the stabilizer is small.

The separate orientation result is a reduction in subject-macro root-angle error from 12.450° to 9.530° (−23.5%). Aperture (9.128 mm) and palm-frame fingertip error (18.068 mm) are unchanged, as expected for a root-only rigid rotation.

**Figure 4.8** Wrist-relative joint error for the initializer and complete refinement across nine held-out subjects.

![Wrist-relative joint error by held-out subject for the initializer and complete method.](docs/report_figures/subject_joint_error.png)

**Figure 4.9** Subject-paired changes in error metrics with 95% bootstrap intervals.

![Subject-paired changes in error metrics with 95% bootstrap intervals.](docs/report_figures/subject_paired_intervals.png)

Negative differences in Figure 4.9 indicate lower errors after refinement. Joint error improves for all nine subjects, including against the training-fitted fixed-rotation control. Wrist position and velocity improve for six subjects. In the third fold, every seed-42 wrist candidate failed the validation guards, so the initializer was retained for its three subjects. Wrist acceleration improves for four subjects, worsens slightly for two and is unchanged for three. The subject-bootstrap interval for the overall acceleration difference is about −16.72 to −1.21 mm/s² (mean −8.46), which excludes zero but is small relative to the initializer's 1079 mm/s². The mean absolute deviation of subject wrist-speed ratios from one decreases from 0.093 to 0.069.

Training variability was checked by retraining both networks with two further seeds (43 and 44) on the same folds (Table C.4). Joint-error variation across the three seeds is small (SD 0.021 mm). Wrist velocity varies more (SD 2.69 mm/s), while wrist-position, acceleration and speed-ratio estimates are comparatively stable.

### 4.9.4 Movement Preservation

Movement suppression is a subject-dependent limitation. On the deployment run, the wrist speed ratio moved from 0.940 to 0.882, so the refined wrist moves at about 88% of ground-truth speed. In the three-fold results subject s06 again shows suppression, with refined speed at about 89% of ground truth, although across all nine subjects the ratio's average distance from one fell from 0.093 to 0.069. Because most subjects have a speed ratio above one, the refinement moves wrist speed toward ground truth on average; refined speed falls below ground truth on s06 (0.89) and is marginally below it on s04 (0.99) and s09 (0.98). The wrist guard allowed the speed-ratio deviation to grow by at most 0.05 on the validation subject, but on s06 the deviation grew by about 0.058 (0.060 to 0.118). In the stricter 0.02-tolerance run, s06's ratio remained 0.893 (deviation 0.107); the selected epochs were 9, 7 and 9 in folds 1-3. The per-subject results and fold policies are retained in `work/report_additions/strict_guard/summary.csv` and `work/report_additions/strict_guard/fold_*/policy.json`. Guards evaluated on one validation subject do not guarantee movement preservation on a new subject. Because lower velocity and acceleration errors can reflect attenuation as well as accuracy, these gains should be read together with the speed ratios.

### 4.9.5 Refinement Runtime

Refinement-only timing was measured on the workstation described in Section 3.10, using one 24.7-second s06 recording (741 frames at 30 Hz) and reporting the median of repeated warm runs. WiLoR inference, image decoding and video I/O are excluded. The structured initializer runs on the CPU, and the learned corrections run on the Quadro P2000.

**Table 4.5** Refinement runtime for one 24.7 s recording

For runtime, lower time and seconds per video-second and higher frame rate indicate faster execution.

| Method | Where it runs | Median time (s) | Seconds per video-second | Frames per second |
| --- | --- | --- | --- | --- |
| Structured initializer | CPU | **0.450** | **0.0182** | **1,646** |
| Orientation correction (initializer + network) | CPU and GPU | 0.616 | 0.0249 | 1,203 |
| Wrist correction (initializer + network) | CPU and GPU | 0.452 | 0.0183 | 1,640 |
| Complete refinement | CPU and GPU | 0.641 | 0.0260 | 1,156 |

Complete refinement takes 0.026 seconds per second of video, about 38 times faster than real time. About 70% of that time (0.450 of 0.641 s) is the CPU-based structured initializer. The orientation stage adds about 0.17 s, probably because it also decodes joints through the compact MANO decoder, while the wrist stage adds a negligible amount (within timing noise). The two networks have 58,371 parameters each, so the GPU offers little advantage at this size. These are batch-throughput figures for an offline method: because the networks use 15 future frames and the initializer smooths whole segments, they do not indicate latency in a live loop.

### 4.9.6 Occlusion-Stratified Performance

All 301 cached evaluation recordings contain mesh-based object and contralateral-hand occlusion labels; the evaluator reuses these arrays without rerunning WiLoR. A frame is **occluded** when at least one non-wrist ground-truth joint has a known external occluder. A frame is **clear** only when every non-wrist joint is known externally visible and in frame. Unknown and ambiguous visibility is excluded. The detected-frame macro averages below use seven subjects with valid observations in both strata. Occlusion labels describe external mesh occlusion, not self-occlusion.

**Table 4.6** Clear and externally occluded detected-frame results, equal-subject averages (seven subjects)

| Subset | Method | Joint error (mm) | Pose acceleration error (mm/s²) | Wrist position (mm) | Wrist velocity (mm/s) | Wrist acceleration error (mm/s²) | Speed ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Clear | Raw WiLoR | 17.545 | 4822.261 | **33.768** | 178.631 | 7486.797 | 1.249 |
| Clear | Structured stabilizer | 17.517 | 1408.639 | 33.999 | 87.615 | 1265.834 | 1.034 |
| Clear | Complete refinement | **12.384** | **1288.618** | 34.571 | **76.807** | **1209.086** | **1.014** |
| Occluded | Raw WiLoR | 20.148 | 5744.360 | 43.056 | 225.230 | 10096.028 | 1.924 |
| Occluded | Structured stabilizer | 19.878 | **933.442** | 41.633 | 76.631 | **975.345** | 1.174 |
| Occluded | Complete refinement | **14.958** | 943.918 | **38.870** | **67.176** | 1007.338 | **1.101** |

Raw pose acceleration error rises by 922 mm/s² from clear to occluded frames (4822 to 5744; +19%; paired subject-bootstrap 95% interval for occluded minus clear: 199 to 1645 mm/s², n=7). Raw wrist acceleration also rises (7487 to 10096 mm/s²), but its paired interval includes zero (−176 to 5797 mm/s²). The raw wrist speed ratio increases from 1.249 to 1.924. This supports higher raw pose jitter under the available external-occlusion labels; the wrist-acceleration evidence is less conclusive. After structured stabilization, pose and wrist acceleration errors are lower in the occluded subset than in the clear subset. The assembled wrist correction lowers wrist velocity error in both groups, while wrist placement and acceleration remain mixed. On deployment subject s06, occluded-frame joint error falls from 19.93 to 14.67 mm, but wrist speed is suppressed (ratio 0.861) and acceleration error rises from 1404 to 1449 mm/s². These results do not support a universal claim that every temporal error worsens under occlusion.

### 4.9.7 Discussion Against the Research Questions

* **RQ1.** Tuned smoothing and structured stabilization reduce noise, and the structured initializer provides the reference against which learned gains are measured. Table 4.2b shows that tuned Savitzky-Golay reduces wrist acceleration error substantially relative to raw WiLoR (9047 to 1850 mm/s²) while bringing the speed ratio close to one (1.012). The structured initializer reduces acceleration error further (1298 mm/s²) and improves joint and wrist-position errors. One Euro is less effective on these s06 recordings, with 3438 mm/s² acceleration error and a 1.067 speed ratio.
* **RQ2.** The learned correction improves s06 joint error and direct root-angle error while preserving finger geometry. The fixed-rotation control improves joint error but not the direct root-angle metric on s06, so the evidence does not support describing the entire control gain as root-angle correction.
* **RQ3.** Answered conditionally. Wrist velocity error fell by about 11% and wrist position by about 4% when the trained correction was selected, but acceleration gains were small, depth bias remained, and the trained correction was rejected for one fold. The wrist correction is the least reliable component.
* **RQ4.** Wrist-relative joint error improves for all nine outer-test subjects. The direct root-angle error falls from 10.47° to 7.83° on s06 and averages 9.50° over the repeated-seed outer-fold runs (seeds 43 and 44). Wrist-movement gains depend on validation selection and show greater seed variation than joint error.


## 4.10 Prototype Demonstration

The Streamlit prototype provides two workflows: exploring held-out ARCTIC recordings and processing user-supplied footage. In dataset mode, it loads the saved prediction and the model for the fold in which that recording was held out. In footage mode, it processes a clip with the deployment model and offers optional camera calibration. Both modes expose the available method outputs for comparison.

The interface supports synchronized 2D projected-video and interactive 3D inspection, wrist and aperture trajectory plots, support and motion diagnostics, and trajectory export. When a matching independent reference is available, the app can also display clip-level error metrics; without one, it reports coverage and motion curves rather than accuracy. User-footage outputs are stored separately from the research evaluation results. The prototype is intended for offline inspection and output generation, and does not establish real-time performance or accuracy on new footage.

## 4.11 Results Summary

The implementation enforces split, geometry and policy checks. Evaluation shows that structured stabilization provides the largest temporal improvement, while the orientation correction improves pose and root-angle error. Wrist correction gains are smaller and subject-dependent.

# Chapter 5

# Discussions and Conclusion

This chapter interprets the findings, assesses the objectives and states the main limitations.

## 5.1 Summary

The study evaluates a structured MANO stabilizer and two guarded learned residuals on frozen WiLoR-mini predictions. The stabilizer addresses temporal jitter and short gaps; the learned stages target residual orientation and wrist errors. Comparisons include tuned filters, movement-preservation measures and subject-grouped evaluation. Results remain exploratory because the available subjects informed earlier development.

## 5.2 Achievements

**Table 5.1** Achievement against objectives

| Objective | Outcome | Evidence |
| --- | --- | --- |
| 1. Paired data, structured initializer and tuned baselines | Achieved | 301 paired recordings across nine subjects; verified crop-to-camera conversion with a 0.5 mm MANO round-trip guard; four baselines tuned under a shared guarded objective |
| 2. Orientation correction | Achieved | Joint error 17.99 → 11.92 mm on s06 and 19.99 → 14.09 mm across nine subjects; lower joint error than the constant-rotation control for all nine subjects; the direct root-angle metric is reported on s06; aperture and fingertip errors unchanged |
| 3. Wrist correction and assembly | Partially achieved | Velocity error −10.7% (s06) and −11.2% (nine subjects); small position and acceleration gains; speed ratio 0.88 on s06; initializer retained in fold 3 |
| 4. Held-out and subject-grouped evaluation | Achieved | Held-out s06 run (36 recordings) and three-fold assessment (301 recordings), with subject-paired bootstrap intervals |
| 5. Export and demonstration | Achieved | Documented trajectory schema; Streamlit dataset and footage modes; optional camera calibration and video adapter |

Structured stabilization reduces s06 wrist-acceleration error from 9,047 to 1,298 mm/s². Across nine subjects, the learned orientation stage reduces mean joint error from 19.995 to 14.093 mm while preserving aperture and palm-frame fingertip geometry. Wrist correction has mixed results: velocity error improves modestly, but movement is suppressed for s06 and the learned stage falls back to the stabilizer in one fold.

## 5.3 Contributions

The study contributes a hand-specific refinement pipeline that separates temporal stabilization from constrained residual correction. Fixed MANO shape and root-only rotation preserve hand geometry by construction, while the guarded selection policy allows the learned stages to make no correction. The evaluation pairs pose accuracy with temporal and movement-preservation measures. The prototype is a footage-to-trajectory application with optional camera calibration and trajectory export.

## 5.4 Limitations and Future Work

The evaluation is exploratory because the available subjects informed development and ARCTIC's official test subject has no released ground truth (Section 1.3). It covers nine locally labeled subjects and one egocentric view from one dataset, using frozen WiLoR-mini predictions; performance on other estimators, views and populations is unknown. Evaluation on additional datasets, viewpoints and independently held-out subjects is needed to assess generalization beyond this setting.

The method also has representational and temporal limits. Its output is in camera coordinates, so it does not provide world-space motion or separate hand motion from camera motion. The learned pose stage adjusts root orientation but leaves finger articulation unchanged, and the wrist correction does not remove absolute depth bias. Gap filling is limited to short, bounded gaps; long, leading and trailing gaps remain unsupported. Future work could add independently validated camera-motion handling, improve finger and depth estimates, and assess adaptive gap handling against independent references.

Movement preservation remains uncertain across subjects. The wrist-speed guard is evaluated on a validation subject, yet the held-out s06 results show suppression, and fold 3 retained the initializer because its trained wrist checkpoints failed the guard. Thus, lower motion error does not by itself establish that intended movement is preserved, and the learned wrist stage does not improve every fold. More independent validation subjects and movement-focused references are needed to refine the guard and test when the learned correction should be used.

The source of the orientation gain is also not fully isolated. The constant-rotation control and direct root-angle metric show that the learned stage improves orientation beyond a persistent offset on the reported data, but the study does not establish how much of that gain depends on temporal context. A receptive-field ablation and evaluation across additional subjects would help answer this question.

The method and its prototype are offline. Although the measured refinement throughput exceeds the duration of the input video, the temporal network uses future frames and the initializer smooths whole segments, so this result does not establish live-processing latency. The prototype supports processing and visual inspection, but its results on new footage have no accuracy claim without an independent reference and it is not a validated robot-control system. A causal or windowed implementation, followed by separate latency, motion-fidelity and end-to-end application evaluation, would be needed before making real-time or control claims.

Computing resources were limited to the workstation described in Section 3.10; access to more capable hardware was unavailable for exploring whether additional compute could support a more responsive implementation. The reported timing covers refinement only, excluding WiLoR inference, image decoding and video I/O, and does not quantify peak memory or training cost. On the available workstation, the CPU-based initializer accounts for about 70% of measured refinement time, while the small correction networks offer little opportunity to benefit from the GPU. More capable hardware could enable useful speed and resource comparisons, but would not by itself make this method online: the temporal network uses future frames and the initializer processes whole segments. Future work should benchmark the complete workflow across available hardware, investigate ways to reduce initializer cost, and develop and evaluate an online-compatible method separately.

## 5.5 Issues and Solutions

**Issue: coordinate conversion and frame pairing can invalidate comparisons.** Early checks found problems in crop-to-camera conversion and frame pairing, while a rotation-convention mismatch required a separate correction. **Solution:** the pipeline uses explicit coordinate and pairing checks, and a MANO round-trip guard verifies the conversion before evaluation.

**Issue: optimizing acceleration alone can produce overly smooth motion.** A low acceleration error may reflect attenuation of real movement rather than improved tracking. **Solution:** the final selection protocol combines fidelity guards with movement measures, including wrist speed ratio, and reports motion errors alongside position errors.

**Issue: validation selection can favor a safe fallback even when trained candidates lower velocity error.** In fold 3, all trained wrist candidates failed the speed-ratio guard, so the initializer was retained. **Solution:** the selection policy permits zero correction and exposes the fallback in the fold results; movement preservation is assessed separately from velocity error.

**Issue: joint-position improvement does not by itself show that root orientation improved.** A constant rotation can lower joint error without correcting the estimated orientation. **Solution:** the evaluation includes a training-fitted constant-rotation control and reports direct root-angle error, allowing the learned stage's orientation result to be distinguished from a persistent offset.

**Issue: reused or overlapping data and stale settings can undermine reproducibility.** Tuning and checkpoint selection must remain separate from outer-test evaluation. **Solution:** the workflow freezes split assignments, policies and source and model hashes, and checks that training, validation and test subjects do not overlap before scoring.

## 5.6 Conclusion

Frozen WiLoR-mini predictions are temporally unstable on the evaluated egocentric recordings. On s06, the structured MANO stabilizer reduces wrist acceleration error from 9,047 to 1,298 mm/s² and velocity error from 209 to 82 mm/s, outperforming tuned classical filters on acceleration. The learned orientation stage further reduces s06 joint error from 17.99 to 11.92 mm and root-angle error from 10.47° to 7.83°; across nine subjects, joint error falls from 19.995 to 14.093 mm for every subject. Finger geometry is preserved, while wrist correction has modest and conditional benefits and suppresses s06 movement. The prototype packages this work as a local video-to-trajectory application for selecting a clip, running refinement, inspecting the 3D hand motion and exporting trajectories; this supports downstream development but does not claim validated robot performance.


---

# References

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623-2631). ACM. [https://doi.org/10.1145/3292500.3330701](https://doi.org/10.1145/3292500.3330701)

Bai, S., Kolter, J. Z., & Koltun, V. (2018). *An empirical evaluation of generic convolutional and recurrent networks for sequence modeling* (arXiv:1803.01271). arXiv. [https://doi.org/10.48550/arXiv.1803.01271](https://doi.org/10.48550/arXiv.1803.01271)

Casiez, G., Roussel, N., & Vogel, D. (2012). 1€ filter: A simple speed-based low-pass filter for noisy input in interactive systems. In *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems* (pp. 2527-2530). Association for Computing Machinery. [https://doi.org/10.1145/2207676.2208415](https://doi.org/10.1145/2207676.2208415)

Chao, Y.-W., Yang, W., Xiang, Y., Molchanov, P., Handa, A., Tremblay, J., Narang, Y. S., Van Wyk, K., Iqbal, U., Birchfield, S., Kautz, J., & Fox, D. (2021). DexYCB: A benchmark for capturing hand grasping of objects. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 9044-9053). IEEE. [https://doi.org/10.1109/CVPR46437.2021.00893](https://doi.org/10.1109/CVPR46437.2021.00893)

Eilers, P. H. C. (2003). A perfect smoother. *Analytical Chemistry, 75*(14), 3631-3636. [https://doi.org/10.1021/ac034173t](https://doi.org/10.1021/ac034173t)

Fan, Z., Taheri, O., Tzionas, D., Kocabas, M., Kaufmann, M., Black, M. J., & Hilliges, O. (2023). ARCTIC: A dataset for dexterous bimanual hand-object manipulation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 12943-12954). IEEE. [https://doi.org/10.1109/CVPR52729.2023.01244](https://doi.org/10.1109/CVPR52729.2023.01244)

Hampali, S., Rad, M., Oberweger, M., & Lepetit, V. (2020). HOnnotate: A method for 3D annotation of hand and object poses. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 3196-3206). IEEE. [https://doi.org/10.1109/CVPR42600.2020.00326](https://doi.org/10.1109/CVPR42600.2020.00326)

Huber, P. J. (1964). Robust estimation of a location parameter. *The Annals of Mathematical Statistics, 35*(1), 73-101. [https://doi.org/10.1214/aoms/1177703732](https://doi.org/10.1214/aoms/1177703732)

Kalman, R. E. (1960). A new approach to linear filtering and prediction problems. *Journal of Basic Engineering, 82*(1), 35-45. [https://doi.org/10.1115/1.3662552](https://doi.org/10.1115/1.3662552)

Pavlakos, G., Shan, D., Radosavovic, I., Kanazawa, A., Fouhey, D., & Malik, J. (2024). Reconstructing hands in 3D with transformers. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 9826-9836). IEEE. [https://doi.org/10.1109/CVPR52733.2024.00938](https://doi.org/10.1109/CVPR52733.2024.00938)

Potamias, R. A., Zhang, J., Deng, J., & Zafeiriou, S. (2024). *WiLoR: End-to-end 3D hand localization and reconstruction in-the-wild* (arXiv:2409.12259). arXiv. [https://doi.org/10.48550/arXiv.2409.12259](https://doi.org/10.48550/arXiv.2409.12259)

Romero, J., Tzionas, D., & Black, M. J. (2017). Embodied hands: Modeling and capturing hands and bodies together. *ACM Transactions on Graphics, 36*(6), Article 245. [https://doi.org/10.1145/3130800.3130883](https://doi.org/10.1145/3130800.3130883)

Savitzky, A., & Golay, M. J. E. (1964). Smoothing and differentiation of data by simplified least squares procedures. *Analytical Chemistry, 36*(8), 1627-1639. [https://doi.org/10.1021/ac60214a047](https://doi.org/10.1021/ac60214a047)

Warmshao. (n.d.). *WiLoR-mini* [Computer software]. GitHub. [https://github.com/warmshao/WiLoR-mini](https://github.com/warmshao/WiLoR-mini)

Zeng, A., Yang, L., Ju, X., Li, J., Wang, J., & Xu, Q. (2022). SmoothNet: A plug-and-play network for refining human poses in videos. In S. Avidan, G. Brostow, M. Cissé, G. M. Farinella, & T. Hassner (Eds.), *Computer Vision - ECCV 2022* (Vol. 13677, pp. 625-642). Springer. [https://doi.org/10.1007/978-3-031-19781-9_36](https://doi.org/10.1007/978-3-031-19781-9_36)

Zhang, F., Bazarevsky, V., Vakunov, A., Tkachenka, A., Sung, G., Chang, C.-L., & Grundmann, M. (2020). *MediaPipe Hands: On-device real-time hand tracking* (arXiv:2006.10214). arXiv. [https://doi.org/10.48550/arXiv.2006.10214](https://doi.org/10.48550/arXiv.2006.10214)

Zhang, Z. (2000). A flexible new technique for camera calibration. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 22*(11), 1330-1334. [https://doi.org/10.1109/34.888718](https://doi.org/10.1109/34.888718)

Zimmermann, C., Ceylan, D., Yang, J., Russell, B., Argus, M., & Brox, T. (2019). FreiHAND: A dataset for markerless capture of hand pose and shape from single RGB images. In *Proceedings of the IEEE/CVF International Conference on Computer Vision* (pp. 813-822). IEEE. [https://doi.org/10.1109/ICCV.2019.00090](https://doi.org/10.1109/ICCV.2019.00090)

---

# Appendices

## Appendix A: Reproduction Guide

**Environment.** Linux, Python 3.10, `uv sync --locked --group dev`. Obtain ARCTIC and the licensed MANO assets through their upstream procedures. The defaults are `third_party/arctic/data/arctic_data/data` and `third_party/arctic/data/body_models`, which can be overridden with `ARCTIC_ROOT` and `MANO_DIR`. `WORK_DIR` defaults to `work`.

**Data.**

```bash
.venv/bin/python scripts/pipeline/01_build_dataset.py --cap 0 --cache-only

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
.venv/bin/python scripts/pipeline/02_tune_motion.py --trials 20
.venv/bin/python scripts/pipeline/03_train_neural.py
.venv/bin/python scripts/pipeline/04_evaluate.py --split val  --output work/study/eval_val
.venv/bin/python scripts/pipeline/04_evaluate.py --split test --output work/study/eval_test
.venv/bin/python -m hand_motion.cli report work/study/eval_test

```

**Three-fold study.**

```bash
MPLCONFIGDIR=/tmp/fyp-matplotlib OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -u scripts/pipeline/06_cross_subject.py

```

**Supplemental analyses.**

```bash
.venv/bin/python scripts/pipeline/04_evaluate.py --split test --output work/report_additions/eval_test_orientation
.venv/bin/python scripts/analysis/supplemental_analyses.py --mode depth-control
.venv/bin/python scripts/analysis/supplemental_analyses.py --mode runtime
.venv/bin/python scripts/analysis/supplemental_analyses.py --mode seeds --seeds 43 44
.venv/bin/python scripts/analysis/fill_report_placeholders.py
.venv/bin/python scripts/analysis/occlusion_analysis.py
.venv/bin/python scripts/analysis/subject_temporal_analysis.py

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
| `paired.csv` (`paired_subjects.csv` in the three-fold study) | Paired bootstrap differences against the structured initializer |
| `coverage.csv`, `coverage_summary.csv` | Output support before accuracy exclusions |
| `evaluation.json`, `protocol.json` | Cohort, configurations, checkpoints, assignments, budgets and hashes |
| `report.html`, `figures/` | Report rendered from saved tables |
| `work/report_additions/provenance/` | Pre-extension study policy and fold-protocol manifests, retaining their original source hashes |
| `work/report_additions/eval_test_orientation/summary.csv`, `paired.csv` | s06 direct MANO root-angle metric and paired recording bootstrap |
| `work/report_additions/depth_offset/summary.csv`, `fit.json` | Training-fitted log-depth control and its train-only fit |
| `work/report_additions/refinement_runtime.json` | Refinement timing per method (initializer on CPU, learned stages on GPU), with frame count and repeat protocol |
| `work/report_additions/seeds/fold_seed_macro.csv`, `variability_summary.csv` | Per-fold seed metrics and across-seed variability summary |
| `work/report_additions/seeds/` | Supplemental seed 43/44 checkpoints, scores and selections |
| `work/report_additions/placeholders/dataset_coverage.csv` | Corpus coverage and mesh-derived visibility labels for Table 3.1 |
| `work/report_additions/placeholders/visibility_annotation/annotation.json` | Per-recording and per-hand summary of the 301 mesh-visibility annotations |
| `work/report_additions/placeholders/seed42_fold_subjects.csv`, `seed42_root_angle_folds.csv`, `root_angle_macro.csv` | Frozen seed-42 fold evaluation of root-orientation geodesic error |
| `work/report_additions/placeholders/` | Fold-level CSVs generated by `scripts/analysis/fill_report_placeholders.py` |
| `work/report_additions/occlusion/occlusion_methods.csv` | Subject-macro clear/occluded method metrics, including raw WiLoR |
| `work/report_additions/occlusion/occlusion_paired_contrasts.csv` | Paired subject-bootstrap intervals for occluded-minus-clear changes |
| `work/report_additions/temporal/temporal_methods.csv` | Nine-subject temporal metrics for raw, tuned filters, stabilizer and complete refinement |
| `work/report_additions/temporal/temporal_paired_vs_raw.csv` | Paired subject-bootstrap intervals for method changes from raw WiLoR |
| `work/report_additions/strict_guard/summary.csv`, `fold_*/policy.json` | Per-subject results and selected fold policies for the stricter wrist guard tolerance |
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
    print(f"{time[0]:.3f}-{time[-1]:.3f} s, vector shape {wrist_to_tip.shape}")

```

## Appendix C: Supplementary Results Tables

All values use detected frames from each subject’s outer-test fold model (not the single s06 deployment model). Subject rows are equally weighted; full hand- and recording-level outputs remain in the CSV files under `work/cross_subject/`.

**Table C.1** Per-subject initializer and complete-refinement results

| Subject | Joint error (mm) | Wrist position (mm) | Wrist velocity (mm/s) | Wrist acceleration (mm/s²) | Speed ratio |
| --- | --- | --- | --- | --- | --- |
| s01 | 19.12 → **16.23** | 45.13 → **43.81** | 81.62 → **66.08** | 1092.73 → **1084.47** | 1.20 → **1.14** |
| s02 | 19.46 → **14.87** | **40.78** → **40.78** | **68.78** → **68.78** | **928.52** → **928.52** | **1.16** → **1.16** |
| s04 | 17.21 → **13.44** | 29.93 → **25.66** | 76.62 → **62.37** | 998.12 → **974.76** | 1.04 → **0.99** |
| s05 | 25.09 → **16.69** | 45.16 → **43.21** | 92.83 → **77.41** | **1272.93** → 1277.28 | 1.14 → **1.06** |
| s06 | 17.99 → **12.33** | 37.28 → **36.21** | 82.43 → **73.97** | 1297.51 → **1274.19** | **0.94** → 0.89 |
| s07 | 23.51 → **11.70** | **26.88** → **26.88** | **62.29** → **62.29** | **877.55** → **877.55** | **1.04** → **1.04** |
| s08 | 25.11 → **17.69** | 60.14 → **59.67** | 64.92 → **55.20** | **1044.33** → 1045.64 | 1.12 → **1.08** |
| s09 | 14.58 → **11.82** | 31.75 → **27.77** | 71.55 → **59.12** | 1149.19 → **1122.34** | 1.07 → **0.98** |
| s10 | 17.88 → **12.06** | **27.35** → **27.35** | **75.39** → **75.39** | **1051.97** → **1051.97** | **1.01** → **1.01** |

**Table C.2** Tuned smoothing parameters by fold

| Fold | Savitzky-Golay window / order | One Euro minimum cutoff / beta | Pose / wrist-XY / wrist-depth smoothness |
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
