# Project Plan: Vision-Based Teleoperation Pipeline for Dexterous Humanoid Hands

## 0. Why this split works

```
[RGB(-D) video] → (STAGE A: PERCEPTION) → [human hand joint angles] → (STAGE B: RETARGETING) → [robot hand joint commands]
```

---

## 1. Member A — Robust & Real-Time Hand Pose Estimation for Teleoperation

**Title:** *"Latency-Aware 3D Hand Pose Estimation for Dexterous Hand Teleoperation: A Benchmark and Lightweight Distillation Approach"*

### Problem
Existing monocular 3D hand pose/mesh estimators (MediaPipe Hands, HaMeR, WiLoR) are evaluated almost entirely on **accuracy** benchmarks (e.g., FreiHAND, HO-3D). For teleoperation, **latency and temporal jitter matter as much as per-frame accuracy** — a laggy or jittery estimate produces unusable, unstable robot commands. This trade-off is rarely benchmarked explicitly in the literature.

### Data
- **FreiHAND, HO-3D, DexYCB** — standard 3D hand pose accuracy benchmarks (ground-truth joint positions).
- **EgoDex** (ICLR 2026) — large-scale egocentric video, closer to the actual teleoperation camera viewpoint (chest-mounted or headset camera) than the third-person views most benchmarks use.
- Optionally self-recorded short clips (webcam) for qualitative real-time demo — not required for the quantitative contribution.

### Method
1. **Baseline reproduction.** Run MediaPipe Hands (lightweight, real-time) and a transformer-based model (WiLoR or HaMeR, whichever has usable public inference code) on FreiHAND, HO-3D, and DexYCB, using each dataset's official test/val split. Measure standard 3D joint error (MPJPE and Procrustes-aligned PA-MPJPE) and inference latency (ms/frame, batch size = 1, warm-up iterations excluded, fixed hardware) on the same hardware for every model. Include EgoDex as a held-out egocentric evaluation condition, since its camera viewpoint is closer to an actual teleoperation setup than the third-person views in the other benchmarks. Sanity-check reproduced accuracy numbers against each paper's reported figures before proceeding — a mismatch usually signals a coordinate-frame or root-alignment bug, not a genuine finding.

2. **Canonical output representation.** Convert each model's raw output (3D keypoints or MANO parameters) into the normalized joint-angle vector agreed in Point 0 — not just xyz keypoints. Normalize for hand size/bone-length so the representation is independent of the specific hand's proportions, which is what lets Member B's retargeting network generalize across users. Validate the conversion by reconstructing 3D keypoints from the joint-angle representation via forward kinematics and checking the round-trip error is small, catching angle-convention bugs early. Package the conversion as a documented, standalone module (not notebook code), since this module is the literal interface handed to Member B — produce a first batch of converted joint-angle streams on a shared test video set as the initial handoff. Designing this conversion robustly is itself a contribution, not just plumbing.

3. **Occlusion and robustness analysis.** Using DexYCB and HO-3D's hand-object interaction frames (which include partial self-occlusion during grasping), curate or filter an occluded-hand test subset. Re-run the Point 1 benchmark restricted to this subset to quantify how much each model's accuracy degrades under occlusion, and analyze why — e.g., relating degradation to architectural differences between MediaPipe's lightweight landmark regression and the transformer model's learned shape prior. This matters specifically for teleoperation, where a user's fingers frequently self-occlude during natural grasping motions, unlike the more controlled conditions in some benchmark images.

4. **Temporal stabilization.** Define a jitter metric as frame-to-frame joint-angle variance on a short static-hand clip (hand held still) — this is the "before" baseline. Implement a Kalman filter as a classical smoothing baseline, and a small learned temporal smoother (1D-conv or lightweight RNN over a sliding window of joint-angle vectors) trained to reduce jitter while minimizing added lag. Evaluate the two methods explicitly on the jitter-vs-lag trade-off (report both jitter reduction and introduced delay in frames for each), rather than optimizing jitter alone. Re-run the Point 1 accuracy benchmark with smoothing applied to confirm it doesn't degrade accuracy. This trade-off curve is the project's headline technical contribution.

5. **Distillation for speed (stretch goal).** If ahead of schedule, distill the heavier transformer model (from Point 1) into a smaller student network, using it as a teacher on the same benchmark datasets. Evaluate the student by adding it as an additional point on the Point 1 accuracy-vs-latency table — the goal is a better position on that frontier, not outright beating either baseline. This step is explicitly optional and can be dropped without affecting the core contribution if time runs short.

### Evaluation metrics
- MPJPE / PA-MPJPE (standard 3D pose accuracy).
- End-to-end inference latency (ms/frame) on a fixed GPU/CPU.
- Jitter metric (frame-to-frame joint-angle variance under static hand pose).
- Robustness under self-occlusion / partial occlusion (a curated occluded test subset).
- **Deliverable that Member B consumes**: a per-frame joint-angle vector stream (with a documented schema) run on a shared test video set.

### Individual paper framing
"We benchmark existing monocular hand-pose models along a previously under-reported latency–accuracy–jitter frontier for the teleoperation use case, and propose a lightweight temporal stabilization + canonical joint-angle output layer that improves usability for downstream retargeting without needing per-user calibration."

---

## 2. Member B — Calibration-Free Neural Retargeting to a Dexterous Robot Hand

**Title:** *"Calibration-Free Neural Retargeting from Human Joint Angles to Dexterous Robot Hand Configurations"*

### Problem
Classical retargeting (e.g., DexPilot-style fingertip-vector matching, geometric optimization) must typically be re-tuned or re-calibrated per user because human hand size/proportions vary. Learned retargeting is faster at inference but training data (paired human-hand-pose → robot-hand-pose) doesn't naturally exist and must be generated.

### Data / target hand
- Choose **one target dexterous hand with a public URDF/kinematic model** — e.g., Shadow Hand, Allegro Hand, or Inspire Hand (any of these has open kinematic descriptions usable in MuJoCo/PyBullet/Isaac Sim).
- **Synthetic paired training data**: sample a wide distribution of human hand poses (from DexYCB/FreiHAND joint angles, or Member A's canonical joint-angle representation), and for each, run a classical **optimization-based retargeting** method (e.g., fingertip-position or joint-angle-vector matching subject to the robot hand's joint limits) to generate the "pseudo-ground-truth" robot joint configuration. This turns an otherwise unsupervised mapping problem into a supervised one.
- **Hand-shape augmentation**: procedurally vary simulated human hand proportions (finger length/palm width ratios) during pair generation — this is what makes the learned mapping calibration-free, i.e., robust to unseen user hand shapes at test time (directly following the motivation in AnyDexRT, 2026).

### Method
1. **Baseline**: the classical optimization-based retargeting method itself (per-frame numerical optimization) — measure its accuracy and, critically, its **runtime per frame** (usually too slow for real-time use, which is the whole motivation for learning a fast regressor).
2. **Learned retargeting network**: a small MLP or lightweight transformer regressor mapping human joint-angle vector (+ optionally hand-shape descriptor) → robot joint angles. Trained on the synthetic pairs above with an added **joint-limit penalty** and optionally a **contact-preservation loss** (checked via forward kinematics/simulated fingertip distances) so retargeted grasps remain physically plausible.
3. **Few-shot calibration-free evaluation**: test on synthetic "unseen" hand shapes not in the training distribution, measuring how much accuracy degrades without any per-user fine-tuning (this is the direct novelty claim).
4. **Downstream task validation**: take retargeted joint angles for grasp poses from DexYCB/ContactPose and check, in simulation, whether the resulting robot-hand configuration achieves a stable grasp (simple physics-based grasp success check in PyBullet/MuJoCo) — this ties retargeting accuracy to actual task usefulness, not just joint-angle error.

### Evaluation metrics
- Joint-angle regression error vs. optimization-based ground truth.
- Fingertip-position error after forward kinematics (task-relevant error, not just joint error).
- Inference latency (learned vs. optimization baseline) — the real-time argument.
- Accuracy degradation on unseen hand shapes (calibration-free generalization).
- Simulated grasp-success rate using retargeted poses on a benchmark object set.

### Individual paper framing
"We generate synthetic supervision for human-to-robot hand retargeting via classical optimization, then train a fast neural regressor that matches optimization-based accuracy at a fraction of the runtime, and show it generalizes to unseen human hand shapes without per-user calibration — validated via simulated grasp success rather than joint-angle error alone."

---

## 3. Combined System — Integration & Joint Evaluation

Once both modules exist independently, integrate them into one pipeline and evaluate what neither paper alone can claim:

- **End-to-end demo**: webcam/video → Member A's pose estimator → Member B's retargeting network → simulated dexterous hand in MuJoCo/PyBullet, running live or on recorded clips.
- **End-to-end latency budget**: total pipeline latency (perception + retargeting), broken down by stage — motivates why *both* components needed to be fast, not just accurate.
- **End-to-end task success**: run the full pipeline on video demonstrations of humans grasping DexYCB objects, and measure simulated grasp success of the resulting robot-hand trajectory — the strongest joint claim, since it depends on both modules working together correctly.
- **Error propagation analysis**: quantify how Member A's pose-estimation error propagates through Member B's retargeting (e.g., does jitter in Stage 1 cause joint-limit violations or unstable grasps in Stage 2?) — a genuinely joint contribution that neither individual paper can make alone.

This combined evaluation is what turns "two related projects" into "one system that is more than the sum of its parts" for your final defense/demo.

---

## 4. Suggested Division of Labor & Milestones (assuming ~2 semesters)

| Phase | Member A (Perception) | Member B (Retargeting) | Joint |
|---|---|---|---|
| 1. Setup (Wks 1–3) | Get WiLoR/HaMeR + MediaPipe running; download FreiHAND/HO-3D/DexYCB | Set up simulator + chosen robot hand URDF; implement optimization-based retargeting baseline | Agree on the joint-angle interface schema (critical — do this together first) |
| 2. Core method (Wks 4–8) | Canonical joint-angle conversion + baseline benchmarking (accuracy/latency) | Generate synthetic pairs; train baseline MLP retargeting network | — |
| 3. Novelty (Wks 9–12) | Temporal stabilization module + jitter evaluation | Hand-shape augmentation + calibration-free evaluation | — |
| 4. Individual write-up (Wks 13–14) | Draft Paper A | Draft Paper B | — |
| 5. Integration (Wks 15–16) | — | — | Combined pipeline demo, end-to-end evaluation, joint results section |

## 5. Feasibility Notes
- No physical robot hand required — everything (target hand, grasp validation) runs in simulation.
- Pretrained WiLoR/HaMeR/MediaPipe checkpoints are public, so Member A does not need to train a pose estimator from scratch — the contribution is benchmarking, the canonical representation, and the stabilization layer.
- Member B's biggest engineering task is standing up the simulator + URDF + optimization-based retargeting baseline early, since it's the source of training labels for the learned network — start this in parallel with Member A's Phase 1, not after.
- Agree on the joint-angle schema (number of DoF, units, normalization) in week 1 — this is the interface contract that lets both members work in parallel without blocking each other.