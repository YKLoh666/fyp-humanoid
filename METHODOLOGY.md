# Mask-Aware Temporal Refinement of Egocentric Monocular 3D Hand Pose

## 1. Research objective

The objective is to learn a supervised temporal refinement function that improves
3D hand-joint sequences estimated from egocentric monocular RGB video. A frozen
WiLoR estimator provides observations and ARCTIC provides paired ground-truth
(GT) supervision. The proposed model addresses joint-position error, temporal
motion error, inconsistent bone lengths and short missing-detection segments.

The output is an offline, metric, wrist-relative hand trajectory. Global wrist
translation refinement, object reconstruction, robotic retargeting and imitation
learning are outside the study. Improvements in wrist-relative pose must therefore
not be interpreted as improvements in absolute hand position.

## 2. Dataset and experimental partitions

Use ARCTIC egocentric camera view 0 at 30 Hz. Use the following custom,
subject-disjoint partition rather than the official ARCTIC split.

| Partition | Subjects | Purpose |
|---|---|---|
| Training | s01, s02, s04, s06, s08 | Gradient updates and augmentation calibration |
| Validation | s07 | Hyperparameter selection, learning-rate scheduling and early stopping |
| Test | s05, s10 | Evaluation after methodological choices are fixed |
| Excluded | s03, s09 | Outside this experiment |

Process left and right hands independently using shared network weights. Keep
recordings intact across partitions. The test subjects have prior exposure from
an earlier exploratory research direction; disclose this limitation rather than
claiming an untouched confirmatory holdout. No new choice uses test performance.

Reconstruct GT joints from the dataset's MANO parameters and map predictions and
GT into the same OpenPose-21 order. The wrist is joint 0; fingertips are joints
4, 8, 12, 16 and 20. Use metres and the egocentric camera convention: x right,
y down and z forward. Apply the estimator's crop-to-camera and crop-ray corrections
before pairing its joints with GT. The estimator is not fine-tuned.

Synchronize RGB images, GT, camera extrinsics and optional visibility annotations
using original image frame numbers and the subject's annotation offset, rather
than assuming array position equals RGB frame number. Preserve original frame
numbers and timestamps. Require contiguous 30 Hz samples for finite-difference
training and evaluation; split or explicitly resample discontinuous recordings.
Verify joint mapping, units, handedness, coordinate transforms, complete-coordinate
validity and data provenance before admitting paired sequences.

## 3. Problem formulation and coordinate representation

For one hand in a recording of length T, let P_t ∈ R^(21×3) denote the WiLoR
prediction and G_t the corresponding GT pose. Predictions can be missing. Define
an input availability indicator A_(t,j) and a separate GT-validity indicator
V_(t,j). GT validity requires finite coordinates for joint j and for its wrist.

Subtract each pose's own wrist; prediction and target do not share a wrist:

    H_t = D (P_t − P_(t,0))
    Y_t = D (G_t − G_(t,0))

Here D mirrors the x coordinate for left hands and is the identity for right
hands. This canonicalizes handedness while retaining camera-aligned orientation
and metric hand dimensions. Apply no rotation fitting, scale fitting or projection
to a fixed skeleton. Wrist subtraction removes translation but does not remove
egocentric camera rotation.

Multiply coordinates by s=10 during training. Predictions are converted back to
metres and original handedness before export. The primary output remains
wrist-relative; the wrist joint is exactly zero.

## 4. Missing observations, initialization and features

A real hand detection is available only when all 63 coordinates are finite.
Otherwise, all 21 input joints for that hand are unavailable. Partial joint masks
primarily arise from training augmentation. Availability is determined from input
predictions, independently of GT validity or physical visibility.

Initialize missing coordinates by per-joint linear interpolation between surviving
observations. Use the nearest surviving endpoint internally outside the observed
range, or zero if a joint has no observations. These finite internal values do
not authorize an output at an unsupported timestamp. Preserve availability flags
after interpolation. Set the wrist to zero.

Each timestamp has the following features.

| Feature | Dimension | Definition |
|---|---:|---|
| Coordinates | 63 | Flattened, initialized, wrist-relative coordinates multiplied by 10 |
| Availability | 21 | One flag per joint, before interpolation |
| Confidence | 1 | Hand-level detector confidence, clipped to [0,1] and zero for an unavailable hand |
| Total | 85 | Shared across both handednesses |

Detector confidence is not per-joint confidence. GT coordinates, GT validity,
GT-derived visibility, object geometry and camera extrinsics are never model inputs.

For a missing run [a,b), support an output at timestamp t only if the run has at
most 10 frames, there is an available observation at both a−1 and b, and both
anchors are within radius r of t:

    b − a ≤ 10,    t − (a−1) ≤ r,    b − t ≤ r.

Observed joints are supported. Leading/trailing missing runs are unsupported.
Apply this rule per joint; a complete exported hand requires support for all 21
joints. Unsupported refined outputs are NaN. Internal interpolation may use anchors
farther away than the network's receptive field, so only the learned network has
strictly bounded context, not the complete offline pipeline.

## 5. Proposed MK-TCN

The mask-aware residual temporal convolutional network (MK-TCN) receives a sequence
of 85-dimensional feature vectors and predicts residual corrections to initialized
coordinates.

| Component | Default specification |
|---|---|
| Input projection | Linear, 85 → 128 |
| Residual temporal blocks | Four |
| Convolution per block | One Conv1D, kernel 3, stride 1, symmetric padding |
| Dilations | 1, 2, 4, 8 |
| Block update | Convolution → per-timestamp channel LayerNorm → GELU → dropout → residual addition |
| Dropout | 0.1 |
| Output projection | Linear, 128 → 60 |
| Output meaning | Residuals for 20 non-wrist joints |
| Architectural receptive field | 31 frames, radius 15 |
| Trainable parameters | 216,892 |

For non-wrist joints, add the predicted residual to the initialized input. Keep
the wrist at zero. Zero-initialize the output projection's weights and bias so
that the untrained network reproduces interpolation. WiLoR remains frozen.

## 6. Context-halo sampling and inference

Avoid supervising timestamps whose context is truncated by an artificial training
window edge. For architectural receptive field R and supervised length S, sample
an input of length S+R−1, with (R−1)/2 context frames on either side of the central
supervised region.

Default R=31, S=31: use 61 input frames, supervise the central 31 and advance by
5 frames when constructing training samples. At genuine recording boundaries,
replicate coordinates, zero artificial availability/confidence and exclude padded
GT targets. Every loss and temporal stencil lies inside the supervised region.
Keep S=31 fixed when comparing receptive fields 15, 31 and 63; their input lengths
are 45, 61 and 93 respectively.

At inference, produce one prediction per original timestamp using a fully
convolutional sequence pass or chunks with real context halos. No overlap averaging
is required. Verify agreement with centre-timestamp sliding-window inference,
including genuine boundaries and nonzero learned residuals.

## 7. Supervision and augmentation

Let Q be the refined pose and Y the GT in scaled coordinates. Let M combine finite
GT validity, input-derived output support and exclusion of padded targets. Define
masked mean absolute errors, normalizing by the number of valid scalar entries:

    L_pos  = mean_valid |Q_(t,j,c) − Y_(t,j,c)|, j=1,…,20
    L_vel  = mean_valid |ΔQ_(t,j,c) − ΔY_(t,j,c)|
    L_acc  = mean_valid |Δ²Q_(t,j,c) − Δ²Y_(t,j,c)|
    L_bone = mean_valid abs(norm(Q_(t,u) − Q_(t,v)) − norm(Y_(t,u) − Y_(t,v)))

The bone loss averages the absolute difference of predicted and GT lengths for
the 20 skeletal edges (u,v), without coordinate-channel normalization. Velocity
and acceleration use the 20 non-wrist joints and first/second differences per
frame. The complete default objective is:

    L = L_pos + 0.5 L_vel + 0.25 L_acc + 0.5 L_bone.

All participating timestamps must be valid for a temporal stencil; both endpoints
must be valid for a bone. Missing inputs can receive supervision when GT and support
are valid. Sanitize invalid values before differences, norms or reductions; an
empty valid set contributes zero. Training differences use scaled coordinates per
frame, while evaluation reports physical units per second.

Use actual WiLoR predictions as the primary training source. Establish the
unaugmented reference, then compare the same training procedure with augmentation:

| Corruption | Specification |
|---|---|
| Coordinate noise | Zero-mean Gaussian noise on surviving non-wrist coordinates |
| Noise severity | 10% of training median non-wrist input error, clipped to 1–5 mm, unless fixed beforehand |
| Independent joint masking | Probability 0.1 per non-wrist joint per frame |
| Whole-hand gap | Probability 0.2 per track per epoch; one random start, length uniformly 1–5 |
| Finger gap | Probability 0.2 per track per epoch; one random finger/start, length uniformly 3–10 |
| Temporal reversal | Probability 0.5 per track per epoch |

Runs reaching a recording boundary are clipped. Generate corruption before
interpolation and recompute initialization, availability, confidence and support.
Keep GT unchanged except for synchronized temporal reversal. Calibrate severity
from training data only; augmentation does not redefine real detection failures
or physical occlusion.

## 8. Optimization and model selection

| Setting | Default |
|---|---|
| Optimizer | AdamW |
| Learning rate / weight decay | 0.001 / 0.0001 |
| Batch size | 64, reduced only if required for memory |
| Maximum epochs | 100 |
| Early stopping | 15 consecutive epochs without validation improvement |
| LR schedule | ReduceLROnPlateau, patience 5, factor 0.5, minimum LR 10⁻⁶ |
| Gradient clipping | Global norm 1.0 |
| Seed | 42 |
| Selection criterion | Minimum validation recording-macro MPJPE20 on common support |

Train on training subjects only. After each epoch, assemble complete validation
sequences and compute the selection metric. Save the best epoch. The same epoch
budget, stopping rule, seed and supervised length apply to search trials and
selected-configuration retraining. There is no fixed training-step cutoff.

Use Optuna's TPE sampler, seeded at 42, with a default budget of 20 trials per
tunable classical method and per learned architecture. Include the declared
default configuration as the first candidate when it lies within the search space.
The criterion is positional accuracy; temporal metrics are evaluated separately
rather than silently changing the selection objective.

| Family | Search space |
|---|---|
| Moving average | Odd centred window lengths 3,5,…,31 |
| Savitzky–Golay | Odd centred window lengths 5,7,…,31; polynomial order 2,3,4 |
| All learned models | Receptive field 15/31/63; hidden width 64/128/256; LR 10⁻⁴/3×10⁻⁴/10⁻³; dropout 0/0.1/0.2 |
| MK-TCN loss weights | Velocity 0.1/0.5/1; acceleration 0.1/0.25/0.5; bone 0.1/0.5/1 |
| Adapted SmoothNet loss | Acceleration 0.1/0.25/0.5, position coefficient fixed at 1 |
| Vanilla TCN loss | Position only; no loss-weight search |

Raw predictions, linear interpolation and the specified Hermite/SLERP interpolation
have no free hyperparameters in this study. Their parameters are not selected by
Optuna. Do not search over seeds, test subjects or evaluation eligibility.

For each learned architecture, select its lowest-validation-error trial, freeze
its complete hyperparameter configuration, and retrain from initialization on the
training partition with the same stopping rule. Retain each architecture's selected
checkpoint for the benchmark. If a single deployment model is required, choose the
lowest-validation-error final checkpoint among the architectures; this is a
validation winner, not a claim that MK-TCN necessarily wins. Do not merge validation
subjects into training or use test performance for this choice. Additional seeds
are optional replication, not an opportunity to choose the best test seed.

## 9. Baselines and controlled experiments

| Method | Definition |
|---|---|
| Raw WiLoR | Available wrist-relative predictions, missing frames unfilled |
| Linear interpolation | Shared per-joint initialization |
| Moving average | Centred temporal mean over initialized coordinates, endpoint replication |
| Savitzky–Golay | Centred polynomial filter over initialized coordinates |
| Hermite/SLERP | Cubic Hermite interpolation in a joint-derived local palm frame, with SLERP of palm orientation |
| Adapted SmoothNet | Coordinate-wise temporal MLP trained from scratch on paired hand sequences |
| Vanilla residual TCN | Same temporal design as MK-TCN, genuine 63-coordinate input and position loss only |
| MK-TCN | Coordinates, availability and confidence with composite supervision |

Hermite tangents use finite differences between surviving observations; if fewer
than two complete observations exist, retain linear initialization. SmoothNet uses
a temporal encoder with LeakyReLU slope 0.1, three residual MLP blocks with
half-width bottlenecks, LeakyReLU slope 0.2 and dropout, followed by a single-centre
output decoder. Weights are shared across the 60 non-wrist coordinate channels.
Its width/dropout follow the selected settings, and its objective is position plus
weighted acceleration. It has no external coordinate residual or zero-initialized
head. This is an explicit adaptation of SmoothNet rather than a reproduction of
its published pretrained/default-width model.

For controlled MK-TCN ablations, hold data, architecture, seed, training budget and
selection rule fixed, then progressively enable:

| Experiment | Position | Velocity | Acceleration | Bone | Availability | Confidence |
|---|---|---|---|---|---|---|
| A0 | Yes | — | — | — | — | — |
| A1 | Yes | Yes | — | — | — | — |
| A2 | Yes | Yes | Yes | — | — | — |
| A3 | Yes | Yes | Yes | Yes | — | — |
| A4 | Yes | Yes | Yes | Yes | Yes | — |
| A5 | Yes | Yes | Yes | Yes | Yes | Yes |

Zero disabled feature channels to keep parameter count fixed within this ablation
ladder. Freeze one chosen hyperparameter configuration rather than independently
retuning every ablation. Separately compare augmentation off/on. The independently
tuned vanilla TCN is an architecture baseline, distinct from the controlled A0 run.

## 10. Evaluation eligibility and aggregation

Exclude hand tracks with fewer than 50 complete detections from training and
accuracy summaries. Keep their GT frames in dataset-level coverage denominators.
Require finite GT rather than imposing an additional GT image-border eligibility
gate. Physical visibility does not determine model support or primary eligibility.

For receptive-field comparisons, use the same common-support radius r=7, which fits
all candidate architectures. Report native support using each architecture's own
radius separately. A run may contain only some common-supported timestamps; report
counts explicitly. Apply identical masks to methods within a comparison.

Compare raw and refined poses on the same detected-frame subset. Evaluate all
refiners on common detected-plus-supported-gap frames and report missing-frame
reconstruction separately. Also report native-support performance and gap lengths
1–3, 4–5 and 6–10; longer/edge runs remain unsupported.

For every metric, average eligible joints/timestamps within a hand, average
available hands within each recording, then average recordings equally. Apply this
same rule to validation selection and final summaries. Provide per-recording,
per-hand, per-subject and per-object results. Use paired 95% bootstrap intervals
for differences against linear interpolation, resampling recordings with both
hands together, 2,000 replicates, seed 42. The small number of test subjects limits
population-level conclusions; intervals are conditional on the observed corpus.

## 11. Metrics and robustness analysis

| Metric | Definition | Unit |
|---|---|---|
| MPJPE20 | Mean Euclidean error over 20 non-wrist joints | mm |
| Fingertip MPJPE | Mean error at the five fingertips | mm |
| PCK | Percentage of non-wrist errors ≤5/10/20/30/50 | % |
| Velocity error | Mean Euclidean difference of predicted and GT first differences divided by Δt | mm/s |
| Acceleration error | Mean Euclidean difference of second differences divided by Δt² | mm/s² |
| Bone-length error | Mean absolute predicted-versus-GT length difference over 20 edges | mm |
| Bone variation | Temporal standard deviation per bone, averaged over edges; also report GT variation | mm |
| Coverage | Valid complete-hand outputs / finite complete-GT frames before track QA | % |

Use Δt=1/30 s. Calculate metrics on assembled sequences after reversing coordinate
scaling. Exclude stencils crossing invalid GT or unsupported output. Bone variation
alone is not anatomical accuracy and must be interpreted with bone-length error.
Report positional and temporal outcomes separately, including failures and tradeoffs.

Additionally transform wrist-relative vectors with the synchronized camera rotation
into world-relative orientation and compute velocity/acceleration errors there.
Camera translations cancel under wrist subtraction. Extrinsics are evaluation-only
and do not create a different model input or training objective.

Stratify by subject, object, hand, joint/finger, supported gap length, detector
confidence and apparent motion speed. Define confidence/speed tertiles from the
training partition only. Optional physical-occlusion analysis requires audited
object/hand occlusion annotations with an explicit known-visibility indicator.
Out-of-frame status and unknown visibility must not be labelled physical occlusion.
Synthetic masking, real detection failure and physical occlusion remain distinct.

## 12. Qualitative assessment, output and reproducibility

Export each recording as left/right ordered arrays of shape T×2×21×3 in metres and
original handedness. Include raw camera-space predictions, raw and initialized
wrist-relative coordinates, refined wrist-relative coordinates, original wrist
translation, hand confidence, per-joint availability, complete-output validity,
reconstruction masks, frame numbers, timestamps and model/preprocessing metadata.
Unsupported refined poses are NaN; finite initialization does not imply validity.

Generate synchronized RGB videos and interactive 3D comparisons for classical and
learned methods. Preserve original frame labels and show detected, reconstructed
and unsupported status. For display only, place wrist-relative refinements at the
original detector wrist, interpolated over supported gaps. Label this translation
explicitly and do not attribute global wrist errors or corrections to the refiner.
Choose examples by declared object/motion/gap criteria and include failure cases.

Retain study histories, trial parameters/scores, selected configurations, final
checkpoints, epoch histories, eligibility counts and per-recording metric tables.
Record any reduced epoch/trial budgets used for development. Smoke tests validate
execution and are not experimental evidence. Report scientific findings only after
preparing the intended corpus, completing the declared validation search and
controlled comparisons, and evaluating the fixed models on the test partition.

## 13. External occlusion labels and balanced-training comparison

Derive separate per-joint object and opposite-hand occlusion proxies by casting a
camera-origin ray toward each GT joint against the synchronized external meshes.
Articulate the object using ARCTIC's mesh part labels (0=top, 1=bottom) and negative
z articulation axis before global and camera transformations. A nearest positive
hit more than 1 mm before the target indicates external occlusion. A hit within
±1 mm of target depth is ambiguous. Missing/invalid geometry remains unknown per
source. A known positive source establishes external occlusion even if the other
source is unknown; declaring externally clear requires both sources known.
Out-of-frame joints are separate. These internal-joint depth proxies do not
measure self-occlusion, which requires a validated surface-based method.

Cross known external occlusion with detector availability for clear/detected,
occluded/detected, clear/missing and occluded/missing evaluations. A hand frame is
occluded if any non-wrist joint has a known external blocker, and clear only if
all non-wrist joints are known externally clear and in frame. Report independent
object/other-hand strata and per-source unknowns. For fully known in-frame hands,
report mild (>0–25%), moderate (>25–50%) and severe (>50%) occlusion by the fraction
of non-wrist joints blocked. Sources may overlap. Retain overall scores and counts
for every stratum; no physical-occlusion label changes primary eligibility.

Test one controlled training change with the already validation-selected model
configuration held fixed: optional occlusion-balanced window sampling. Classify
central supervised windows as clear, mixed (<50% of known eligible frames
occluded), predominantly occluded (≥50%), or unknown/unsupported. Mix uniform
sampling with inverse-group-frequency sampling at equal weight, cap any window's
weight at 3, and sample the same number of windows per epoch with replacement.
Align labels with any temporal reversal. Labels determine training sampling only,
never model features, target validity, inference support or validation sampling.

Compare uniform and balanced training with the same seed, optimizer, architecture,
loss weights and stopping rule. Prefer balanced sampling only if validation
results justify it; report regressions and do not select on test strata. Do not
automatically remove an estimator prediction just because geometry labels its
joint occluded. Geometry is annotation privilege, not inference-time information.
