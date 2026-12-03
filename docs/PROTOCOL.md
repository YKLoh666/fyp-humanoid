# Evaluation protocol

ARCTIC egocentric view 0, 30 Hz. Train s01/s02/s04/s06/s08, validation s07,
test s05/s10; s03/s09 excluded. All new choices use training and validation data.
Earlier exploratory work used the test subjects; disclose that exposure.

## Comparisons

Raw WiLoR is evaluated on detected frames. Linear interpolation, Hermite/SLERP,
centred moving average and Savitzky–Golay are wrist-relative classical baselines.
Optuna selects moving-average odd windows 3–31 and Savitzky–Golay odd windows
5–31 / polynomial order 2–4 on s07 using recording-macro MPJPE20 (20 trials per method). Learned baselines are adapted SmoothNet and a
coordinate-only, position-loss residual TCN. The proposal is MK-TCN.

Use the same splits, initialization and eligibility. Ablations progressively enable
velocity, acceleration, bone loss, availability and confidence through YAML
settings. Compare augmentation off/on separately. Establish the default before
limited Optuna tuning of receptive field, hidden width, LR, dropout and applicable
loss weights for each architecture. Freeze each winner before fresh final training;
select an overall winner on validation only. The default is 20 trials per architecture.
Keep the central supervised length fixed at 31 across receptive fields.

## Eligibility and coverage

Tracks with fewer than 50 complete detections are excluded from model training and
accuracy summaries. Coverage denominators include those tracks. Coverage counts
finite-GT frames (all 21 joints), without a GT image-border filter; such a filter
would exclude potentially recoverable detector failures and is not required by
the implementation handoff. GT-based physical visibility is an optional reporting
stratum, never an input or a support rule.

Input availability comes from predictions alone. Native support uses the model’s
own radius; a gap must be interior, at most 10 frames, with both anchors within
that radius. Common support uses radius 7, shared by receptive fields 15/31/63.
Unsupported leading/trailing/long gaps remain unsupported even if internal
interpolation supplies finite values. Report native support and coverage separately.

Compare every method against raw on the same `detected` subset. Compare refiners
on `common`, `gaps`, and gaps of 1–3/4–5/6–10 frames. `native` reports model-specific
support. Confidence and motion-speed strata use training-defined tertiles.
Physical occlusion rows require an explicit known-visibility mask; unknown
visibility is not verified non-occlusion. Synthetic masking is a training
augmentation and must not be labelled physical occlusion.

## Metrics and aggregation

Metrics are computed on assembled sequences at metre scale and reported as:
MPJPE20 and fingertip MPJPE in mm, PCK5/10/20/30/50 in percent, velocity error in
mm/s, acceleration error in mm/s², GT bone-length error/temporal variation in mm,
and valid-output coverage. No rotation/scale fit or fixed bone projection is used.
Temporal stencils require every participating output/GT to be valid.

Camera rotations additionally transform wrist-relative vectors into the world
frame for world-relative velocity/acceleration errors. They are evaluation-only.
Wrist subtraction alone does not remove egocentric camera rotation.

Compute each hand’s eligible joint averages, average available hands within each
recording, then average recordings equally. Use the same rule for checkpoint
selection. CSV outputs retain track, recording, subject, object and subset results.
Paired 95% intervals resample recordings (both hands together), relative to linear
interpolation. Two test subjects and few real gaps limit the strength of conclusions.
The CLI reports accuracy and temporal fidelity separately; lower acceleration
error alone does not establish better positional reconstruction.

## Exports and qualitative comparison

NPZ arrays use T × 2 × 21 × 3 (left, right), metres and original handedness.
Save raw camera/relative, initialized relative, refined relative, confidence,
availability, output/reconstruction masks, original frame indices, timestamps and
model/preprocessing metadata. Refined unsupported outputs are NaN. Initialization
is explicitly finite internal data and does not imply output validity.

HTML and MP4 show GT, classical methods and supplied learned checkpoints. Original
frame labels and detected/reconstructed/unsupported status are preserved. For
RGB visualization only, refiners use the detector wrist, interpolated over
supported gaps. This display translation is not refined or evaluated as a model
output. Camera-space overlays therefore retain global detector wrist errors.
