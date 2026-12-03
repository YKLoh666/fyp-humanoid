# Models and training

`model/tcn.py` contains the learned models; `train.py` handles training and
halo-based sequence inference. All models are trained from scratch on actual
WiLoR predictions paired with ARCTIC GT. WiLoR remains frozen.

## Shared preprocessing

Subtract each input pose’s own wrist and each target’s own wrist. Mirror left x
coordinates into a right-hand convention, preserve hand size and multiply metres
by 10. No fixed-skeleton projection, rotation fitting or scale fitting is used.
Input real detections require all 63 coordinates to be finite. GT validity remains
per-joint, provided its wrist is valid. GT validity and GT visibility are not input
features. Hand-level confidence is zero when the hand is unavailable.

Linear interpolation is per joint. Internal inputs remain finite even when no
output can be supported. An interior missing run is supported only when its length
is at most 10 and both surviving anchors are within the chosen radius of that
frame. Leading/trailing runs are unsupported. Offline interpolation can access
farther anchors; only the learned network has a bounded receptive field.

## MK-TCN

Linear(85,128), four residual temporal blocks with a single kernel-3 convolution
at dilations 1,2,4,8, per-timestep LayerNorm, GELU and dropout 0.1, followed by
Linear(128,60). The output head is zero initialized. Its residual corrects the 20
non-wrist joints; the wrist stays zero. Default parameter count: 216,892.

The 85 features are coordinates (63), joint availability (21), confidence (1).
Disabling mask/confidence zeroes those channels to keep architecture size fixed in
controlled ablations. `vanilla_tcn` instead has a genuine 63-channel input layer
and position loss only.

## SmoothNet adaptation

The coordinate-wise temporal MLP follows the structure of the
[official SmoothNet source](https://github.com/cure-lab/SmoothNet/blob/main/lib/models/smoothnet.py):
temporal encoder, three residual MLP blocks, temporal decoder, shared across
coordinates. This implementation predicts one centre timestamp per sliding window,
uses `hidden` from the shared config (default 128), residual bottleneck `hidden/2`
and the configured dropout (default 0.1). It has no external coordinate residual
or zero-initialized output head. It is an explicitly adapted, independently trained
baseline, rather than the published pretrained model/default-width configuration.
Its CLI training objective is position plus the configured acceleration term.

## Context and optimization

For receptive field R and supervised length S, input length is S+R−1. Defaults:
R=31, S=31, input=61, stride=5. Genuine recording boundaries replicate coordinates
and zero padded availability/confidence. Padded targets are excluded. All losses
and their temporal stencils lie within the central supervised region.

The default loss is masked coordinate L1 position + 0.5 velocity + 0.25 acceleration
+ 0.5 GT bone-length error. Differences use scaled coordinates per frame during
training. Invalid GT is sanitized before arithmetic; edges and temporal stencils
require every participating joint/time to be valid and supported.

AdamW: learning rate 0.001, weight decay 0.0001, batch 64, clipping 1.0, at most
100 epochs, early stopping patience 15. ReduceLROnPlateau uses validation MPJPE20,
patience 5, factor 0.5, minimum LR 1e-6. Seed 42. Selection averages eligible hands
within each recording, then averages recordings equally, matching evaluation.

Augmentation is disabled for the first default run. Enable it for the controlled
comparison: independent joint masking, short finger/hand gaps, Gaussian noise and
temporal reversal. Corruption precedes interpolation; masks, confidence and support
are recomputed. With `noise_mm: 0`, the CLI derives noise from 10% of the training
median joint error, clipped to 1–5 mm. No validation/test errors set its severity.

Fully convolutional and halo-chunk inference return one prediction per timestamp.
Tests compare them with centre-frame sliding inference using nonzero learned heads
at receptive fields 15,31,63. No overlap averaging is needed.

## Automated search and final training

`03_tune_baseline.py` runs validation-only Optuna searches for classical settings.
`04_train_models.py` tunes all three learned architectures and saves each selected
configuration before fresh final training. `05_evaluate.py` discovers their final
checkpoints and prints the report also saved as `summary.txt`. See the root
[METHODOLOGY.md](../METHODOLOGY.md) for exact search spaces and selection rules.
The research specification is separate from repository audit/development findings.
