# Experiment protocol

## Question
Does a learned temporal refiner reduce error, jitter and gap error of WiLoR hand trajectories on egocentric video
more than classical filtering, on subjects it was not trained on?

## Data and splits
- ARCTIC ego view (view 0), one `.npz` per sequence from `scripts/01`.
- Subject-level split, frozen in `work/splits.json` on first run: train s01 s02 s04 s06 s07 s08, val s09, test s05 s10.
  (ARCTIC's own test subject s03 has hidden labels and is absent locally.)
- Sequence QA (no GT): hand-sequences with fewer than 50 detected frames are excluded.
- Dev = train + val. Everything that is chosen (classical parameters, epochs, model variant) uses dev only.
  The test subjects are evaluated once (`04_evaluate.py --split test --final`; a lock file blocks reruns).

## Ladder (each row reported with sequence-bootstrap CIs and paired differences)
| Row | Method |
|---|---|
| raw | WiLoR output, gaps left empty (scored on observed frames only) |
| hampel_linear | Hampel outlier gate on the wrist + linear interpolation |
| hampel_linear_savgol | + Savitzky-Golay smoothing |
| kalman_rts | constant-velocity Kalman filter with innovation gate + RTS smoother |
| fc | learned window-FC refiner |
| transformer | learned bidirectional transformer refiner |

Learned models take the interpolated trajectory plus confidence/box/crop-angle features and predict a residual; the
output layer is zero-initialised, so an untrained model equals linear interpolation.

## Tuning the classical baselines
Optuna TPE over continuous ranges (`tuning.SPACES`), objective = mean per-sequence MPJPE (cm) over all scored frames,
computed on a stratified subsample of dev hand-sequences; the winner is re-scored on all dev data and compared with the
defaults. Row 2 (Hampel + Savitzky-Golay) reuses row 1's tuned gate and tunes only the smoother, so the difference
between the rows isolates the smoothing gain. A parameter ending within 3% of its range bound is reported and means the
range should be widened.

## Scoring groups (the source of a gain stays visible)
- `obs`: observed frames with raw wrist error <= 8 cm. Smoothing gain: MPJPE, wrist error, jitter, acceleration error.
- `out`: observed frames with raw wrist error > 8 cm. Outlier correction. (Membership uses GT on the RAW prediction,
  so it is identical for every method.)
- `gap`: undetected frames where the GT wrist is inside or within 10% of the image. Split by gap length
  (1-5, 6-15, 16-30, 31+). Frames with the hand far out of view are never scored.
- Retargeting-facing: thumb-index aperture error, thumb-to-fingertip distance error, wrist jitter of the filled path.

## Training signal
Windows of 64 frames from the training subjects with synthetic corruption applied to the INPUT only: 0-2 random gaps of
1-30 frames and, with probability 0.3, one 2-6 frame outlier run of 5-15 cm. Targets are ARCTIC GT. Natural gaps
count in the loss only where the hand is in or near view and between the first and last detection (nothing is extrapolated). Loss: masked MPJPE + `acc_weight` x GT-relative acceleration
error (docs/MODELS.md). Optional: pretraining on masked ground truth, and mask-token input for gap frames.

## Known limits (state them in the paper)
- The refiner cannot fix a per-demonstrator hand-size bias: WiLoR predicts almost the same hand size for everyone, so
  depth scale errors pass through every method equally.
- Gaps with the hand out of view are not recoverable and are not scored.
- Training and test data come from one camera and one set of tasks; transfer to other cameras is untested.
- GT is itself a MANO fit with its own error floor.