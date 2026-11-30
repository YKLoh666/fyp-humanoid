# The two refiner models, how they train, and the options

Code: `src/fyp_humanoid/models.py` (networks), `losses.py` (loss), `train.py` (training and inference), `data.py`
(windows and synthetic corruption). Run: `scripts/03_train.py`.

## What a model does
It takes a 64-frame window of ONE hand (21 keypoints x 3 = 63 numbers per frame, camera frame, metres) with gaps,
spikes and jitter, and returns a cleaned window. Windows are combined along the sequence by overlap-add with
triangular weights (`refine_sample`).

`output = anchor + head(...)`, and the output layer is zero-initialised, so an untrained model returns exactly its
anchor. Training can only move away from that starting point.

## What goes in (70 numbers per frame)
| columns | meaning | source |
|---|---|---|
| 0-62 | keypoints minus the window's mean wrist position (shape and relative motion; absolute depth/location removed), x10 inside the network | WiLoR; gaps filled by linear interpolation |
| 63 | observed flag: 1 = detected, 0 = gap | detections (and synthetic gaps in training) |
| 64 | detector confidence | WiLoR's hand detector, score of the chosen box |
| 65, 66 | box centre x, y / image size | same box |
| 67 | box width / image width | same box |
| 68 | crop angle / 30: angle between the optical axis and the ray through the box centre (a function of 65, 66) | `geometry.crop_angle_deg` |
| 69 | number of candidate detections for that hand side / 3 | `extract.py` |

A missing frame (real or synthetic) has columns 64-69 equal to zero. (Before this was enforced, synthetic gaps kept the
hidden frame's box and confidence, which told the network where the hand was inside the gap, in training only.)

## The networks
- **FC** (`FCRefiner`): flatten the window (64 x 70 = 4480) -> [Linear(hidden) -> LayerNorm -> GELU -> Dropout] x layers ->
  Linear(64 x 63). Every output value can depend on every input value. Default hidden = 128, 2 layers.
  *The "frozen FC" problem (found on synthetic data, not yet confirmed on real data).* With the acceleration loss on, batch 32
  and no normalisation, the FC ended exactly at its starting point (residual ~0.03 cm, validation identical to interpolation),
  even after 1500 steps or at 10x the learning rate. What was measured: the acceleration gradient is ~2.6x larger and
  noisier than the position gradient (its size does not shrink as the jitter shrinks, being a non-squared norm), so with
  small batches it swamps the coherent position signal; and without LayerNorm the activations entering the zero-init output layer
  were tiny (RMS 0.004-0.04). Fixes that worked there: batch 128 (MPJPE 1.64 -> 1.47 cm), plus LayerNorm (-> 0.81 cm), plus the
  loss ramp. Remaining limitation: that FC improved position but not jitter (accel 1.93 vs 1.84 for interpolation); a
  128-wide hidden layer is probably too narrow to carry per-frame noise (width 2048 did reduce jitter), whereas SmoothNet applies
  one small FC per coordinate channel. Check `|res|` and `val accel` in your logs.
- **Transformer** (`TransformerRefiner`): each frame is a token (Linear 70 -> 128 + learned position embedding),
  2 pre-norm encoder layers (4-head self-attention, FFN 128-512-128, no mask), then LayerNorm -> Linear -> GELU ->
  Linear(63). Same weights for every frame; attention lets a frame read the informative frames on either side of a
  gap. ~0.44M parameters.

## Training
1. (optional) **Pretraining on masked ground truth** (`--pretrain-steps N`, a maximum): windows made from the GT
   trajectories themselves (GT wrist in/near view = detected, otherwise missing), random gaps hidden, no outliers,
   target = GT. Teaches what hand motion looks like and how to fill gaps, without WiLoR's errors. The weights for the
   detector features (columns 64-69) are set to zero first because those inputs do not exist for GT.
   Early stopping (same patience as fine-tuning) is judged on the same task: held-out masked GT of the validation
   subject, compared with interpolation there. It is deliberately not judged on WiLoR detections, which the model has not
   been trained on yet. If pretraining never beats its starting point on that task, it changes nothing.
2. **Fine-tuning** on the real WiLoR detections of the training subjects, as they are (real gaps, real outliers; targets
   are GT), validated on the real WiLoR detections of the validation subject. Add `--synthetic` to also inject synthetic
   gaps (1-30 frames, interior only) and outlier runs (2-6 frames, 5-15 cm) into the training input. AdamW, cosine schedule,
   batch 128. The acceleration weight ramps from 0 to `acc_weight` over the first 30% of steps (`--acc-ramp`).
   Early stopping on the validation objective below; the best weights are restored. The model entering fine-tuning is the
   first candidate, so the result is never worse on validation than where fine-tuning started.

## No extrapolation
No method creates frames before the first or after the last detection of a hand: baselines and learned models return NaN
there, and those frames are never scored (`loss_ok`) or trained on. Inside a window, frames outside the window's own first/last
observed frame are not trained on and not used at inference (that would be one-sided extrapolation); synthetic gaps always leave
an observed frame on each side. A frame between detections that no window can see from both sides (a gap longer than a window)
gets the linear interpolation instead.

## Loss (`losses.py`)
`loss = MPJPE + acc_weight * acceleration error` (default `acc_weight = 1`), both in metres, over scored frames only
(GT finite, GT wrist in/near view, not padding).
- MPJPE: mean over joints of the Euclidean distance to GT.
- Acceleration error: mean over joints of `|a_pred - a_gt|` where `a_t = x[t+1] - 2 x[t] + x[t-1]`, on frames whose
  neighbours are all scored. Because the second difference is linear, this equals the second difference of the position
  error: a constant or steadily drifting bias costs nothing, only jitter does. It is relative to GT, so real motion is not
  penalised. (The evaluation metric `accel_err` is the wrist-only version on observed frames.)
- Why: MPJPE alone barely rewards smoothing, since noise is small next to the systematic bias (Savitzky-Golay cuts
  jitter ~4x at no MPJPE cost). SmoothNet uses the same pair of terms; they also report a position/smoothness trade-off,
  so sweep `acc_weight`.

## Gap handling: `--gap-mode`
- `interp` (default): the model sees the interpolated trajectory in gaps; anchor = interpolation. Everything learned is
  a correction on top of linear interpolation.
- `mask_token`: gap frames are replaced by one learned vector (the observed flag is 0); anchor = detections on observed
  frames and 0 in gaps. The model must predict the in-between frames itself, with no interpolation prior. An untrained
  model therefore collapses the hand in gaps, and any learning improves on that; compare with `interp` to see whether
  the interpolation prior helps or biases.

## Experiments (keep one factor different per run)
```
uv run scripts/03_train.py --model transformer                       # position + acceleration loss
uv run scripts/03_train.py --model fc
uv run scripts/03_train.py --model fc --pretrain-steps 1000          # + masked-GT pretraining
uv run scripts/03_train.py --model transformer --gap-mode mask_token # mask-token input
uv run scripts/03_train.py --model transformer --pretrain-steps 1000 # pretraining is available to both models
uv run scripts/03_train.py --model transformer --acc-weight 0        # ablation: no acceleration term (also 0.3, 3)
uv run scripts/03_train.py --model fc --fc-hidden 1024               # FC width check
uv run scripts/03_train.py --model transformer --synthetic           # add synthetic gaps/outliers to fine-tuning input
uv run scripts/03_train.py --model fc --acc-weight 0                 # if the FC is still frozen with the loss on, compare this
```
Checkpoints are named by variant (e.g. `fc-pre1000_acc1_vals09_seed0.pt`), so runs do not overwrite each other.
Read the log lines: `|res|` near 0 means the model is not moving away from its anchor; `val` is MPJPE (cm), `accel` the
acceleration error, `objective` the quantity early stopping uses, compared with the interpolation baseline on the same
windows. During pretraining the stopping metric is masked GT of the validation subject and the WiLoR validation is
shown after `||` for monitoring only.