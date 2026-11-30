# fyp_humanoid

Temporal refinement of WiLoR hand trajectories on ARCTIC egocentric video: denoising, outlier correction and gap
filling, so the output is usable as a demonstration for motion retargeting. The refiner is trained and scored against
ARCTIC GT and compared with a ladder of classical baselines.

## Install

```bash
pip install -e ".[dev,tune]"         # core: numpy, scipy, pandas, torch, tqdm; dev: pytest; tune: optuna
pip install -e ".[pipeline]"         # opencv, smplx, plotly (dataset building and visualisation)
pip install wilor-mini               # WiLoR inference (only needed by scripts/01)
```

Paths: `ARCTIC_ROOT` (the folder holding `raw_seqs/`, `cropped_images/`, ...), `MANO_DIR`, `WORK_DIR` environment
variables, or the `--data-root / --mano-dir / --work-dir` flags.

## Workflow

| Step | Command | Output |
|---|---|---|
| 1. Extract | `uv run scripts/01_build_dataset.py --dry-run` then `--cap 12` (add `--shard i/m` to parallelise) | `work/seqs/sXX/<seq>.npz`, `work/index.csv` |
| 2. Tune classical baselines (dev subjects only) | `uv run scripts/02_tune_baselines.py` (Bayesian search; `--search grid` for the old grid) | `work/baselines.json`, `work/results/baseline_*.csv` |
| 3. Train refiners | `uv run scripts/03_train.py --model fc` / `--model transformer` (options: `--acc-weight`, `--gap-mode mask_token`, `--pretrain-steps`, `--fc-hidden`; see docs/MODELS.md) | `work/models/*.pt` |
| 4. Evaluate | `uv run scripts/04_evaluate.py --split val --models work/models/*.pt` | `work/results/table_val.txt`, CSVs |
| 4b. Baselines on all dev subjects | `uv run scripts/04_evaluate.py --split dev` | `work/results/table_dev.txt` (learned models would be optimistic here) |
| 5. Final test (once) | `uv run scripts/04_evaluate.py --split test --final --models ...` | `work/results/table_test.txt`, lock file |
| 6. Inspect | `uv run scripts/05_visualise.py --seq s09/box_use_01 --methods raw kalman_rts` | HTML viewer + H.264 overlay |

Step 1 runs a speed benchmark first and prints the estimated time; a tqdm bar shows the live ETA. It is resumable:
finished sequences and cached detections are skipped.

## Layout

```
src/fyp_humanoid/
  config.py          Config (extraction, splits, paths) and TrainConfig (model/training)
  constants.py       joint order, ARCTIC -> OpenPose map, MANO tip vertices
  arctic/            discovery.py (folder structure, sequences, subject split) and gt.py (MANO -> joints)
  wilor_infer.py     WiLoR-mini wrapper with read-ahead and slim outputs
  geometry.py        crop camera -> ego camera (K, box_scale, crop-ray rotation), frame conversion
  extract.py         detections -> per-hand arrays
  build.py           per-sequence builder, time estimate, resumable run
  diagnostics.py     per-sequence extraction statistics
  data.py            Sample, QA rule, windows with synthetic gaps/outliers
  baselines.py       Hampel gate, interpolation, Savitzky-Golay, Kalman + RTS, grid search
  tuning.py          Optuna TPE search: continuous ranges, stratified subsample, parallel, early stopping
  models.py          window-FC and transformer refiners (zero-initialised residual heads)
  train.py           training loop, overlap-add inference, checkpoints
  evaluate.py        scoring groups, retargeting metrics, sequence-level bootstrap
  ladder.py          builds and runs the full set of methods
  viz.py             Plotly comparison viewer, H.264 overlay video
scripts/             01 build, 02 tune, 03 train, 04 evaluate, 05 visualise
tests/               unit tests plus an end-to-end smoke test of scripts 02-04 on fake data
notebooks/           exploration in percent-script format
docs/                experiment protocol
third_party/arctic   The arctic dataset repository with data folder
```

## Data format (`work/seqs/<subject>/<seq>.npz`)

Index `i` is frame `i`. Camera frame is the ARCTIC ego camera (x right, y down, z forward), metres, OpenPose-21 order.
Missing hands are NaN. For each side `left_` / `right_`:

| Key | Shape | Meaning |
|---|---|---|
| `pred_cam`, `pred_world` | (T,21,3) | WiLoR joints with the validated geometry (`K_ego`, box_scale 2.5, crop-ray rotation) |
| `gt_cam`, `gt_world` | (T,21,3) | ARCTIC GT joints from MANO |
| `valid` | (T,) | hand detected |
| `conf`, `box`, `crop_angle`, `n_cands` | (T,), (T,4), (T,), (T,) | detection features (no GT) |
| `kp_root`, `hand_pose`, `global_orient`, `betas` | | WiLoR outputs (`hand_pose` is absolute; GT `gt_pose_abs` = pose + hand mean) |

Shared: `cam_R`, `cam_T` (world-to-camera, per frame), `K`, `meta` (JSON: subject, sequence, split, config, warnings).

## Evaluation design

See `docs/PROTOCOL.md`. In short: scoring is split into observed / outlier / gap frames (gaps by length, never frames
where the hand is far out of view); all classical parameters are tuned on dev subjects; the test subjects run once.