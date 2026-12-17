# Reproduce the study

Run from the repository root. Install the locked environment with `uv sync --locked --group dev`. Obtain ARCTIC and licensed MANO assets through their upstream access procedures. Defaults are `third_party/arctic/data/arctic_data/data` and `third_party/arctic/data/body_models`. Override them with `ARCTIC_ROOT` and `MANO_DIR`. `WORK_DIR` defaults to `work`.

## Data

The paired dataset uses camera coordinates, OpenPose-21 order and 30 Hz. Keep `work/dets/`, `work/seqs/`, `work/index.csv` and `work/splits.json`. The split contains 231 training recordings, 34 validation recordings from s05 and 36 test recordings from s06. Configuration and stored pair metadata must agree. s03 has no local GT.

```bash
.venv/bin/python scripts/pipeline/01_build_dataset.py --cap 0 --cache-only --no-mesh-occlusion
```

This reuses compatible existing pairs and cached WiLoR predictions. A new build uses the study subject split from `Config`. Build logs are under `work/logs/`.

## Tune, train and evaluate

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
.venv/bin/python scripts/pipeline/02_tune_motion.py --trials 20
.venv/bin/python scripts/pipeline/03_train_neural.py
.venv/bin/python scripts/pipeline/04_evaluate.py --split val --output work/study/eval_val
.venv/bin/python scripts/pipeline/04_evaluate.py --split test --output work/study/eval_test
.venv/bin/python -m hand_motion.cli report work/study/eval_test
```

Tuning fits the optional constant-rotation control on training recordings and tunes each smoothing family on s05. Saved parameters are in `work/study/tuning/parameters.json`.

Training fits a root-orientation model and an independent wrist model. The orientation model preserves stabilized articulation and aperture by construction. Each stage evaluates the initializer and uses its declared validation objective. The wrist model centers its training errors and anchors its output to the structured initializer's mean segment position. Assembly uses hand geometry from the orientation model and translation from the wrist model.

Stage weights, selection and history are under `work/study/models/orientation/` and `work/study/models/wrist/`. `work/study/models/policy.json` freezes their hashes, tuned settings, split manifest and recording IDs. Evaluation and export verify these artifacts. Completed stages may be reused only when their settings and cohorts agree. An interrupted stage needs a fresh output directory or removal of its incomplete stage directory before retrying.

Use `--output` for tuning/training and `--parameters`/`--neural-dir` for a separate run directory. Training requires fresh models when settings change. Tuning resumes trials only when its saved search settings agree. A single seed limits replication claims.

## Outputs

| File | Meaning |
| --- | --- |
| `summary.csv`, `summary.txt` | Recording-macro-average results |
| `tracks.csv`, `recordings.csv`, `subjects.csv` | Hand, recording and subject results |
| `paired.csv` | Paired bootstrap differences against the structured initializer |
| `coverage.csv`, `coverage_summary.csv` | Output support before accuracy exclusions |
| `evaluation.json` | Cohort, configurations and checkpoint/policy paths |
| `report.html`, `figures/` | Report rendered from saved evaluation tables |

Primary scores use matching detected frames. `common` includes supported short gaps and `gaps` scores only these interpolated timestamps. Inspect orientation and wrist components as well as the combined method. Checkpoint initialization is a valid outcome and is recorded explicitly.

## Export

```bash
.venv/bin/python -m hand_motion.cli refine --split test --methods refined --output work/study/refined
```

The pipeline needs predictions, confidence, timing, crop geometry and MANO during inference. It uses complete motion segments offline. Camera-space estimates require an additional transform for world-frame use. See [the trajectory archive specification](TRAJECTORIES.md).

## Three-fold subject robustness evaluation

```bash
MPLCONFIGDIR=/tmp/fyp-matplotlib OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -u scripts/pipeline/06_cross_subject.py
```

The fixed assignment uses seed 42 and the nine locally labeled subjects. Each subject belongs to exactly one outer test group. Each fold has five training subjects, one validation subject and three test subjects. The loader assigns fold roles in memory and writes separate fold manifests under `work/cross_subject/`.

| Fold | Training | Validation | Test |
| --- | --- | --- | --- |
| 1 | s04, s06, s07, s08, s10 | s02 | s01, s05, s09 |
| 2 | s01, s02, s07, s09, s10 | s05 | s04, s06, s08 |
| 3 | s01, s04, s05, s08, s09 | s06 | s02, s07, s10 |

Every fold fits its own calibration, runs 20 tuning trials per smoothing family, and trains orientation and wrist models with the fixed final procedure. All three model policies are frozen before outer-test scoring starts. One training seed is used per fold.

Outputs are under `work/cross_subject/`. Its `protocol.json` records assignments, budgets, source hashes and paired-data hashes. Fold directories contain independent tuning, models and reports. The combined `report.html` and `summary.csv` average subjects equally, after averaging recordings within subjects. Combined bootstrap intervals resample subjects. `fold_summary.csv` contains subject-balanced fold averages, and `paired_subjects.csv` labels the bootstrap unit explicitly. In the generic `paired.csv` schema, the `recordings` column counts the resampling units, which are subjects for this combined report.

All subjects contributed to earlier exploratory development. This assessment measures robustness of the frozen procedure across subject groups. It retains that prior-exposure qualification. Its five-subject training cohorts also differ from the seven-subject training cohort of the original study.

## Final artifact layout

Use `work/cross_subject/report.html` and its `figures/` for the main writing evidence. `subjects.csv`, `fold_summary.csv`, `recordings.csv` and `paired_subjects.csv` provide the corresponding tables. Each fold's `eval_test/tracks.csv` and `coverage.csv` hold the complete hand-level and support details. Combined duplicates of these two detail tables were pruned during final cleanup.

The deployment/reference checkpoints, validation and s06 results are under `work/study/`. All frozen protocol dependencies, model selections, training histories, tuning databases and trial tables are retained. Reproduction commands regenerate evaluation outputs from those artifacts and the paired inputs.
