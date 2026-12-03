# Egocentric hand motion refinement

Supervised temporal refinement of frozen WiLoR predictions using ARCTIC egocentric
(view 0) videos. The output is a metric, wrist-relative 21-joint hand sequence.
Global wrist translation and robotic retargeting are outside this project’s scope.

## Setup

```bash
uv sync --group dev
```

Python 3.10 is required. Set `ARCTIC_ROOT`, `MANO_DIR` and `WORK_DIR` if the data,
MANO models or working directory are outside the default paths in `config.py`.
Dataset extraction needs the WiLoR models; overlays need FFmpeg. Existing detection
caches are retained in `work/dets/`.

## Workflow

The numbered scripts share the same configuration and training/evaluation functions.
Each script’s `--help` lists its options.

```bash
# Inspect videos and build paired camera-space data.
uv run scripts/01_build_dataset.py --dry-run
uv run scripts/01_build_dataset.py --cap 12 --shards 1
uv run hand-motion audit --output work/refinement/audit

# Optuna: 20 validation trials per tunable classical method.
uv run scripts/03_tune_baseline.py --trials 20

# Optuna: 20 trials per architecture, then freeze settings and retrain each winner.
uv run scripts/04_train_models.py --config configs/default.yaml --trials 20

# Evaluate the selected methods; results are printed and saved under work/results/eval.
uv run scripts/05_evaluate.py --split test

# Inspect validation instead, without using test performance to select settings.
uv run scripts/05_evaluate.py --split val --output work/results/eval_val

# Optional qualitative comparison for a validation recording.
uv run hand-motion visualise --split val --sequence s07/scissors_grab_01 --checkpoint work/refinement/models/mk_tcn/best.pt --checkpoint work/refinement/models/vanilla_tcn/best.pt --checkpoint work/refinement/models/smoothnet/best.pt --filters work/refinement/baselines/filters.json --output work/refinement/visualisation
```

Script 03 saves `work/refinement/baselines/filters.json`, parameter-selection details,
Optuna studies/trial tables, and validation metrics. Raw, linear and Hermite/SLERP
have no free parameters; moving-average window and Savitzky–Golay window/order
are selected by validation recording-macro MPJPE20.

Script 04 tunes **MK-TCN, vanilla TCN and adapted SmoothNet** by default. Use
`--models mk_tcn` to run one architecture. Each trial and final training run uses
up to 100 epochs with early stopping patience 15; `--epochs`, `--patience` and
`--batch` explicitly override those values. The default configuration is included
as the first trial when it belongs to the search space. Settings are written to
`work/refinement/models/selected/<model>.yaml` before fresh final training.
Final checkpoints are `work/refinement/models/<model>/best.pt`; `best_model.json`,
`best.yaml` and `best.pt` at the model root identify the validation winner. Selected parameters are persisted before final retraining on training subjects;
validation remains available for model selection and early stopping.

Script 05 discovers those three final checkpoints and the saved classical settings.
Use `--models-dir`, repeat `--checkpoint`, or supply `--filters` for other runs.
`--classical-only` evaluates the classical ladder alone. It saves metric CSVs,
coverage, per-subject/object/recording results, paired intervals, evaluation metadata
and **`summary.txt`**, and prints the same report to the terminal.

Studies resume with the same recording lists, config and search space. Completed
final training is reused; incomplete final directories are not overwritten. Use a
new output directory if changing a finalized search or its budget/selection. The
reported winner has the lowest validation MPJPE found within the stated trial budget.

YAML overrides `RefinementConfig` defaults. Set `augmentation: true` for the
augmentation comparison; zero `noise_mm` then selects severity from training data.
Use `uv run hand-motion train --config <ablation.yaml> --output <new-run>` for a
fixed-configuration run without tuning. Loss weights and `use_mask` /
`use_confidence` implement controlled ablations. Keep these settings fixed across
an ablation ladder rather than retuning every row.

## Add external occlusion annotations

```bash
uv run hand-motion annotate --output work/occlusion
```

This enriches existing paired files with separate object/other-hand occlusion,
unknown/ambiguous and out-of-frame labels, without rerunning WiLoR or replacing
predictions/GT. Inspect `work/occlusion/previews/index.html` for projected geometry
and colored GT labels, then rerun evaluation to generate `occlusion.csv` and
`occlusion_counts.csv`. The results notebook includes the new breakdowns.
The labels measure external-mesh blocking of internal-joint rays, not self-visibility.

For the controlled sampling comparison, use `hand-motion train` with the same
selected configuration, add `--occlusion-balanced`, and choose a new output directory.
Keep all other settings fixed. GT geometry labels affect training sampling only;
the 85-dimensional input and inference procedure stay the same.

## Read results visually

Open [notebooks/02_results.ipynb](notebooks/02_results.ipynb) and run all cells.
Set `RESULTS_DIR` in the first code cell to the evaluation folder you want to
inspect (default: `work/results/eval`). The notebook includes compact comparison
tables, accuracy/motion plots, gap-length breakdowns, paired differences, coverage,
per-subject results, PCK curves and validation training curves. `SUBSET` selects
common, detected or native support; these comparisons keep their own eligibility.

The notebook also writes **`<evaluation-folder>/report.html`**, a self-contained
report with embedded figures, and individual PNGs under `figures/`. The HTML can be
opened without Jupyter or internet access. The `.py` companion uses notebook cell
markers for VS Code/Jupytext. No model retraining is required.

## Layout

| Files | Responsibility |
|---|---|
| `scripts/01_build_dataset.py`, `scripts/02_check_raycast.py` | Retained extraction and geometry diagnostics |
| `arctic/`, `build.py`, `extract.py`, `wilor_infer.py`, `geometry.py`, `visibility.py` | ARCTIC/MANO/WiLoR extraction and cache reuse |
| `config.py`, `configs/default.yaml` | Paths, fixed subject split and refinement settings |
| `data.py`, `audit.py` | Paired recordings, provenance audit, preprocessing and halo sampling |
| `model/tcn.py`, `losses.py`, `train.py` | MK-TCN, learned baselines, masked losses and training/inference |
| `metrics.py`, `evaluate.py` | Classical baselines, sequence metrics, coverage and NPZ export |
| `tuning.py`, `cli.py`, `viz.py` | Shared Optuna searches, command entry points, HTML and video |
| `tests/test_refinement.py` | Geometry, masks, losses, support, inference equivalence and export tests |

## Data and protocol

Train subjects: **s01, s02, s04, s06, s08**. Validation: **s07**. Test:
**s05, s10**. Excluded: **s03, s09**. The test subjects have prior exploratory
exposure and are not an untouched holdout.

Paired files are `work/seqs/<subject>/<sequence>.npz`. They contain
`{left,right}_pred_cam`, `{left,right}_gt_cam` (T × 21 × 3, metres),
`{left,right}_pred_conf`, camera rotations/intrinsics, original `frame_indices`,
`annotation_indices`, timestamps and JSON `meta`. Annotation indices are RGB
filename indices minus the subject’s ARCTIC `ioi_offset`; array index is not the
original frame number. Schema 5 verifies this mapping and records per-source occlusion knowledge.
Earlier paired files can be enriched with the annotation command. Incomplete predictions are
unavailable; unsupported exported refinements are NaN.

The default MK-TCN has 216,892 parameters and a 31-frame receptive field. Training
uses 61-frame inputs and supervises the central 31 frames. Inputs have 85 channels:
63 initialized coordinates, 21 availability flags and one hand-level confidence.
GT visibility never enters the model. Offline interpolation may use observations
beyond the network’s receptive field.

See [methodology](METHODOLOGY.md), [model details](docs/MODELS.md),
[evaluation protocol](docs/PROTOCOL.md) and [implementation findings](docs/IMPLEMENTATION_NOTES.md).
The refactor was checked on seven repaired paired recordings; it does not establish
full-dataset performance or replace final training and evaluation.

```bash
uv run pytest -q
```
