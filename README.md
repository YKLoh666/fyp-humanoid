# Hand-motion refinement

Offline temporal refinement of frozen WiLoR-mini hand-motion estimates. The pipeline combines independently selected whole-hand orientation and wrist-movement corrections on a structured MANO initializer.

[Study methodology](docs/METHODOLOGY.md) specifies the research. [Reproduction](docs/REPRODUCE.md) describes setup and outputs. [Trajectory export](docs/TRAJECTORIES.md) describes downstream input files.

The video-to-hand-sequence API is documented in the [hand motion library guide](docs/LIBRARY.md). It converts video to a typed camera-relative joint sequence and lets callers configure the detector, camera/video processing, refinement method, and model bundle.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/hand_motion/` | Public RGB-video to hand-joint-sequence library API |
| `src/hand_motion/_core/` | Encapsulated implementation: data, refinement, evaluation, demo, and CLI |
| [`scripts/pipeline/`](scripts/pipeline/) | Numbered commands for the canonical study workflow |
| [`scripts/analysis/`](scripts/analysis/) | Supplemental analyses and diagnostic utilities |
| [Script catalog](scripts/README.md) | Purpose and usage of every maintained script |
| `configs/` | Default experiment configuration |
| `tests/` | Automated checks for project code |
| `docs/` | Methodology, reproduction, trajectory and demo guides |
| `notebooks/` | Notebook for rendering an HTML report from saved evaluation results |
| `demo/` | Optional interactive demonstration app |
| `third_party/arctic/` | ARCTIC upstream submodule; obtain its datasets and MANO assets separately |
| `work/` | Local datasets, caches, logs and generated experiment outputs; ignored by Git |
| `data/demo_clips/` | Local sample videos for the optional demo; ignored by Git |

## Demonstrate your own footage

The [Streamlit demo](docs/DEMO.md) supports dataset recordings and your own footage, with all eleven method toggles, projected-joint video, interactive 3D, motion curves and metrics when GT is available. Dataset mode automatically uses the selected subject's held-out fold model. Own footage runs the deployment model without retraining. Run from this repository root.

```bash
uv pip install --python .venv/bin/python -r demo/requirements.txt
.venv/bin/python -m streamlit run demo/app.py --server.address 127.0.0.1
```

Demo outputs are isolated in `work/demo/`. The app processes clips offline in camera coordinates. Supply camera calibration for meaningful placement and depth; uncalibrated footage uses an explicit approximation.

Choose **Calibrate camera** in the sidebar for guided browser-camera calibration, including a camera-source selector, printable checkerboard, capture feedback and a reusable profile with lens-distortion correction.

## Final deliverables

The three-fold subject assessment supplies the main evidence for writing. It tests all nine locally labeled subjects once. Learned orientation improves joint error for all nine subjects while preserving stabilized finger geometry. Additional wrist gains depend on validation selection.

| Deliverable | Location |
| --- | --- |
| Main report and publication figures | [work/cross_subject/report.html](work/cross_subject/report.html) and `work/cross_subject/figures/` |
| Subject and fold results | `work/cross_subject/subjects.csv`, `fold_summary.csv` |
| Paired subject-bootstrap intervals | `work/cross_subject/paired_subjects.csv` |
| Complete recording-level results | `work/cross_subject/recordings.csv` |
| Fold models, tuning records and reports | `work/cross_subject/fold_1/`, `fold_2/`, `fold_3/` |
| Frozen protocol, selections and checks | `work/cross_subject/protocol.json`, `selections.csv`, `checks.json` |
| Deployable models and their frozen policy | `work/study/models/` |
| Deployment-run validation and test evidence | `work/study/eval_val/`, `work/study/eval_test/` |

Per-hand and detailed coverage tables are stored in each fold's `eval_test/` directory. The combined recording and subject tables provide the writing inputs. Source code, tests, locked dependencies, prediction caches and paired data support reproduction. Prior subject exposure and one seed per fold are documented in the methodology.

## Deployment-run split

Train on s01, s02, s04, s07, s08, s09 and s10. Validate on s05 and evaluate on held-out s06. This derives from ARCTIC P2 with s06 removed from training. Official test subject s03 has withheld GT. Prior development exposure makes the subject-separated evaluation exploratory.

## Run

From the repository root with licensed ARCTIC/MANO assets and the project environment installed.

```bash
.venv/bin/python scripts/pipeline/02_tune_motion.py --trials 20
.venv/bin/python scripts/pipeline/03_train_neural.py
.venv/bin/python scripts/pipeline/04_evaluate.py --split val --output work/study/eval_val
.venv/bin/python scripts/pipeline/04_evaluate.py --split test --output work/study/eval_test
.venv/bin/python -m hand_motion.cli report work/study/eval_test
```

The deployment/reference run uses `work/study/`. Dataset pairs and frozen detector caches are in `work/seqs/` and `work/dets/`. Training freezes `work/study/models/policy.json` before test evaluation. Refined output remains in camera coordinates and uses complete supported motion segments offline.

## Build prediction pairs

```bash
.venv/bin/python scripts/pipeline/01_build_dataset.py --cap 0 --cache-only --no-mesh-occlusion
```

Compatible existing pairs are skipped. Omit `--cache-only` when new detector inference is needed. Use build `--help` for subject and shard controls.

## Main comparisons

Raw WiLoR, linear interpolation, tuned Savitzky–Golay, tuned One Euro, structured initialization, learned orientation correction, wrist correction and the assembled method. Metrics cover pose, aperture, wrist movement, speed, timing and output support. The project evaluates hand-pose accuracy, geometry, temporal stability and output support.
