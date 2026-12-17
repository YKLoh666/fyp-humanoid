# Scripts

The folders distinguish the reproducible study workflow from supplemental analysis.
Pipeline scripts use zero-padded numbers to show their order. Analysis scripts use
descriptive names and do not participate in the numbered workflow.

## Canonical workflow

| Script | Purpose |
| --- | --- |
| [`pipeline/01_build_dataset.py`](pipeline/01_build_dataset.py) | Pair ARCTIC ground truth with cached or newly inferred WiLoR predictions |
| [`pipeline/02_tune_motion.py`](pipeline/02_tune_motion.py) | Tune temporal filters and fit the training-only rotation control |
| [`pipeline/03_train_neural.py`](pipeline/03_train_neural.py) | Train and select orientation and wrist residual models |
| [`pipeline/04_evaluate.py`](pipeline/04_evaluate.py) | Evaluate selected methods on a configured split |
| [`pipeline/05_visualise.py`](pipeline/05_visualise.py) | Generate recording-level visual comparisons |
| [`pipeline/06_cross_subject.py`](pipeline/06_cross_subject.py) | Run the fixed three-fold subject-grouped assessment |

The first five scripts are thin entry points to `hand-motion`. Use `hand-motion --help`
for the supported command interface. The cross-subject script runs the separate
fold-based protocol documented in [Reproduction](../docs/REPRODUCE.md).

## Supplemental analysis

| Script | Purpose |
| --- | --- |
| [`analysis/supplemental_analyses.py`](analysis/supplemental_analyses.py) | Run supplemental depth, runtime, seed, and guard analyses |
| [`analysis/fill_report_placeholders.py`](analysis/fill_report_placeholders.py) | Generate frozen report tables and the qualitative comparison figure |
| [`analysis/occlusion_analysis.py`](analysis/occlusion_analysis.py) | Summarize clear and externally occluded results |
| [`analysis/subject_temporal_analysis.py`](analysis/subject_temporal_analysis.py) | Summarize subject-level temporal metrics and paired contrasts |
| [`analysis/check_root_angle_control.py`](analysis/check_root_angle_control.py) | Inspect the fixed-rotation control's root-angle result |

Supplemental outputs are written under `work/report_additions/` or the locations
specified by each script's `--help` output. They do not replace the frozen primary
study artifacts.
