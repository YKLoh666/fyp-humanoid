# Refactor findings and verification

This implements `IMPLEMENTATION.md`. It replaces downstream BiLSTM training and
old baseline/protocol scripts with the `hand-motion` CLI, while retaining the
ARCTIC/MANO/WiLoR extraction pipeline and detection caches. No final performance
claim is made by this refactor.

## Verified defects and corrections

- Older paired files in `work/mk_tcn/view0/sequences/` label predictions as camera
  coordinates. The s01 and s02 files exactly match cached crop-local `kp3d` for
  every compared detection. Other old files also differ substantially from the
  retained extractor’s camera-space reconstruction. Those files are not accepted
  as primary camera-space data or used for training the refactored pipeline.
  Evidence: `work/refactor_check/crop_coordinate_defect.json` and
  `geometry_reuse.json`. These are local audit artifacts, not benchmark results.
- The retained builder previously paired images/annotations by positional prefix.
  Schema 4 uses numeric image filenames minus the subject’s `ioi_offset` for GT,
  camera rotations/translations and object poses. It records both index arrays.
  In the seven available records the old GT mapping happened to agree: rebuilt GT
  differences were below 0.0003 mm. This validates those mappings without assuming
  positional indexing is generally valid.
- Prediction availability now checks every coordinate; partially nonfinite real
  detections are entirely unavailable to the refiner. GT per-joint validity is
  separate. Image dimensions use full-resolution reads, avoiding reduced-image
  rounding for odd widths/heights.
- Rotation-to-6D flattening is corrected to match its inverse’s column convention.
  A round-trip test covers nontrivial rotations. These auxiliary wrist features
  are retained in extraction but are not MK-TCN inputs.
- Missing mesh information is unknown visibility, not verified non-occlusion.
  Physical-occlusion reporting uses object/hand occlusion flags, rather than
  treating every out-of-frame joint as physically occluded.
- Validation and evaluation now use the same hand-within-recording, then
  recording-macro averaging. Masked losses sanitize invalid GT before differences
  and norms; inference preserves real context halos across chunk boundaries.

## Data reused and current scope

There are **264 detection-cache files** on disk. Seven paired recordings were
rebuilt from their existing caches into `work/seqs/` using the retained extractor.
The verification supplied a detector object that raises on inference; all seven
completed without calling it. Only these seven caches were verified through this
rebuild; the file count does not certify all 264 caches.

The repaired subset contains **5,142 frames**, five training recordings, one s07
validation recording and one s05 test recording. No s10 paired recording has been
rebuilt. One training track (s02 left, 10 complete detections) fails the 50-detection
QA rule. Coverage retains its GT denominator. The subset was available locally and
was not selected as a representative final benchmark.

The initial repair used `mine_mesh_occlusion=False`, so physical visibility was
initially unknown. The subsequent external-occlusion enrichment described below
adds verified per-source annotation availability to these same paired files. Existing meshes/predictions were preserved. Enable the
existing visibility mining when preparing data for a physical-occlusion analysis.
The seven records do not establish adequate task/object/subject coverage for final
training. Prepare the intended corpus before interpreting scientific results.

## Implementation decisions

- The handoff’s 61-input/31-supervised context-halo rule replaces the older review
  draft’s whole-window edge supervision. Receptive field and training input length
  are distinct configuration values.
- Common eligibility uses radius 7 across the 15/31/63 receptive-field search.
  Native radius, accuracy and coverage are separately reported. Offline linear
  initialization can use farther anchors than the learned network.
- Coverage denominators are finite-GT frames before track QA; the older draft’s
  additional GT image-border gate is removed. No GT visibility enters training
  inputs or support decisions.
- Default training has augmentation disabled to establish a reference; enabling it
  is the specified controlled comparison. Automatic Gaussian severity uses only
  training errors. Model/loss/feature ablations use configuration fields.
- SmoothNet follows the official temporal-MLP structure but adapts width, dropout
  and a single centre output to the shared hand protocol. It is trained from
  scratch and is explicitly labelled an adaptation in `MODELS.md`.
- Refined export is wrist-relative with original handedness restored. Invalid
  output is NaN; initialized arrays remain finite internal data. Overlay placement
  uses detector-derived wrist translation and is labelled display-only.
- The current loader rejects non-contiguous/non-30-Hz recordings. Splitting or
  explicit resampling is required if such recordings occur in the full corpus.

## Verification and remaining research runs

Focused pytest checks cover geometry and 6D round trips, offset mapping,
preprocessing/mirroring/size, synthetic masks, halo padding, valid support,
NaN-safe losses/gradients, camera-motion compensation, model dimensions and exact
parameter count, nonzero-head inference equivalence, selection/evaluation
aggregation, coverage denominators and NPZ validity/handedness.

One-epoch training smoke runs exercise MK-TCN, vanilla TCN and adapted SmoothNet.
A one-trial Optuna run checks tuning and selected-config export. Classical
validation selection, sequence evaluation, NPZ export, HTML creation and FFmpeg
encoding have also been exercised on the repaired subset. The first video contains
743 frames at 30 fps and 840×600 pixels. These runs check implementation; their
scores must not be presented as final experimental findings.

Still required for the thesis: prepare/audit the full intended dataset, train the
default to validation stopping, perform the limited validation search and controlled
ablations, then evaluate the selected models. Optional repeated seeds estimate
training variability. Record hardware/latency/memory if reporting compute costs.
Earlier test-subject exposure limits confirmatory claims; do not describe the
current test split as untouched. Earlier absolute-position/fixed-skeleton results
are not directly comparable with this wrist-relative protocol or repaired geometry.

## Numbered experiment entry points

The subsequent workflow adds `03_tune_baseline.py`, `04_train_models.py` and
`05_evaluate.py`, backed by shared Optuna functions rather than separate training
implementations. Baseline tuning now searches moving-average window and
Savitzky–Golay window/order; learned tuning covers all three architectures. Each
selected configuration is persisted before final retraining. Evaluation saves and
prints the same text report alongside CSV tables. The standalone scientific
specification is `METHODOLOGY.md`; this file retains implementation evidence.

The workflow was exercised with two trials per classical filter and one trial /
one epoch per learned architecture followed by a fresh one-epoch final run. These
are explicitly development checks, not the full 20-trial / 100-epoch-budget study.

## External occlusion improvement

External occlusion is now annotated independently for object and opposite hand,
including per-source unknowns and a ±1 mm ambiguous intersection band. Labels are
camera-to-internal-joint depth proxies, not self-visibility measurements.
GT geometry labels are used only for evaluation strata and optional window
sampling; they do not enter features or invalidate predictions/targets.

A verified object reconstruction defect was corrected: `top.obj` is a different
resolution from `mesh.obj`, so matching its vertex count to mesh part counts
failed and silently disabled articulation. The loader now follows the official
ARCTIC `parts.json` convention (0=top, 1=bottom) and negative-z articulation axis.
The prior visibility labels are not retained as validated annotations. Prediction
and GT coordinate arrays are preserved; external object reconstruction changes
only geometry-derived annotations and their previews. Builder schema is now 5.

The fixed-comparison protocol uses the previously validation-selected MK-TCN
configuration with either uniform or optional mixed/capped inverse-frequency
window sampling. Validation remains uniformly evaluated. The annotation command
operates on existing paired files and does not rebuild the whole corpus or rerun
WiLoR. A preview gallery shows projected objects and GT labels for deterministic
training/validation frames. The available corpus remains seven paired recordings;
annotation enrichment does not increase subject/recording coverage.

The completed sampling comparison retained the original selected MK-TCN settings
(RF 63, width 128, LR 0.0001, seed 42, no augmentation, at most 100 epochs,
patience 15). The uniform reference reuses its existing trained checkpoint after
verifying identical prediction/GT/timeline hashes. Balanced sampling ran 22 epochs
and selected epoch 7. Validation common MPJPE20 worsened from 12.8877 to 14.4225 mm;
occluded/detected error worsened from 13.0257 to 14.7576 mm. The balanced candidate
is retained as a controlled negative result and is not enabled by default.
The sampling weights do not improve the corpus's limited subject/task coverage.
