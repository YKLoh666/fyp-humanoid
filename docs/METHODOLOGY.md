# Hand-motion refinement methodology

## Aim and objectives

Develop an offline refinement method that improves the spatial accuracy and temporal fidelity of frozen WiLoR-mini hand-motion predictions for downstream motion retargeting.

1. Improve whole-hand orientation and wrist-relative joint-position accuracy.
2. Preserve stabilized finger geometry, assessed using aperture and palm-frame fingertip errors.
3. Improve wrist movement fidelity while preserving movement amplitude and timing.
4. Evaluate the assembled method on a subject excluded from training and checkpoint selection.

The research question is whether refinement improves hand-pose accuracy and wrist movement over tuned temporal smoothing while preserving stabilized finger geometry. Retargeter training and robot performance are outside this study.

## Data and splits

Use ARCTIC egocentric view 0 at 30 Hz. Pair frozen WiLoR-mini predictions and ground truth using the original frame number and subject annotation offset. Convert coordinates to camera-frame metres and OpenPose-21 joint order. The wrist is joint 0 and fingertips are 4, 8, 12, 16 and 20.

The local split derives from ARCTIC P2 by holding out s06 from its training subjects.

| Partition | Subjects | Recordings | Purpose |
| --- | --- | ---: | --- |
| Training | s01, s02, s04, s07, s08, s09, s10 | 231 | Fit correction models and the optional fixed-rotation control |
| Validation | s05 | 34 | Tune smoothing and select checkpoints |
| Test | s06 | 36 | Evaluate the frozen complete pipeline |

The official P2 test subject s03 has withheld ground truth and is unavailable for local paired evaluation. s06 and other subjects informed prior development, so the final subject-separated evaluation is exploratory. One seed and one test subject limit generalization claims.

Ground truth supplies supervision and evaluation. Inference uses WiLoR predictions, confidence, timing, crop geometry and the licensed MANO asset. Camera-space movement includes egocentric camera movement. World-space stabilization requires an additional camera-motion estimate.

## Structured initialization

Use one confidence-weighted median MANO shape per hand and recording. Smooth the root and finger rotations with a robust data term and a second-difference penalty, projecting matrices back to proper rotations. Independently smooth normalized camera rays and log depth for the wrist, then reconstruct camera-space translation.

Process continuous supported segments separately. Support interior missing intervals of at most ten frames, bounded by detections. Use linear interpolation for wrist translation and spherical interpolation for rotations. Leave unsupported frames invalid.

This stage removes much of the original prediction noise and provides a coherent initializer for learning.

## Learned refinement

Train two independent temporal correction models on the same initializer. Each uses raw and stabilized wrist-relative joints, wrist ray/log-depth coordinates, confidence and detection availability. Both use a 64-channel temporal architecture with a 31-frame receptive field and a three-component output. Training windows supervise 31 central frames with 15 context frames on either side. The saved configuration identifies the correction as orientation or wrist movement.

### Whole-hand orientation correction

Correct only the MANO root rotation, retaining all stabilized finger rotations, hand shape and wrist translation. Train against wrist-relative joint positions and their temporal changes. A proper whole-hand rotation preserves internal joint distances, including all four thumb-to-fingertip distances.

Development comparisons tested full finger correction, a higher aperture-loss weight, finger-correction regularization and geometry-aware checkpoint selection. Root-only correction offered the strongest balance across two training-subject holdouts. This motivated restricting the learned pose stage to whole-hand orientation.

Select the eligible checkpoint minimizing normalized joint-position error with weight 2/3 and pose acceleration error with weight 1/3. This is equivalent in ranking to the development score after removing its constant aperture contribution. Reference the structured initializer on identical detected validation frames. Require joint error within 110% of the initializer, bone-length error within initializer +0.5 mm, and aperture error within initializer +0.1 mm.

### Wrist movement correction

Enable wrist correction and retain the initialized hand rotations. Supervise wrist trajectory shape after subtracting the mean prediction-to-GT error within each training window, alongside first- and second-difference errors. This reduces pressure to learn a subject-specific constant position offset. Development experiments motivated this choice after absolute wrist supervision produced inconsistent depth shifts across subjects.

At inference, subtract the mean predicted correction within each supported segment. This preserves the initializer's average segment placement using predictions alone. Full-segment anchoring makes the method offline.

Select the eligible checkpoint minimizing equal normalized wrist velocity and acceleration errors. Use the structured initializer as reference on detected validation frames. Require wrist position error within initializer +0.5 mm and speed-ratio deviation from one within initializer deviation +0.05. Retain the joint, bone and aperture limits above.

### Assembly and optimization

Combine the selected wrist-relative pose with the independently selected wrist trajectory. Wrist translation then preserves the selected relative hand geometry. Report orientation-only and wrist-only outputs as component comparisons.

Both models use AdamW, learning rate 0.0003, weight decay 0.0001, batch size 32, gradient clipping at norm 1 and seed 42. Evaluate the zero-correction initializer at epoch zero. Stop after 15 epochs without an eligible improvement, with a maximum of 100 trained epochs. Orientation training retains a fixed learning rate as in the selected development method. Wrist training reduces the learning rate by 0.5 after five plateau epochs, with minimum 1e-6.

Training uses coordinate-wise absolute errors in metres. Orientation training uses wrist-relative joint-position error at scale 0.03, plus first- and second-difference errors each weighted 0.5 at scale 0.003. Wrist training uses centered trajectory error at scale 0.005, plus first- and second-difference errors each weighted 0.5 at scale 0.005. Both add mean squared bounded-output regularization with coefficient 0.02/17, preserving the effective regularization of the development models after removing unused outputs. Differences in the loss are per frame. Evaluation converts them to physical units at 30 Hz. Temporal loss stencils require all participating frames to have detected finite ground truth.

The orientation output predicts a rotation-vector correction of at most 0.2 radians per component. Wrist outputs are bounded at 0.02 in ray coordinates and 0.05 in log depth before segment anchoring.

## Baselines and tuning

Compare raw WiLoR, linear gap filling, Savitzky–Golay, One Euro, structured initialization, learned orientation correction, wrist refinement and the assembled method. A constant proper rotation fitted on training recordings controls for persistent orientation bias.

Tune each smoothing family on s05 with 20 Optuna TPE trials and seed 42. Search Savitzky–Golay odd windows 5–31 and polynomial orders 2–4, One Euro cutoff 0.3–30 Hz and speed coefficient 0–20, and structured smoothing strengths in {0, 0.1, 1, 10, 100}.

All smoothing families minimize the same normalized score relative to linear interpolation on detected frames. Weights are pose position 0.25, aperture 0.15, pose acceleration 0.10, wrist velocity 0.25 and wrist acceleration 0.25. Require pose, wrist and depth errors within 110% of linear, bone-length error within linear +0.5 mm, and aperture error within linear +0.1 mm.

Save settings, selected checkpoints, training/validation recording IDs and hashes before test evaluation. Reuse no development checkpoints in the new study.

## Evaluation and interpretation

Evaluate methods on matching supported detected timestamps. Report short-gap results and coverage separately. Exclude accuracy tracks with fewer than 50 detections. Average frames within each hand, hands within each recording, and recordings equally.

| Aspect | Measures |
| --- | --- |
| Pose | Camera-aligned wrist-relative joint error and independently constructed palm-frame fingertip error |
| Aperture | Mean error in four thumb-to-fingertip distances |
| Wrist placement | Position error, depth MAE and signed depth bias |
| Wrist movement | Velocity, acceleration and displacement errors over 1, 3 and 10 frames |
| Movement preservation | Overall speed ratio, speed ratio when GT speed exceeds 0.1 m/s, predicted speed when GT speed is below 0.02 m/s, and wrist lag over ±5 frames |

The palm frame uses the wrist-to-middle-base direction and the orthogonalized little-to-index-base direction independently for prediction and GT. It removes whole-hand rotation without fitting prediction to GT. Displacement and derivative metrics require uninterrupted valid temporal stencils. Positive wrist lag means prediction trails GT.

Compare recording-paired differences against the structured initializer using 2,000 bootstrap draws with seed 42. These intervals describe variation among the evaluated recordings and do not establish generalization to a population of subjects.

Lower acceleration magnitude alone can reflect excessive smoothing. Interpret acceleration error alongside displacement, speed and timing. Aperture and fingertip accuracy are input-quality measures for retargeting. Successful contact and robot grasping require separate evaluation.

Development findings motivated preserving stabilized finger articulation while learning whole-hand orientation and wrist movement. The final run evaluates this assembled method on s06. Report movement suppression, aperture preservation and initializer selections explicitly. This evaluation remains exploratory because s06 informed earlier development.

## Final study results

Both three-component models were trained from scratch after fresh smoothing searches. The orientation model selected epoch 1 after 16 training epochs, and the wrist model selected epoch 5 after 20 training epochs. Their policy was frozen before evaluating the 36 s06 recordings.

Detected-frame errors are recording macro averages. Lower errors are better, while a speed ratio of one matches GT.

| Measure | Structured initializer | Complete refinement |
| --- | ---: | ---: |
| Wrist-relative joint error, mm | 17.990 | 11.918 |
| Palm-frame fingertip error, mm | 17.278 | 17.278 |
| Aperture error, mm | 9.172 | 9.172 |
| Wrist position error, mm | 37.276 | 36.406 |
| Wrist velocity error, mm/s | 82.432 | 73.611 |
| Wrist acceleration error, mm/s² | 1297.510 | 1259.417 |
| Wrist speed relative to GT | 0.940 | 0.882 |

The fixed-rotation control yields 13.979 mm joint error, compared with 11.918 mm for learned orientation correction. The final method improves joint-position and wrist-motion accuracy while preserving stabilized finger geometry. Aperture preservation follows from the rigid orientation correction and common wrist translation. Residual aperture and fingertip errors remain.

Overall wrist speed is approximately 88.2% of GT. Movement suppression remains a limitation despite lower velocity and acceleration errors. Signed depth bias is -24.21 mm. The evaluation is exploratory because s06 informed prior method development.

Full results, recording-paired intervals and figures are under `work/study/eval_test/`.

## Subject-grouped robustness protocol

Fix three outer test groups using subject IDs and seed 42. Every locally labeled subject is tested exactly once. Each fold has five training subjects, one validation subject and three test subjects. Fit calibration, smoothing parameters and model weights independently inside every fold. Use the same 20-trial tuning budget, model architecture, training objectives, seed and stopping rules throughout. Freeze all three policies before viewing any outer-test scores.

The outer test groups are s01/s05/s09, s04/s06/s08 and s02/s07/s10. Their validation subjects are s02, s05 and s06, respectively. Full assignments are in the reproduction guide and saved protocol. Dataset files retain their canonical single-study labels; fold roles are assigned in memory and recorded in separate manifests.

Aggregate recording averages within subjects, then give the nine subjects equal weight. Report individual subjects and all folds, together with checkpoint selections and initializer fallbacks. Bootstrap subject-paired differences against the structured initializer. One seed per fold leaves training variability incompletely measured. The assessment remains a fixed-protocol robustness study following exploratory development on these subjects.

## Three-fold robustness results

Three independently tuned and trained pipelines tested all nine locally labeled subjects once, covering 301 recordings. Combined results weight subjects equally. Each fold used five training subjects, one validation subject and three test subjects.

| Fold and test subjects | Joint error, initializer → refined (mm) | Wrist velocity error, initializer → refined (mm/s) | Wrist selection |
| --- | ---: | ---: | --- |
| 1 — s01, s05, s09 | 19.60 → 14.91 | 82.00 → 67.54 | Trained correction |
| 2 — s04, s06, s08 | 20.11 → 14.49 | 74.66 → 63.85 | Trained correction |
| 3 — s02, s07, s10 | 20.28 → 12.88 | 68.82 → 68.82 | Initializer |

Joint error improves for all nine subjects, including against the training-fitted fixed-rotation control. Aperture and palm-frame fingertip errors match the structured initializer within numerical precision.

| Subject-macro measure | Structured initializer | Complete refinement |
| --- | ---: | ---: |
| Joint error (mm) | 19.995 | 14.093 |
| Aperture error (mm) | 9.128 | 9.128 |
| Palm-frame fingertip error (mm) | 18.068 | 18.068 |
| Wrist position error (mm) | 38.267 | 36.816 |
| Wrist velocity error (mm/s) | 75.159 | 66.736 |
| Wrist acceleration error (mm/s²) | 1079.206 | 1070.747 |

Wrist position and velocity improve for six subjects. The third fold retains the initializer for its three subjects because trained wrist candidates fail validation constraints. The best trained motion candidate in that fold further suppresses wrist speed on validation. Wrist acceleration improves for four subjects, worsens slightly for two and matches the initializer for three. The subject-bootstrap interval for the overall acceleration difference is approximately -16.72 to -1.21 mm/s², with mean -8.46 mm/s². Its magnitude is small relative to the initializer.

Mean absolute deviation of subject wrist-speed ratios from one decreases from 0.093 to 0.069. s06 still shows movement suppression, with refined speed approximately 89% of GT. The result supports consistent orientation gains with conditional additional wrist gains. It provides fixed-protocol robustness evidence following prior development on this subject pool, using one seed per fold.

[Combined report](../work/cross_subject/report.html) and [per-subject results](../work/cross_subject/subjects.csv) record all outcomes.

## Reproduction

Follow [the reproduction guide](REPRODUCE.md). The active study is under `work/study/`, with tuned settings, independently selected orientation/wrist checkpoints, a frozen policy and validation/test evaluation tables. [Trajectory export](TRAJECTORIES.md) describes the consumer output.

## Sources

- [ARCTIC](https://openaccess.thecvf.com/content/CVPR2023/papers/Fan_ARCTIC_A_Dataset_for_Dexterous_Bimanual_Hand-Object_Manipulation_CVPR_2023_paper.pdf)
- [WiLoR](https://openaccess.thecvf.com/content/CVPR2025/papers/Potamias_WiLoR_End-to-end_3D_Hand_Localization_and_Reconstruction_in-the-wild_CVPR_2025_paper.pdf)
- [MANO](https://is.mpg.de/ps/publications/embodiedhands)
