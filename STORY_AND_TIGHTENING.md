# Tightening the report around the temporal problem

## 1. Verdict

The report is sound but its story is diffuse. It reads as "orientation and wrist correction for retargeting", while the **largest, most defensible result is temporal**: on s06 the structured MANO stabiliser takes raw WiLoR's wrist acceleration error from 9,047 to 1,298 mm/s² (−86%) and velocity error from 209 to 82 mm/s (−61%), and beats tuned Savitzky–Golay (1,850) and One Euro (3,438). This result is now in the abstract and Table 4.2b. The learned stages are a second act: one reduces residual orientation error, while the wrist stage adds modest, conditional gains.

**Proposed story in one paragraph.** WiLoR is a per-frame estimator, so on video it is temporally unstable. Four failure modes: (1) jitter in joint rotations and wrist position, which inflates speed (speed ratio 1.47 raw); (2) frame-to-frame shape and bone-length drift; (3) detection dropouts (about 19% of hand-frames missing); (4) a systematic orientation bias that no smoothing can remove. A structured, training-free MANO stabiliser addresses (1) to (3) without distorting finger geometry. A small learned temporal residual addresses (4) and wrist drift on top of it, with guards that allow fallback to the stabiliser. Everything is evaluated against tuned classical filters, controls and unseen subjects.

## 2. Evidence you have versus evidence the story needs

| Story claim | Status | Action |
|---|---|---|
| Raw WiLoR is jittery and inflates motion | Table 4.4 now reports raw, Savitzky–Golay, One Euro, structured and complete results for nine subjects | Paired subject-bootstrap comparisons are saved under `work/report_additions/temporal/` |
| Jitter also affects fingers | Table 4.4 reports non-wrist joint velocity and acceleration error | Interpret these as hand-motion stability measures, not direct evidence of robot impact |
| Shape fixing removes bone-length drift | Bone-length error exists but is not shown | One row (raw versus fixed shape) is enough |
| Jitter concentrates where the hand is occluded (Zeng et al.) | Table 4.6 now includes raw WiLoR; pose acceleration is higher under external occlusion for seven paired subjects, while wrist-acceleration uncertainty remains wide | Keep the claim qualified to pose acceleration and the available external-occlusion labels; do not generalise it to self-occlusion or every wrist metric |
| Learned correction is *temporal* | **Unsupported.** About two thirds of the s06 joint gain is reproduced by one constant rotation, so the orientation gain may be a per-frame bias correction | **Ablation (cheap, high value):** retrain the orientation network with receptive field 1 (kernel 1, no dilation) and 7, 15, 31, 63. Either temporal context matters, or you call it a bias correction on top of temporal stabilisation. Both are fine, but you must know |
| Gains transfer to unseen subjects | Yes for joint error and root angle; weaker for wrist | Keep as is |
| Effect on the robot | Not tested | Retargeter validation (`RETARGETER_VALIDATION_PLAN.md`): add **robot-joint jerk and acceleration** as the headline temporal metric. Prediction: the raw → stabilised gain shows up strongly, and stabilised → refined fingers do not change |

## 3. What to keep, shorten, move or cut

| Part | Action | Reason |
|---|---|---|
| §1.2.1 five "requirements" | **Reorder.** Lead with temporal instability and the residual bias. Turn "geometric integrity", "no suppression" and "generalisation" into constraints | The problem statement should name one problem |
| §1.2.3 contribution 5 (export, demo, calibration) | Demote to "supporting artefact", one sentence | Not part of the scientific story |
| §2.1.1 MediaPipe, §2.2.1 dataset list | Shorten to 2 to 3 sentences each | Context, not argument |
| §2.3 | Expand slightly: per-frame estimation, jitter, filters, SmoothNet, causal versus offline | This is the literature your story rests on |
| Table 2.1 gap table | Re-cut the columns to temporal properties (jitter, amplitude preserved, geometry preserved, bias corrected, unseen subjects) | Matches the new framing |
| §3.2 FR1 to FR14 and NFR1 to NFR9 | **Condense** to about 8 FR and 5 NFR, or keep a short table and move the full list to an appendix | The long tables dilute the argument |
| Chapter 4 code blocks (`robust_smooth`, `Block`/`ResidualModel`, `palm_frame`) | **Move to an appendix.** Keep the equations in Chapter 3 | Equations tell the story, code does not |
| §4.8 test narrative, Table 4.3 protocol checks | Keep a half page and Appendix E; keep the 4 or 5 checks that protect the claims (subject disjointness, ground-truth leakage, MANO round trip, policy freezing) | Template needs testing, but it need not be long |
| §4.9.4 wrist-guard discussion, depth-offset control, strict-guard check | One short paragraph each, details in Appendix D | Secondary to the story |
| §4.9.5 runtime | Keep, three sentences and one table | Practical but secondary |
| §4.9.6 occlusion | **Keep and strengthen** (see §2) | Directly tests where jitter lives |
| Table 4.10 requirements verification | Cut, or fold into one paragraph | Duplicates Chapter 4 |
| §5.5 lessons, repository hygiene | Shorten | Not scientific content |

Aim for roughly 20% shorter, with the headline result appearing in the abstract, Section 1.2 and the first table of Chapter 4.

## 4. Proposed reframing (drop-in text)

**Title option.** *Temporal Refinement of Frozen WiLoR Hand Motion for Dexterous Humanoid Retargeting: Structured MANO Stabilisation with Learned Orientation and Wrist Correction.*

**Naming.** Call the training-free stage the **structured MANO stabiliser** (not "initialiser") in the story, and say it is also the learned stages' starting point. Keep method keys in tables unchanged.

**Aim.** To characterise the temporal instability of frozen WiLoR-mini on egocentric video and to reduce it, and the systematic error that smoothing cannot remove, without retraining the estimator and without distorting finger geometry.

**Research questions (three, tighter).**
- **RQ1 (temporal instability).** How unstable is frozen WiLoR-mini over time (joint and wrist jitter, speed inflation, bone-length drift, dropouts), and how much does a structured MANO stabiliser reduce it compared with tuned Savitzky–Golay and One Euro filters, at what cost in lag and movement amplitude?
- **RQ2 (residual error).** After stabilisation, can a small learned temporal residual, restricted to the MANO root rotation and the wrist trajectory, reduce the error that smoothing cannot remove, while leaving finger geometry unchanged and beating a training-fitted constant-rotation control?
- **RQ3 (generalisation).** Do these gains hold for unseen subjects and for occluded frames, which dominate manipulation footage?

(Add RQ4, robot-side effect, if the retargeter validation is completed.)

**Contributions (rewritten order).** (1) a characterisation of WiLoR-mini's temporal instability on ARCTIC; (2) a structured MANO stabiliser that outperforms tuned classical filters on jitter while preserving geometry; (3) two guarded learned residuals with an admissible "do nothing" fallback; (4) a fair protocol (shared tuning, controls, subject-grouped folds, movement-preservation metrics); (5) supporting export and demonstration.

**Draft abstract (272 words).**

> Frozen monocular hand estimators such as WiLoR reconstruct each video frame independently, so egocentric hand trajectories are unstable over time, and the instability is large enough to corrupt robot motion: on held-out subject s06 the raw wrist moves 47% faster than ground truth and its acceleration error is 9,047 mm/s². Classical filters reduce this jitter but trade it against lag and movement amplitude, and none corrects the systematic whole-hand orientation error that remains. This project stabilises and refines frozen WiLoR-mini predictions offline, without retraining the estimator. A structured MANO stabiliser fixes one confidence-weighted hand shape per recording, robustly smooths joint rotations and wrist ray and log-depth, and bridges short detection gaps. Two small temporal convolutional networks then correct what smoothing cannot: a bounded rotation applied only to the MANO root, which leaves bone lengths and finger apertures unchanged, and a wrist-trajectory correction. Validation guards allow fallback to the stabiliser. Evaluation on ARCTIC egocentric footage (nine subjects, 301 recordings) compares raw output, tuned Savitzky–Golay and One Euro filters, and training-fitted controls, using joint and root-angle error, aperture error, and wrist velocity, acceleration, speed-ratio and lag, with paired bootstrap intervals. On s06 the stabiliser cut wrist acceleration error from 9,047 to 1,298 mm/s² and wrist velocity error from 209 to 82 mm/s, outperforming both tuned filters on acceleration, and the learned stages reduced joint error from 17.99 to 11.92 mm and root-angle error from 10.47° to 7.83°. Across three subject-grouped folds, joint error fell from 19.99 to 14.09 mm for every subject. The wrist correction gave only small further gains and reduced wrist speed on s06. Results are exploratory, offline and in camera space.

(The "47% faster" claim is the raw s06 speed ratio of 1.469. The visibility analysis now also gives subject-macro raw results, with seven paired subjects.)

## 5. Errors found in the current draft

1. **Resolved:** §5.4 now describes the wrist-speed pattern by subject and labels the attenuation explanation as a hypothesis.
2. **Addressed for this draft:** stale counts and the long test inventory were removed. Add a fresh collection/pass summary only if the submission rubric requires exact counts.
3. **Resolved:** §4.9.3 now reports the nine-subject root-angle result (12.450° → 9.530°), and RQ4 distinguishes it from s06.
4. **Resolved:** §3.5 now states that correction bounds were selected during development, not derived from a physical model or the mean initial error.
5. **Resolved:** Appendix A now names `scripts/10_fill_report_placeholders.py`.

## 6. Priority order for the remaining work

1. [x] Add raw WiLoR and pose/wrist acceleration to the clear/occluded analysis. The paired analysis uses seven subjects: raw pose acceleration is higher under external occlusion (paired 95% interval +199 to +1645 mm/s²); the wrist-acceleration interval crosses zero, so retain that qualification. Reproduce with `scripts/11_occlusion_analysis.py`.
2. [x] Add raw, Savitzky–Golay and One Euro rows plus pose velocity/acceleration to the general nine-subject method table. Reproduce with `scripts/12_subject_temporal_analysis.py`.
3. Run the **receptive-field ablation** (1, 7, 15, 31, 63) to determine whether temporal context contributes to the learned orientation gain.
4. Evaluate raw and refined tracks with a fixed retargeter, using robot-joint jerk and acceleration as temporal outcomes.
5. Refresh final test and source-provenance records if exact counts/hashes are required by the submission rubric.

The receptive-field ablation is needed only to attribute learned gains specifically to temporal context; without it, describe the learned module as a bounded learned residual and keep the attribution caveat. Retargeter validation is outside the current camera-space evaluation scope and is needed only for claims about robot-side benefit. Neither is required to reproduce the results currently reported.
