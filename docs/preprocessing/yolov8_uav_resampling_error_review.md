# Paired error review of the rejected orthomosaic resampling experiment

Date: 2026-09-07. Review: `Y8-UAV-ORTHO-RESAMPLE-S17-ERROR-REVIEW-v1`.

The candidate loses 128 previously successful severe-building flags and
recovers 53, explaining all 75 additional dangerous false negatives. Of the
128 new failures, 122 still have a spatially matched detection but receive a
nonsevere class. This supports investigating damage classification before
choosing another sampling variant. It does not establish a causal explanation
or select a new training method.

The exact candidate remains `REJECT_AT_SEED17_GUARDRAIL_FAILURE`. Alternative
explanations and any replacement experiment remain `PENDING`.

## Scope and reproducibility

Miguel authorized a local diagnosis of the completed comparison, including
paired saved predictions, existing learning curves and representative R160
images. No model, training, inference, new threshold, bootstrap, relabelling,
external access or final-event source access was needed or performed.

- Control: fresh ordinary-sampling R160 in each of five held-out orthomosaics.
- Candidate: class-only tempered replacement sampling, weight proportional to
  `1/sqrt(training_fold_class_count)`, with unchanged epoch length.
- Population: all 3,242 development buildings; 757 severe (460 major damage,
  297 destroyed). Each building has exactly one evaluation per condition.
- Fixed evaluation: seed 17, epoch 30, confidence >= 0.50, alpha-ignore-aware
  mask IoU >= 0.50. The highest-confidence qualifying match is used, with the
  registered class-ID tie order. No severe-class preference is introduced.
- Severe safety recall accepts either major damage or destroyed for either
  severe ground-truth label. Confusing those two classes is an exact-class
  error but does not lose the binary severe flag.
- A dangerous false negative is a true severe building assigned a nonsevere
  class, or lacking a qualifying matched detection. The latter can reflect
  absence, confidence or spatial overlap; it is not necessarily no prediction.

Sources:

- `configs/yolov8_uav_orthomosaic_resampling_seed17.json`
- `reports/yolov8_uav/Y8-UAV-ORTHO-RESAMPLE-S17/summary.json`
- `reports/yolov8_uav/Y8-UAV-ORTHO-RESAMPLE-S17/validation.json`
- The fixed evaluation records, manifests, schedule audit and training logs
  named by those artifacts, under ignored `outputs/local_context/`.

Run the local reconstruction from the repository root:

```sh
.venv/bin/python -m scripts.analyze_yolov8_uav_resampling_errors
```

The script checks source hashes, split isolation, prediction populations,
matching and the original metrics before writing derived results. It does not
alter scientific inputs. Its initial output marks visual review pending;
qualitative completion requires actually inspecting the selected sheets.

## Quantitative findings

| Measure | Ordinary control | Resampling |
|---|---:|---:|
| Pooled macro F1 | 0.42358 | 0.42732 |
| Equal-orthomosaic macro F1 | 0.38561 | 0.38387 |
| Binary severe recall | 0.64069 | 0.54161 |
| Dangerous false negatives | 272 | 347 |
| Severe buildings assigned a nonsevere class | 242 | 322 |
| Severe buildings without a qualifying match | 30 | 25 |
| All buildings without a qualifying match | 69 | 48 |
| Nonsevere buildings assigned a severe class | 426 | 229 |

The last row counts one selected match per building, excluding unmatched
additional predictions. It is not global detector precision. The candidate
produces fewer severe flags, both correct and incorrect. The full required
classification and segmentation metrics remain in the original validated
report; this diagnosis does not replace them.

The paired severe-building transition matrix reconciles all 757 cases:

| Control → candidate | Severe flag | Nonsevere class | No qualifying match |
|---|---:|---:|---:|
| Severe flag | 357 | 122 | 6 |
| Nonsevere class | 47 | 191 | 4 |
| No qualifying match | 6 | 9 | 15 |

Thus 128 new failures minus 53 recoveries equals +75. There are 219 failures
shared by both conditions and 357 severe flags retained by both.

| Held-out orthomosaic | All buildings | Severe buildings | New failures | Recoveries | Net additional failures |
|---|---:|---:|---:|---:|---:|
| Kennedy Green | 988 | 220 | 51 | 12 | 39 |
| San Carlos | 577 | 128 | 17 | 9 | 8 |
| Ft Myers | 761 | 199 | 36 | 11 | 25 |
| Ida | 342 | 185 | 21 | 20 | 1 |
| Idalia | 574 | 25 | 3 | 1 | 2 |

Kennedy Green and Ft Myers account for 64/75 (85.3%) of the net deterioration.
By true class, major damage contributes 84 new failures and 34 recoveries
(+50); destroyed contributes 44 and 19 (+25). These are binary severe-flag
transitions, not changes in exact-class recall.

By event, Ian contributes 104 new failures and 32 recoveries (+72; 547 severe
buildings); Ida contributes 21 and 20 (+1; 185); Idalia contributes 3 and 1
(+2; 25). All imagery is UAV. Ian has three orthomosaics; these are not three
independent events. Idalia has only one destroyed building.

Of the 122 new matched underclassifications, 111 receive a selected nonsevere
class with confidence >= 0.70. Thirteen already have another spatially
qualifying severe prediction with confidence >= 0.50, but it ranks below the
selected nonsevere match. Simply lowering the detection threshold cannot
displace an existing higher-confidence nonsevere match under the fixed rule.
Confidence is not interpreted as calibrated probability. No alternative
threshold, matching rule or calibration method was tested or selected.

## Visual and input review

All 45 selected R160 inputs were inspected: 19 new failures, 8 recoveries,
9 persistent failures and 9 retained severe flags. Selection was frozen before
viewing: first sample hashes within source, true severe class and paired
transition; two new failures and one of each comparison outcome per available
stratum. The same input is shown with both predictions. These are illustrative,
outcome-stratified, non-blinded examples, not a prevalence estimate.

- Kennedy Green includes partly retained bright roofs, exposed framing and
  broken or displaced structures. Darkness is not a universal explanation.
- San Carlos includes dense waterfront settings and adjacent objects. Target
  identity and exact severity cannot always be adjudicated from R160 alone.
- Ft Myers includes a rubble-rich new failure assigned no damage, and another
  debris/slab example recovered by the candidate. Similar appearance can have
  opposite paired outcomes.
- Ida includes visible roof loss assigned minor damage and destroyed-labelled
  surfaces without a standing roof. Absence of a roof does not demonstrate a
  wrong destroyed label; a destroyed building may leave a bare footprint.
- Idalia includes coarse detail, vegetation and shadows. Its single destroyed
  validation case cannot support a general class-level conclusion.

None of the 128 new failures has alpha-invalid pixels inside the building
polygon according to the frozen manifest. Median polygon/image area fractions
are 48.8% for new failures, 47.9% for recoveries, 47.1% for persistent failures
and 47.5% for retained flags. These descriptive medians do not establish
equivalence or exclude source-specific geometry effects.

No original GeoTIFF was opened; no labels or polygons were corrected. Potential
annotation ambiguity needs source context and expert adjudication, not changes
based on model agreement. Images, identifiers, individual predictions and the
illustrated report remain local and ignored in
`outputs/local_context/yolov8_uav_resampling_error_review/`.

## Sampling and learning curves: hypotheses, not causes

The saved deterministic schedule audit increases severe-class exposure from
19.7–27.4% under ordinary sampling to 33.2–38.0%, depending on the fold. It also
contains only 61.1–62.3% distinct training buildings per epoch on average,
because replacement is used with unchanged epoch length. Ordinary sampling
visits every training building each epoch. The intended class exposure changed
successfully, but that alone did not improve severe recall.

These counts reconstruct the planned sequence; they are not an observed trace
of every training batch. Per-epoch uniqueness neither measures cumulative
30-epoch coverage nor proves memorization or explains the adverse difference.

Across all ten saved runs, classification loss decreases in training and
increases in validation between epochs 10 and 30. This is compatible with
overfitting or limited generalization shared by both conditions. It does not
isolate a resampling-specific cause. Training losses also reflect changed
sampling. No earlier epoch is chosen; any future stopping selection needs
separate inner development data rather than optimization on the held-out fold.

## Decision and next action

Keep the exact rejection and the frozen R160 pipeline with ordinary sampling.
This evidence prioritizes investigating underclassification and ambiguous
target interpretation. It does not establish that another resampling method
would fail, or that a different loss would succeed.

A possible future hypothesis is to penalize severe-to-nonsevere errors during
learning while retaining ordinary sampling. A simple class-weight change may
overlap with the effect of resampling; the actual mechanism, implementation,
control and costs must be specified before it becomes a candidate. No loss
function, architecture, sampling parameter or new run is selected here.

The existing wording conflict remains open: binary severe safety recall versus
the mean of exact major/destroyed recalls, and pooled versus equal-orthomosaic
macro F1 for the -0.01 floor. Both readings reject the completed candidate.
Miguel must resolve the authoritative future definitions before a new
experiment. The next action is his review of this diagnosis and those
definitions; training, additional seeds, bootstrap and external work require
separate explicit authorization.

## Validation and limitations

- Four diagnostic tests and eight existing experiment tests pass. Tests cover
  confidence/IoU boundaries, tie order, no severe-match preference, within-severe
  confusion and exact failure/recovery reconciliation.
- All 3,242 prediction pairs reconstruct the published metrics. The five
  splits retain zero source/group overlap; each source is held out once and
  validation augmentation is disabled. Final-event source reads remain zero.
- The portable report aggregates real paired records with an in-memory SQL
  query and checks exact equality with Python totals. Its structural and source
  validation passes. Browser appearance and source-dialog interactions are
  unverified because the packaged browser engine is unavailable.
- One seed and five sources cannot establish robustness, causal mechanisms or
  generalization to an unseen hurricane. No uncertainty intervals were computed.
- No dataset, image, checkpoint, credential or private advisor note was added
  outside ignored outputs by this review. Pre-existing local changes are
  preserved. No Git-state change or deployment was performed.

Changed non-ignored files in this work block: this note,
`scripts/analyze_yolov8_uav_resampling_errors.py`,
`tests/test_yolov8_uav_resampling_error_review.py`, and an entry in
`UAV_PREPROCESSING_EXPERIMENTS.md`. Local report/evidence and continuity files
under `outputs/local_context/` are updated separately and remain ignored.
