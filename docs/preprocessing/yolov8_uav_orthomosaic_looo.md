# YOLOv8 UAV leave-one-orthomosaic-out protocol

## Status

`Y8-UAV-ORTHO-LOOO-v1` is `PASS_WITH_LIMITATIONS` for split integrity.
`Y8-UAV-ORTHO-RESAMPLE-S17` completed all ten authorized seed-17 runs and is
`REJECT_AT_SEED17_GUARDRAIL_FAILURE` for the exact class-only tempered
resampling candidate.

Miguel authorized the design, metadata preparation, and leakage audit on
2026-09-02, then separately authorized exactly five ordinary-sampling controls
and five resampling candidates on 2026-09-03. All ten runs completed at the
fixed final epoch 30 and confidence threshold 0.50. Seeds 29/43, retries,
bootstrap, training bagging, external access, and Hurricane Laura access were
not authorized and did not occur.

## Why the split changed

The historical `Y8-UAV-SPLIT-v1` prevented the same building and known
duplicate group from crossing roles, but it placed different buildings from
every orthomosaic in both TRAIN and VALIDATION. That design remains valid only
for its documented within-source comparisons. It is now superseded for future
model-selection experiments because shared orthomosaic appearance can make
validation optimistic.

The new protocol holds out each of the five effective orthomosaics once. All
buildings from the held-out orthomosaic become validation data and all
buildings from the other four become training data. Historical results are not
relabelled or discarded, but they cannot be treated as strict-source evidence.

## Audited population and folds

The protocol reuses the 3,242 already materialized `Y8-UAV-R160` cases. It does
not regenerate or inspect pixels. The master manifest contains 3,243 eligible
rows; the one previously approved materialization exclusion remains excluded
because its visible polygon becomes disconnected after raster-edge clipping.

| Fold | Validation orthomosaic | TRAIN | VALIDATION | No damage | Minor | Major | Destroyed |
|---|---|---:|---:|---:|---:|---:|---:|
| 01 | Kennedy Green Mobile Homes | 2,254 | 988 | 365 | 403 | 196 | 24 |
| 02 | San Carlos Island | 2,665 | 577 | 228 | 221 | 73 | 55 |
| 03 | Ft Myers Beach TFD | 2,481 | 761 | 359 | 203 | 51 | 148 |
| 04 | Ida LA-DIV-01 | 2,900 | 342 | 57 | 100 | 116 | 69 |
| 05 | Idalia Steinhatchee River | 2,668 | 574 | 511 | 38 | 24 | 1 |

Across the five folds, every case appears in VALIDATION exactly once and in
TRAIN exactly four times.

## Leakage and pipeline audit

Every fold has zero TRAIN/VALIDATION overlap for:

- sample identity;
- building identity and building derivation group;
- the historical split group;
- source file and orthomosaic group;
- UAV flight and sequence groups;
- exact-duplicate and perceptual-near-duplicate groups.

The audit also verifies the exact R160 input and master-manifest hashes, the
four label-to-class mappings, the approved official-Test development override,
and the frozen preprocessing profile: original polygon, zero context margin,
160×160 input, no augmentation, no dark-RGB validity heuristic, no global
auto-contrast, no median filter, and no Oracle treatment. Validation rows are
explicitly marked as ineligible for augmentation.

The Hurricane Laura seal is hash-checked and active. No Laura alias or sealed
source identifier occurs in the prepared population, and no final-event source
was read.

## Important limitation

The Idalia validation fold contains only one `destroyed` building. Its
destroyed-class recall can therefore be only 0 or 1 and cannot resolve a 0.05
recall guardrail. That cell must be reported, but it cannot decide the result
by itself. The final analysis must include pooled out-of-fold severe recall,
equal-orthomosaic summaries, dangerous false-negative counts, and a sensitivity
analysis that shows how this cell affects the conclusion.

This protocol evaluates transfer to an unseen development orthomosaic. It is
not an unseen-disaster evaluation: three folds hold out one Hurricane Ian
orthomosaic while other Ian orthomosaics remain in training. Hurricane Laura
remains the untouched final event.

## Registered resampling experiment

The seed-17 candidate was class-only tempered resampling. Within each
training fold, a row from class `c` receives weight:

```text
weight(c) = 1 / sqrt(number of training rows in class c)
```

Sampling uses replacement and keeps the number of draws per epoch equal to the
ordinary training-fold size. This increases exposure to `major damage` and
`destroyed` without also reweighting source identity. It therefore isolates
class imbalance more cleanly than the earlier A06 screen, which used the
combined weight `1/sqrt(class_count * source_count)` under the historical
within-source split.

Each fold used a fresh ordinary-sampling R160 control and a paired resampling
candidate. The initial screen was seed 17: five control runs and five candidate
runs. No historical model replaced these fresh fold-specific controls.

To keep the held-out orthomosaic from selecting its own model, the screen was
preregistered to use the final epoch 30 and confidence threshold
0.50. The held-out fold must not choose a checkpoint, threshold, stopping
point, resampling strength, or any other hyperparameter.

## Seed-17 result

All 10/10 runs, 300/300 scientific epochs, and 10/10 fixed evaluations
completed. Each condition contains exactly 3,242 unique out-of-fold buildings;
the control and candidate populations and labels are paired exactly.

| Metric | Control | Resampling | Delta |
|---|---:|---:|---:|
| Pooled macro F1 | 0.42358 | 0.42732 | +0.00374 |
| Equal-orthomosaic mean macro F1 | 0.38561 | 0.38387 | -0.00174 |
| Combined major/destroyed safety recall | 0.64069 | 0.54161 | -0.09908 |
| Exact major-damage recall | 0.31957 | 0.26087 | -0.05870 |
| Exact destroyed recall | 0.68013 | 0.58923 | -0.09091 |
| Dangerous false negatives | 272 | 347 | +75 |

The small pooled macro-F1 gain does not compensate for the safety regression.
The candidate fails the primary-recall gate, increases dangerous false
negatives, and exceeds the -0.05 supported-cell recall guardrail in four cells:
Kennedy Green major (-0.15816), Kennedy Green destroyed (-0.16667), Ft Myers
destroyed (-0.12162), and Ida destroyed (-0.05797). The single Idalia
destroyed case remains descriptive and does not enforce the cell guardrail.

The decision is therefore `REJECT_AT_SEED17_GUARDRAIL_FAILURE`. This is a
rejection of the exact `1/sqrt(training-fold class count)` seed-17 candidate,
not evidence that every possible imbalance treatment or resampling method is
harmful. The failed preregistered gate does not justify seeds 29/43 for this
candidate.

## Evaluation and decision rule

Recall has operational priority. The executed code treats the primary safety
quantity as the fraction of true `major damage` or `destroyed` buildings
predicted as either severe class. The candidate may lose at most `0.01`
absolute macro F1, not 0.01 percent.

Seed 17 was eligible for later seeds only if all of the following held:

1. pooled severe-class recall improves;
2. dangerous false negatives do not increase;
3. equal-orthomosaic mean macro F1 changes by at least `-0.01`;
4. no severe source/class cell with at least 20 validation examples loses more
   than 0.05 recall.

If a future candidate reaches seeds 17, 29, and 43, a `KEEP` additionally
requires a positive
paired 95% uncertainty interval for the severe-recall improvement. Macro F1,
weighted F1, balanced accuracy, per-class precision/recall/F1, confusion
matrices, calibration when viable, segmentation metrics, and per-event and
per-source results remain mandatory even when they are not the primary gate.

## Open wording conflict and meaning of bootstrapping

The preregistration prose is inconsistent in two places. Some passages apply
the -0.01 floor to equal-orthomosaic macro F1 while the executed gate applies
it to pooled macro F1. Some passages describe the severe-recall primary as the
mean of the two exact class recalls while the executed metric is a binary
severe-versus-safe recall. This must be resolved before another experiment.
It does not change the seed-17 decision: both macro-F1 versions pass the floor
(+0.00374 pooled and -0.00174 equal-orthomosaic), while both recall versions
decline (-0.09908 binary safety recall and -0.07480 mean exact recall).

The recommended interpretation is statistical bootstrapping of paired
predictions, not training an ensemble of bootstrap datasets. A future analysis
should resample orthomosaics, then buildings within the sampled orthomosaics,
while preserving the control/candidate pairing; after multiple seeds exist,
the seed dimension can also be resampled. This estimates uncertainty without
adding a second training treatment.

The advisor's intended meaning was not confirmed in the meeting. Training-time
bagging is therefore not selected or authorized. Statistical bootstrap code
should be prepared only after predictions exist or after the advisor confirms
that interpretation.

## Reproducibility and artifacts

- Split configuration: `configs/yolov8_uav_orthomosaic_looo.json`
- Seed-17 configuration:
  `configs/yolov8_uav_orthomosaic_resampling_seed17.json`
- Metadata builder/auditor:
  `scripts/build_and_audit_yolov8_uav_orthomosaic_looo.py`
- Seed-17 executor:
  `scripts/run_yolov8_uav_orthomosaic_resampling_seed17.py`
- Independent result validator:
  `scripts/validate_yolov8_uav_orthomosaic_resampling_seed17_results.py`
- Aggregate audit:
  `reports/yolov8_uav/Y8-UAV-ORTHO-LOOO-v1/split_audit_summary.json`
- Seed-17 result:
  `reports/yolov8_uav/Y8-UAV-ORTHO-RESAMPLE-S17/summary.json`
- Independent result QA:
  `reports/yolov8_uav/Y8-UAV-ORTHO-RESAMPLE-S17/validation.json`
- Local row-level manifests:
  `outputs/local_context/yolov8_uav_orthomosaic_looo/`
- Tests: `tests/test_yolov8_uav_orthomosaic_looo.py`

The local manifests are ignored and must never be staged, committed, pushed,
or published. They preserve legacy role columns only for traceability; the new
`fold_role` column is authoritative for this protocol. They are metadata, not
ready-to-run training folders.

The audit assignment fingerprint is
`637c861b1fa1533dd0d2f6849146232118b51a1a9388cd34ec25cb7847cdfc65`.

## Next decision gate

`MIGUEL_RESOLVES_THE_METRIC_WORDING_FOR_FUTURE_EXPERIMENTS_AND_DECIDES_WHETHER_TO_AUTHORIZE_STATISTICAL_BOOTSTRAP_OR_FIRST_CLARIFY_THE_ADVISORS_INTENT`.
