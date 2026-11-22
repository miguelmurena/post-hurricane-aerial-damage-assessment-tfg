# YOLOv8 UAV phase-9 baseline

## Status

**Experiment ID:** `Y8-UAV-B00`  
**Run ID:** `Y8-UAV-B00__baseline_no_augmentation__seed17`  
**Date:** 2026-08-10  
**Status:** `COMPLETE — BASELINE ESTABLISHED`  
**Protocol:** `Y8-UAV-PROTOCOL-v1`  
**Dataset:** `Y8-UAV-DATASET-v1`

The complete no-augmentation YOLOv8n-seg baseline finished successfully and
is the fixed reference for later phase-specific comparisons. It is a
development baseline, not a definitive model or evidence of transfer to an
unseen source or hurricane.

## Frozen execution

- 2,270 training buildings and 972 validation buildings from the complete
  phase-7 dataset;
- five known UAS sources and all 20 validation source/class cells;
- pretrained YOLOv8n-seg weights with SHA-256
  `a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c`;
- 96x96 input, batch 16, seed 17, 30 epochs, CPU, and automatic mixed
  precision disabled;
- no geometric, photometric, mixing, copy-paste, erasing, or multi-scale
  augmentation;
- the registered alpha-validity loss adapter, with invalid segmentation
  pixels ignored and no dark-RGB missing-data heuristic;
- no early stopping and one local checkpoint saved per epoch.

All frozen-manifest, environment, split, augmentation, alpha-validity, and
final-event checks passed before training. The 972 evaluation masks reproduce
the phase-7 polygon pixel counts exactly. Hurricane Laura remained sealed:
there were zero sealed references and zero final-event source reads.

## Training execution

Training completed all 30 epochs in 52.39 minutes on CPU. Mean measured time
was 85.29 seconds per training epoch plus 18.40 seconds per validation pass.
Peak process memory was approximately 534 MB. The resolved optimizer was
AdamW, and the run produced 30 numbered epoch checkpoints plus `best.pt` and
`last.pt`.

The loss curves show a clear generalization warning. Training segmentation
and classification loss continued to fall, while their validation counterparts
reached early minima and then increased. This is evidence of overfitting in
the baseline. The registered checkpoint/threshold selection rule was not
changed after observing this pattern.

## Registered checkpoint and threshold selection

Every one of the 30 epoch checkpoints was evaluated at all 19 confidence
thresholds from 0.05 through 0.95, for 570 combinations. The highest observed
equal-source macro F1 was 0.50857 at epoch 24 and threshold 0.65. The frozen
rule first retained combinations within 0.005 of that maximum and then
prioritized severe-damage safety. It therefore selected:

| Item | Selected value |
|---|---:|
| Epoch | 24 |
| Confidence threshold | 0.60 |
| Equal-source macro F1 | 0.50408 |
| Equal-event macro F1 | 0.49824 |
| Combined `major` + `destroyed` recall | 0.66228 |
| Minimum of exact `major` and `destroyed` recall | 0.48551 |
| Ignore-aware mask mAP50-95 | 0.38051 |
| Checkpoint SHA-256 | `c2e696991a610518271f24f1677237a73f5f70ff90be2d2b216449c3a25592a4` |

Ultralytics numbers checkpoint files from zero, so the selected epoch 24 is
stored locally as `epoch23.pt`. Ultralytics' automatically generated
`best.pt` was not used for scientific selection.

## Pooled validation results

| Metric | Result |
|---|---:|
| Macro F1 | 0.62635 |
| Weighted F1 | 0.64523 |
| Balanced accuracy | 0.63126 |
| Building coverage | 0.96811 |
| Missed-building rate | 0.03189 |
| Combined `major` + `destroyed` recall | 0.66228 |
| Box precision / recall | 0.65984 / 0.66255 |
| Box mAP50 / mAP50-95 | 0.59759 / 0.59034 |
| Mask precision / recall | 0.65471 / 0.65741 |
| Standard mask mAP50 / mAP50-95 | 0.57432 / 0.37856 |
| Ignore-aware mask mAP50 / mAP50-95 | 0.57497 / 0.38051 |
| Ignore-aware mean IoU | 0.71138 |
| Ignore-aware foreground mean IoU | 0.84267 |
| Ignore-aware Dice | 0.89882 |

The mask metrics exclude alpha-invalid pixels. Building coverage requires an
ignore-aware mask IoU of at least 0.50 at the selected confidence threshold.

### Results by damage class

| Damage class | Support | Precision | Recall | F1 | Ignore-aware foreground IoU |
|---|---:|---:|---:|---:|---:|
| `no damage` | 455 | 0.75055 | 0.75385 | 0.75219 | 0.86834 |
| `minor damage` | 289 | 0.52448 | 0.51903 | 0.52174 | 0.85098 |
| `major damage` | 138 | 0.48551 | 0.48551 | 0.48551 | 0.80823 |
| `destroyed` | 90 | 0.72632 | 0.76667 | 0.74595 | 0.73904 |

The weakest exact class is `major damage`, whose recall is 0.48551. This is
the main minority-class safety limitation of the baseline.

### Results by source and event

| Validation slice | Buildings | Macro F1 | Severe recall | Building coverage | Ignore-aware mask mAP50-95 |
|---|---:|---:|---:|---:|---:|
| Kennedy Green Mobile Homes | 296 | 0.47080 | 0.53030 | 0.96959 | 0.28085 |
| San Carlos Island | 173 | 0.51384 | 0.56410 | 0.96532 | 0.38000 |
| Ft. Myers Beach TFD | 228 | 0.64183 | 0.84746 | 0.96053 | 0.36992 |
| Louisiana DIV-01 | 103 | 0.59778 | 0.76786 | 0.95146 | 0.32719 |
| Steinhatchee River | 172 | 0.29613 | 0.12500 | 0.98837 | 0.20586 |
| Hurricane Ian | 697 | 0.60081 | 0.65244 | 0.96557 | 0.36928 |
| Hurricane Ida | 103 | 0.59778 | 0.76786 | 0.95146 | 0.32719 |
| Hurricane Idalia | 172 | 0.29613 | 0.12500 | 0.98837 | 0.20586 |

The large Idalia gap must not be hidden by the pooled result. Its validation
set contains only one `destroyed` building and its training split contains
none, so its severe-class estimate is especially unstable. Even with that
caveat, the low Idalia macro F1 and severe recall are an important warning
about source/event robustness.

## Dangerous false-negative audit

A dangerous false negative is a true `major damage` or `destroyed` building
that is either missed at mask IoU 0.50 or classified as `no damage` or
`minor damage`. The selected model produced 77 such cases among 228 severe
buildings:

- 66 were true `major damage` and 11 were true `destroyed`;
- 62 were detected but predicted as a safer class;
- 15 were missed at the required mask-overlap threshold.

The repository report contains only aggregated counts by source, event, true
class, and outcome. The sample-level audit remains local and ignored by Git.

## Calibration diagnostic

Detection-confidence calibration was viable as a diagnostic over 976 retained
detections. Its Brier score was 0.28120 and expected calibration error was
0.26174. High-confidence detections were less often class-correct than their
confidence implied, so the model is overconfident. This is not full four-class
probability calibration and must not be interpreted as such.

## Artifacts

The small, sanitized evidence prepared for repository review is under:

```text
reports/yolov8_uav/Y8-UAV-B00/
```

It includes the 570-row selection table, per-epoch AP metrics, confusion
matrix, aggregated dangerous-false-negative counts, and summary JSON. Local
predictions, sample identifiers, curves, masks, checkpoints, and weights are
under:

```text
outputs/yolov8_uav/Y8-UAV-B00/
```

The local output occupies approximately 793 MB, primarily from the 30 epoch
checkpoints. It is ignored by Git and must not be committed or published.

## Interpretation and limitations

- This is validation within five known sources. Different buildings from the
  same orthomosaic deliberately occur in train and validation.
- Centered one-building crops do not prove free detection over a complete
  orthomosaic.
- Checkpoint and threshold selection used development validation, so the
  selected validation numbers are optimistic and are not a final unbiased
  estimate.
- The run uses one registered screening seed. Only the strongest later
  candidates should be confirmed with multiple seeds as required by the
  protocol.
- Evaluation targets use the exact Pillow 9.0.1 polygon rasterizer from phase
  7 because Pillow 12.3.0 changes 18 boundaries by one to four pixels.
- Hurricane Laura remained sealed and cannot be opened until the complete
  system is frozen for the one-time final evaluation.

**Decision:** `BASELINE ESTABLISHED`. Phase 9 is complete. This configuration
is the reference for controlled phase-10 comparisons, but phase 10 must not
start without Miguel's separate explicit request.
