# YOLOv8 UAV phase-10 160-pixel screen

## Status

**Experiment:** `Y8-UAV-R160`  
**Reference:** `Y8-UAV-B00`  
**Seed:** 17  
**Date:** 2026-08-10  
**Decision:** `NEEDS FULL DATA`

This is the first controlled model comparison in phase 10. It changes only
the square model input from 96x96 to 160x160 pixels. The same 3,242 effective
buildings, 2,270/972 train/validation roles, split groups, initial weights,
30 epochs, seed 17, batch 16, CPU backend, disabled mixed precision, zero
augmentation, checkpoint/threshold selection rule, UAV-P01 alpha policy, and
sealed final event were retained.

Hurricane Laura produced zero references and zero source reads. All 30 epochs,
30 checkpoints, 570 registered checkpoint/threshold pairs, source/event/class
slices, and dangerous-false-negative audits passed.

## Registered result

The registered rule selected epoch 30 and confidence threshold 0.65 for
`Y8-UAV-R160`. The baseline selected epoch 24 and threshold 0.60. These choices
were made independently by the same frozen selection rule; Ultralytics'
`best.pt` was not used as the authoritative checkpoint.

| Metric | 96 px baseline | 160 px seed 17 | Change |
|---|---:|---:|---:|
| Pooled macro F1 | 0.62635 | 0.64250 | +0.01615 |
| Pooled weighted F1 | 0.64523 | 0.65575 | +0.01052 |
| Balanced accuracy | 0.63126 | 0.63839 | +0.00713 |
| Equal-source macro F1 | 0.50408 | 0.55534 | +0.05126 |
| Equal-event macro F1 | 0.49824 | 0.51499 | +0.01675 |
| Building coverage | 0.96811 | 0.97222 | +0.00412 (4 buildings) |
| Combined `major` + `destroyed` recall | 0.66228 | 0.61404 | -0.04825 |
| Exact `major damage` recall | 0.48551 | 0.41304 | -0.07246 |
| Exact `destroyed` recall | 0.76667 | 0.81111 | +0.04444 |
| Dangerous false negatives | 77 | 88 | +11 (worse) |
| Alpha-aware mask mAP50-95 | 0.38051 | 0.43137 | +0.05086 |
| Foreground mean IoU | 0.84267 | 0.85099 | +0.00832 |
| Dice | 0.89882 | 0.90530 | +0.00647 |

The higher resolution therefore gives a real positive signal for overall
classification balance, cross-source balance, coverage, and mask quality. It
does not give a uniformly safer damage classifier. Its exact `major damage`
recall falls by 7.25 percentage points and it creates 11 more dangerous false
negatives. The `major damage` F1 is almost unchanged (0.48551 to 0.48511)
because higher precision offsets lower recall; that trade is not desirable
when missed severe damage is the safety concern.

## Minority classes and source effects

| Damage class | Baseline F1 / recall | 160 px F1 / recall | Interpretation |
|---|---:|---:|---|
| `no damage` | 0.75219 / 0.75385 | 0.76310 / 0.80000 | Better |
| `minor damage` | 0.52174 / 0.51903 | 0.52397 / 0.52941 | Essentially stable |
| `major damage` | 0.48551 / 0.48551 | 0.48511 / 0.41304 | F1 stable, recall worse |
| `destroyed` | 0.74595 / 0.76667 | 0.79781 / 0.81111 | Better exact class result |

The source slices are heterogeneous:

| Source | Baseline macro F1 | 160 px macro F1 | Severe recall change | Dangerous-FN change |
|---|---:|---:|---:|---:|
| Kennedy Green | 0.47080 | 0.48970 | 0.53030 to 0.34848 | 31 to 43 |
| San Carlos Island | 0.51384 | 0.62399 | 0.56410 to 0.58974 | 17 to 16 |
| Ft. Myers Beach | 0.64183 | 0.74553 | unchanged at 0.84746 | unchanged at 9 |
| Louisiana DIV-01 | 0.59778 | 0.60683 | 0.76786 to 0.75000 | 13 to 14 |
| Steinhatchee River | 0.29613 | 0.31063 | 0.12500 to 0.25000 | 7 to 6 |

Kennedy Green is the principal safety regression: its severe recall falls by
18.18 percentage points and it contributes 12 additional dangerous false
negatives. San Carlos and Ft. Myers improve strongly in macro F1. This uneven
direction is another reason not to treat the pooled gain as a final decision.

Idalia improves slightly from macro F1 0.29613 to 0.31063 and from severe
recall 0.125 to 0.250, but its only validation `destroyed` building is still
predicted as `no damage`. There is no Idalia `destroyed` training example, so
this cell remains too unstable for a strong claim.

## Curves, calibration, and time

The training losses continue to fall late in training while validation
segmentation loss rises from 2.33 at epoch 21 to 3.10 at epoch 30. Validation
classification loss oscillates around 1.04--1.14 while training classification
loss continues downward. This is overfitting evidence even though the frozen
selection rule chooses epoch 30. It reinforces the need to test stability
across seeds rather than extending the epoch count.

Calibration remains diagnostic only. Expected calibration error changes from
0.26174 to 0.27123 (slightly worse), while the Brier score changes from 0.28120
to 0.28012 (essentially stable).

The registered monitor recorded 105.90 minutes inside the training and
validation callbacks. The observed interval from creation of the resolved
training arguments to `training_complete.json` was 120.17 minutes, including
setup and system-load pauses. This is within Miguel's conservative 125.73
minute training budget by 5.57 minutes. The complete checkpoint inference grid
then required approximately another 16 minutes.

The first evaluation process completed all 30 prediction records and aggregate
CSV files but aborted while Matplotlib tried to create report figures through
an interactive macOS backend. No training or predictions were lost. The
figures and summary were finalized from the cached predictions with the
headless `Agg` backend, and the shared runner now fixes that backend before
importing `pyplot`.

## Decision and next gate

**Decision: `NEEDS FULL DATA`.**

The seed-17 result documented above was not sufficient for a decision by
itself. Miguel subsequently authorized the complete paired screen. Seeds 29
and 43 also completed, and R160 improved equal-source macro F1 in all three
paired seeds. Across seeds 17/29/43, the mean primary delta is +0.04659, the
mean `major damage` recall delta is -0.01932, the mean `destroyed` recall delta
is +0.04815, and the mean dangerous-false-negative delta is -1.0. All
registered three-seed checks pass.

R160 therefore advances to five-seed confirmation and is the provisional
phase-11 base. It remains `NEEDS FULL DATA`, not `KEEP`, because the final rule
requires seeds 59 and 71 in phase 12. Phase 11 was not started during this
closure. See `docs/preprocessing/yolov8_uav_phase10_multiseed_conclusion.md`
for the paired comparison against M10 and the complete phase-10 decision.
