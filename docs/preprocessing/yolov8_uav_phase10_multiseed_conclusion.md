# YOLOv8 UAV phase-10 three-seed conclusion

## Answer-first conclusion

Phase 10 is complete. R160 and M10 both pass the registered three-seed screen
and therefore receive `NEEDS FULL DATA`; neither receives `KEEP`. R160 is the
recommended provisional base for phase 11 because it produced the largest
mean equal-source macro-F1 improvement and won all three paired seeds.

Phase 11 was not started. Hurricane Laura remained sealed.

## Controlled design

Nine comparable runs were used: baseline, R160, and M10, each with paired
seeds 17, 29, and 43. Every run used the same 3,242 effective buildings,
2,270/972 train/validation roles, five sources, initial COCO weights, 30
epochs, batch 16, CPU backend, disabled mixed precision, zero augmentation,
UAV-P01 alpha validity, and registered checkpoint/threshold selection.

The primary metric is the simple mean of the five source-level macro-F1
values. This gives every source equal decision weight.

## Three-seed evidence

| Candidate | Primary delta by seed 17 / 29 / 43 | Wins | Mean primary delta | Mean major recall delta | Mean destroyed recall delta | Mean dangerous FN delta | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| R160 | +0.05126 / +0.04790 / +0.04062 | 3/3 | **+0.04659** | -0.01932 | +0.04815 | -1.00 | `NEEDS FULL DATA` |
| M10 | +0.02716 / +0.02420 / -0.01477 | 2/3 | +0.01219 | -0.00725 | +0.01111 | +2.67 | `NEEDS FULL DATA` |

Both candidates satisfy all registered requirements: positive mean primary
delta, wins in at least two of three paired seeds, mean `major damage` recall
drop no worse than 0.05, mean `destroyed` recall drop no worse than 0.05, and
passing geometry/validity/leakage/artifact checks.

R160's mean equal-source macro F1 was 0.55209 versus baseline 0.50550. Mean
pooled macro F1 was 0.64871 versus 0.62443; mean building coverage was 0.97085
versus 0.94959; and mean alpha-aware mask mAP50-95 was 0.44407 versus 0.39667.
Its mean source-level macro-F1 deltas were positive for all five sources.

M10's mean equal-source macro F1 was 0.51769. It is less stable: seed 43 lost
the primary comparison, lowered `major damage` recall by 0.12319, and added 14
dangerous false negatives. This does not break the registered mean guardrails,
but it makes M10 a weaker base for the next phase.

## Candidate decisions

- `Y8-UAV-R160`: `NEEDS FULL DATA`; advance to phase-12 five-seed
  confirmation and use provisionally as the no-augmentation phase-11 base.

- `Y8-UAV-M10`: `NEEDS FULL DATA`; eligible for five-seed confirmation but
  not selected as the phase-11 base.

- `Y8-UAV-O01` partial corrected-polygon Oracle: `BLOCKED` as a uniform
  five-source treatment because corrections cover only 51.82% of cases and
  source coverage is confounded.

- R128: `NEEDS FULL DATA` from pretraining geometry/cost evidence only; it was
  not promoted because R160 was the approved resolution screen.

- R192 and R256: `BLOCKED` at the pretraining time gate and not required after
  R160 passed the screen.

## Why this is not KEEP

The approved protocol uses seeds 17, 29, and 43 as a screening stage. A
candidate that passes advances but cannot become final after only three
seeds. Phase 12 must add paired seeds 59 and 71 to the finalists, re-evaluate
stability by source/event/class, and only then freeze the final configuration.
The execution plan says "at least three" seeds; the stricter five-seed
confirmation satisfies that requirement.

The provisional phase-11 reference is therefore R160 with 0% added margin and
no augmentation. It must not be described as a final selected preprocessing
pipeline, and R160 must not be combined with M10 without a separate controlled
experiment.

## Integrity and limitations

All nine reports record 30 completed/evaluated checkpoints, all 570
checkpoint-threshold pairs, exact phase-7 evaluation targets, zero
augmentation, and zero references or source reads for Hurricane Laura. The
result supports only within-source development validation, not transfer to a
new disaster.

Some seed-29 wall-clock durations include a period when the computer slept.
This affects timing records only; the saved training state and scientific
metrics remain valid.

Machine-readable evidence is stored in
`reports/yolov8_uav/Y8-UAV-P10/phase10_three_seed_screen.json`.
