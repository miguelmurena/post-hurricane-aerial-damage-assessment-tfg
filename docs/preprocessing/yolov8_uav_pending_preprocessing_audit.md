# YOLOv8 UAV pending-preprocessing closure audit

## Status

**Audit ID:** `Y8-UAV-PENDING-PREPROCESSING-AUDIT-v1`  
**Date:** 2026-09-01  
**Result:** `PASS — ONE PRIMARY PREPARATION CANDIDATE, ONE OPTIONAL FOLLOW-UP`  
**Training authorization:** none

Miguel authorized an audit without training after the five-seed confirmation
selected R160 and rejected H/V flips. This audit reviews the frozen 67-row,
16-family phase-11 matrix together with all later completed evidence. It does
not load a model, start an epoch, create a dataset, access an external service
or read Hurricane Laura.

The audit does not silently reduce the approved phase-11 scope. The original
scope called for every non-approved row to be repeated. The recommendation to
stop low-value rows is therefore a proposed owner scope change that requires
Miguel's explicit approval.

## Current evidence boundary

The only performance-improving deterministic image decision confirmed over
five paired seeds is R160. UAV-P01 remains a fixed validity safeguard, not a
performance treatment. R160 improves mean equal-source macro F1 by +0.04617
over B00 with a paired 95% interval [+0.02491, +0.06743]. H/V flips are
rejected because their interval crosses zero. Gaussian noise, masking,
context margins, denoising, auto-contrast, rotations and crop shifts have not
shown a safe, stable benefit.

These are paired results within five known sources. They do not demonstrate
unseen-source, unseen-region or unseen-event generalization.

## Recommendation

### Primary: prepare P07 GSD03 at the selected R160 control, without training

The strongest remaining dataset-specific image hypothesis is physical-scale
variation. The five known sources span 3.0847 to 12.7000 cm/pixel. The
registered `Y8-UAV-P07-GSD03` row was frozen against B00-96, its exact
two-stage renderer was never implemented, and the current selected control is
R160.

The recommended next action is therefore not a training run. It is a
candidate-specific no-training audit for the proposed
`Y8-UAV-P07-GSD03-R160` treatment. Before any timing epoch, that audit must:

1. define candidate and R160 control with one changed variable;
2. prove that the operation changes physical-scale handling rather than only
   adding a redundant resize;
3. quantify changed pixels, upsampling and effective scale by source/class;
4. show the same representative TRAIN-only buildings;
5. keep alpha, masks, boxes, padding and VALIDATION behavior correct;
6. retain the frozen split and Laura seal;
7. expose that Steinhatchee is 12.70 cm/pixel and cannot gain information by
   being upsampled to 3 cm/pixel.

If the operation is equivalent to R160 or only introduces interpolation, it
should close without training. If it isolates a meaningful treatment and all
gates pass, Miguel would then review it before separately authorizing a
metric-blind timing epoch.

This proposal changes the registered control from B00-96 to the selected R160
pipeline, so it is not authorized merely by this audit.

### Secondary: optional A05 mild-shadow stability check

`Y8-UAV-A05-SHADOW10-25-R160` is the only completed pending treatment with a
favorable severe-class signal that could justify more seeds. On seed 17 it
improves major/destroyed recall by +0.05072/+0.03333 and reduces dangerous
false negatives by 10. However:

- equal-source macro F1 falls -0.01129;
- Ft Myers falls -0.08545;
- building coverage falls -0.03704;
- Dice and foreground mean IoU fall -0.03354/-0.03077.

Seeds 29 and 43 could determine whether the safety signal is stable, but this
is a secondary safety-focused question, not the strongest route to higher
overall efficacy. It should be considered only after an explicit owner
decision and never be combined with GSD treatment before both pass alone.

## Family-by-family closure proposal

| Family | Recommendation | Reason |
|---|---|---|
| P00 | Do not advance | Owner-deferred and dark RGB is not a validity signal |
| P02/P03 | Closed | Auto-contrast and median filtering lack stable YOLO benefit |
| P04/P05 | Do not advance remaining grid | Zero context/original polygon selected; further margins are a parameter sweep without new mechanism |
| P06 | Close with R160 | Five-seed `KEEP`; R256 not selected and larger sizes are costly/upscaled |
| P07 | Prepare GSD03-R160 audit | Real 3.08–12.70 cm/pixel heterogeneity remains untested |
| P08 | Do not advance | Native YOLO pretraining already expects RGB/255; other standardizations mismatch it |
| P09 | Do not advance | Unchanged context selected; black and attenuated exterior did not improve classification safely |
| A01 | Closed | Five-seed flips rejected; ROT3 closed; larger rotations unsafe |
| A02 | Do not advance | Five-seed photometric interval crosses zero and destroyed recall fails |
| A03/A04 | Do not advance | Translation/crop/zoom/degradation are unstable, unsafe or detail-destructive |
| A05 | Optional seeds 29/43 for mild shadow | Severe recall improves, but primary and segmentation metrics decline |
| A07 | Closed | Gaussian operational `REJECT`; later seeds prohibited |
| M01 | Blocked | No matched local DSM and no download authorized |
| XE confirmations | Not preprocessing candidates | Limited evaluation diagnostics with insufficient minority support |

## Consequences of the decision

There are three owner choices after this audit:

1. approve only the no-training GSD03-R160 preparation;
2. authorize the A05 seed-29/43 follow-up instead, accepting that it targets
   safety stability rather than higher primary performance;
3. approve the proposed scope reduction and freeze UAV-P01 + R160 without
   flips or other image treatment.

No option is selected by this audit. Hurricane Laura remains sealed until the
entire pipeline, model, checkpoint and threshold rules are frozen.

## Reproducibility and safety

- Frozen matrix:
  `configs/yolov8_uav_phase11_registry_repeat.json`
- Frozen matrix report:
  `reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/candidate_matrix.csv`
- Machine-readable audit:
  `reports/yolov8_uav/Y8-UAV-PENDING-PREPROCESSING-AUDIT-v1/audit.json`
- Automated checks:
  `tests/test_yolov8_uav_pending_preprocessing_audit.py`

Models loaded: 0. Epochs started: 0. New candidate metrics: 0. External
accesses: 0. Laura references/source reads: 0/0.

## Subsequent owner action and P07 result

Miguel subsequently authorized the primary preparation under the selected
R160 control, still without timing or training. The candidate-specific audit
implemented the two-stage 3 cm renderer over all 3,242 frozen buildings.

`Y8-UAV-P07-GSD03-R160` is now `REJECT — REDUNDANT PHYSICAL SCALE,
INTERPOLATION ONLY`. The intermediate image reaches 3 cm/pixel within a
maximum 0.3922% rounding error, but fitting the same tight crop to the same
R160 content dimensions makes the final physical-scale delta exactly 0 for
every building. RGB values change slightly (mean absolute difference
0.833/255), while geometry, labels and validity do not change. No model,
timing epoch or scientific epoch was used.

Miguel then approved the proposed reduction of the remaining phase-11 scope
without additional training. A05 seeds 29/43 remain unrun and unauthorized;
their favorable severe-class seed-17 signal is preserved as an advisor
question rather than relabelled as a formal `REJECT`. The development pipeline
is frozen as UAV-P01 + original tight polygon crop + R160 + native RGB/255,
with no augmentation. See
`docs/preprocessing/yolov8_uav_preprocessing_freeze_advisor_rationale.md` and
`reports/yolov8_uav/Y8-UAV-PREPROCESSING-FREEZE-v1/decision.json`.
