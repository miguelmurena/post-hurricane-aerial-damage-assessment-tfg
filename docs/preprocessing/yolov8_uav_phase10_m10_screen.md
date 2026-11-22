# YOLOv8 UAV phase-10 10% margin screen

## Status

**Experiment:** `Y8-UAV-M10`  
**Reference:** `Y8-UAV-B00`  
**Seeds:** 17, 29, 43  
**Decision:** `NEEDS FULL DATA`  
**Phase-11 selection:** not selected; retain original 0% margin  

## Dataset-specific hypothesis

The 10% margin candidate tests whether nearby context and imperfect released
polygon placement contain useful damage evidence. It changes only the crop
margin: the output remains 96x96 and the split, initial weights, 30 epochs,
checkpoint/threshold selection, alpha validity policy, and zero-augmentation
control remain identical to the paired baseline.

The expected risk is loss of target-building detail. The mean training polygon
share falls from 53.70% to 37.17% of the fixed canvas. The same 20 validation
buildings were inspected before training: the context was present, masks
remained aligned, and no empty or wrong-building crop was observed.

## Paired results

| Seed | Selected epoch | Threshold | Equal-source macro F1 | Delta vs baseline | Major recall delta | Destroyed recall delta | Dangerous FN delta |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 17 | 16 | 0.65 | 0.53123 | +0.02716 | +0.09420 | -0.03333 | -8 |
| 29 | 28 | 0.75 | 0.52069 | +0.02420 | +0.00725 | -0.02222 | +2 |
| 43 | 28 | 0.65 | 0.50115 | -0.01477 | -0.12319 | +0.08889 | +14 |
| **Mean** | — | — | **0.51769** | **+0.01219** | **-0.00725** | **+0.01111** | **+2.67** |

The candidate won the primary paired metric in two of three seeds. Its mean
primary delta is positive, and its mean `major damage` and `destroyed` recall
drops remain within the registered 0.05 limits. Geometry, validity, leakage,
and artifact checks also passed. It therefore passes the registered
three-seed screen.

The result is not strong enough to select M10 as the phase-11 base. Seed 43
reverses the primary gain, reduces `major damage` recall materially, and adds
14 dangerous false negatives. Across sources, mean macro-F1 deltas were
+0.01562 for Kennedy Green, +0.03868 for San Carlos, +0.00603 for Ft. Myers
Beach, -0.02909 for Louisiana DIV-01, and +0.02973 for Steinhatchee River.

Mean pooled metrics across the three M10 runs were macro F1 0.63041, weighted
F1 0.64116, balanced accuracy 0.62360, building coverage 0.96228, and
alpha-aware mask mAP50-95 0.39486.

## Decision

`NEEDS FULL DATA`, not `KEEP`. M10 is eligible for later five-seed
confirmation because it passed every registered screen check, but it is not
selected for phase 11. The phase-11 provisional base remains R160 with the
original 0% margin. R160 and M10 must not be combined on the basis of these
independent screens.

Hurricane Laura remained sealed: zero references and zero source reads were
recorded in all baseline and candidate runs. The claim is limited to
within-source development validation.

The machine was put to sleep during some seed-29 runs, which inflated their
wall-clock times but did not change model state, sample order, checkpoints, or
scientific metrics. M10 seed 43 trained without that interruption in 40.10
minutes.
