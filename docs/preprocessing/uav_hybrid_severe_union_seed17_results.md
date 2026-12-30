# Severe-class union: completed five-source cached comparison

2026-10-12; `UAV-HYBRID-SEVERE-UNION-R160-S17`. Operationally complete and
reviewed; scientific **PENDING**. The fixed YOLO/MobileNet rule improves both
macro F1 and severe recall over YOLO in all five orthomosaics, at a higher
false-alert cost. It retains less macro F1 than the original MobileNet hybrid.

## Fixed rule and comparable evaluation

Use MobileNet except when it predicts no/minor damage and the same original
YOLO proposal predicts major/destroyed; then keep that YOLO class. Both-severe
disagreements retain MobileNet. The rule is recorded in
[the frozen protocol](uav_hybrid_severe_union_seed17.md), unchanged after scoring.
No true class, source label or target-mask matching chooses the prediction.

All 3,242 development buildings are evaluated once, in the five original rounds
of four complete TRAIN sources and one complete evaluation source. Seed 17,
fixed epoch 30 and confidence/mask-match 0.50 unchanged. Same 8,467 saved proposals,
3,576 eligible proposals, masks and baseline prediction caches. The rule changes
2,330 saved class predictions, including 483 eligible proposals. This is a
four-class fused prediction, not a binary any-proposal crop-alert endpoint.
Missed buildings and extra detections remain in the whole-set metrics.

## Whole-set results

| System | Pooled macro F1 | Weighted F1 | Balanced accuracy | Equal-source macro F1 | Severe recall | Severe FN | Severe false alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 0.42358 | 0.47073 | 0.48518 | 0.38561 | 0.64069 | 272 | 597 |
| YOLO→MobileNet | 0.51657 | 0.55199 | 0.54539 | 0.44330 | 0.59577 | 306 | 344 |
| Fixed severe union | **0.47877** | 0.52337 | 0.55824 | 0.43203 | **0.73976** | **197** | 718 |

Of 757 severe buildings, the union recognizes 560, versus YOLO 485 and MobileNet 451.
Relative to YOLO: **75 additional severe recoveries**, zero lost severe cases,
macro F1 +0.05519, severe recall +0.09908 and **121 additional false alerts**.
Those additional false alerts comprise 91 newly flagged matched nonsevere
buildings and 30 extra unmatched severe detections:1.61 additional false alerts
per recovered severe building. False-alert counts are detection counts, not
unique nonsevere buildings or a binary crop-alert denominator.

Relative to MobileNet:109 additional severe recoveries and 374 additional false
alerts, while macro F1 decreases 0.03781. Both comparisons matter; the union
does not retain the complete original MobileNet classification improvement.

## Orthomosaics and minority classes

| Held-out source | Buildings | YOLO macro F1 | Union macro F1 | YOLO severe recall | Union severe recall | Severe recoveries vs YOLO | Additional false alerts vs YOLO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kennedy Green | 988 | 0.29608 | 0.36175 | 0.68182 | 0.78636 | 23 | 65 |
| San Carlos | 577 | 0.42561 | 0.50763 | 0.50000 | 0.66406 | 21 | 16 |
| Ft. Myers | 761 | 0.51427 | 0.53075 | 0.86935 | 0.91960 | 10 | 21 |
| Ida | 342 | 0.38244 | 0.42325 | 0.48649 | 0.58919 | 19 | 10 |
| Idalia | 574 | 0.30967 | 0.33678 | 0.32000 | 0.40000 | 2 | 9 |

All four pooled class F1 values improve over YOLO. Severe recall also improves
in all nine supported major/destroyed source-class cells (support≥20), except
Kennedy destroyed recall, which is unchanged. Idalia has only one destroyed
building; its apparent recall cannot establish robustness for that class.

| Class | Support | Union precision | Union recall | Union F1 | YOLO F1 | MobileNet F1 |
|---|---:|---:|---:|---:|---:|---:|
| No damage | 1,520 | 0.66013 | 0.70921 | 0.68379 | 0.64054 | 0.68769 |
| Minor damage | 965 | 0.41955 | 0.28912 | 0.34233 | 0.28488 | 0.39979 |
| Major damage | 460 | 0.32357 | 0.48043 | 0.38670 | 0.30185 | 0.41564 |
| Destroyed | 297 | 0.37647 | 0.75421 | 0.50224 | 0.46705 | 0.56317 |

Union confusion matrix: rows no/minor/major/destroyed; columns the same four
classes followed by missed localization:

```text
1078  233  127   63  19
 339  279  198  129  20
  80   61  221   84  14
  10   16   31  224  16
```

Grouped event results (macro F1 / severe recall): Ian 0.47574/0.80622 on 2,326
buildings; Ida 0.42325/0.58919 on 342; Idalia 0.33678/0.40000 on 574. All imagery is
UAS. Three Ian sources are held out separately; this is not an unseen-Ian test.

## Geometry, calibration and visual evidence

Identical class-agnostic geometry:3,173 matched buildings, 69 missed, 403 extra
detections, coverage 0.97872, missed rate 0.02128, mean IoU 0.64033, foreground IoU
0.79400 and Dice 0.87292. Per-true-class foreground IoU is
0.82545/0.79269/0.76538/0.68170. Class-aware AP can change with damage labels;
full mask AP and source/event/modality class and confusion metrics are saved in
the local `comparison.json`.

The rule has no calibrated four-class probability distribution. Original
MobileNet probabilities are identified as upstream values; they are never
presented as fused probabilities. Diagnostic localization-confidence calibration
against class-correct mask matching yields Brier 0.37259 and ECE 0.37377; this is
not four-class probability calibration or a threshold-selection exercise.

Five paired sheets and 60 individual panels use exactly the same 20 registered
baseline representatives. All five sheets were visually inspected: shared RGB,
target and mask geometry are preserved; expected severe-class overrides occur,
including genuine recoveries and new false alerts. Panels display all eligible
proposal masks, which may overlap; visual dominance is not the target-matching
decision. The small class-stratified selection is illustrative, not a prevalence
estimate. Images stay under the ignored output path.

## Validation, limits and handoff

Ten behavioral tests and five alpha tests PASS. Native saved-input verification
checks 748 source/weight pins, 61,746 input/reference pins, source/building/group/
hash isolation and complete five-round population; both baselines reproduce
exactly before fusion. No model construction or forward is allowed. Independent
standard-library review performs 33,704 checks: all 8,467 class decisions and
unchanged geometry/scores, honest probability semantics, pooled and every
source/event/modality metric, source/input/output hashes, severe recoveries and
original historical state preservation. Completed artifact verification PASS.
Cached evaluation including native checks/panels took 50.31 seconds.

The union passes all four inherited YOLO safeguards. **Scientific PENDING**:
the hypothesis was formed after inspecting known development results; only one
seed has been evaluated and no false-alert acceptance budget was agreed.
Source holdouts, annotation-centered crops, in-sample TRAIN proposals,
pretraining/flight/perceptual overlap uncertainties and classifier overfitting
remain limitations. This result does not establish unseen-event performance.
Hurricane Laura remains sealed, with zero final-event asset reads.

No additional rule, threshold, seed or model run starts automatically. Next:
Miguel/advisor review the 75 severe recoveries versus 121 extra false alerts;
any independent confirmation requires a separately authorized bounded scope.
Original model-training authorizations and all baseline artifacts remain intact.

Versionable files added: config, cached evaluator, behavioral tests, frozen
protocol and this results record. README and scientific registry updated.
Ignored execution plan/workflow/state/advisor progress and local review records
updated; generated predictions, masks, images and QA remain local and ignored.
No new model weights/data/credentials enter versionable paths; no dependency,
network access, Git/remote operation, publishing or deployment.

Local reproducible review:
`outputs/local_context/uav_hybrid_severe_union_seed17/review/independent_review.py`
and `independent_validation.json`. Spanish summary:
`outputs/local_context/uav_hybrid_severe_union_seed17/resultado_es.md`.
