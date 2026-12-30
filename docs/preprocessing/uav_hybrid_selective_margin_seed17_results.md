# Selective YOLO correction: joint objective failed at seed 17

Reviewed 2026-10-13. `UAV-HYBRID-SELECTIVE-MARGIN020-R160-S17`.
**Decision: REJECT for this fixed rule at seed 17 — it does not improve both macro F1 and severe recall over the constituents.**
This is not a rejection of all possible ensembles. No additional margin, rule, model or seed was evaluated.

The frozen rule keeps MobileNet except for class 1 (minor damage) versus YOLO class 2/3, when `p_mobile[1]-p_mobile[yolo_class]<=0.20`; preserve the YOLO subclass. Class 0 and two-severe disagreements remain MobileNet. The threshold was fixed before scoring. See the [frozen protocol](uav_hybrid_selective_margin_seed17.md).

All **3,242 unique buildings in five complete orthomosaics**, one held-out source per original 4+1 round, seed 17/final epoch 30. Both baselines reproduce exactly. Pooled four-class F1 includes misses and extra detections; severe recall uses unchanged confidence/mask matching, not any-proposal binary alerts. No new training, model construction or forward.

## Whole-set result

| System | Macro F1 | Weighted F1 | Balanced accuracy | Equal-source macro F1 | Severe recall | Severe FN | False severe alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 0.42357982 | 0.47072584 | 0.48517688 | 0.38561448 | 0.64068692 | 272 | 597 |
| MobileNet hybrid | 0.51657236 | 0.55198696 | 0.54539230 | 0.44329904 | 0.59577279 | 306 | 344 |
| Selective margin 0.20 | 0.51562735 | 0.55182416 | 0.54597498 | 0.44226400 | 0.60105680 | 302 | 352 |
| Prior fixed severe union | 0.47876708 | 0.52336954 | 0.55824331 | 0.43202939 | 0.73976222 | 197 | 718 |

Neither preregistered objective passes: macro F1 must exceed 0.5165723599624144 and severe recall must exceed 0.6406869220607662.
Versus MobileNet: macro F1 −0.00094501; severe recall +0.00528402, four additional severe buildings recognized and eight additional false alerts (six matched nonsevere buildings and two extra detections). No severe recovery is lost relative to MobileNet.
Versus YOLO: macro F1 +0.09204753, severe recall −0.03963012, 30 additional severe misses and 245 fewer false alerts. Pairing identifies 75 recoveries but 105 losses relative to YOLO; the net loss is 30.
Only 20 of 8,467 saved proposals are overridden;12 exceed unchanged confidence 0.50. The correction is too limited to reach the severe-recall goal. This observation does not independently prove that overconfidence caused the failure.

## Per-class results

| Class | Support | Precision | Recall | F1 | Foreground IoU |
|---|---:|---:|---:|---:|---:|
| no damage | 1520 | 0.63259669 | 0.75328947 | 0.68768769 | 0.82544756 |
| minor damage | 965 | 0.40250261 | 0.40000000 | 0.40124740 | 0.79268765 |
| major damage | 460 | 0.42272727 | 0.40434783 | 0.41333333 | 0.76537896 |
| destroyed | 297 | 0.50681199 | 0.62626263 | 0.56024096 | 0.68170222 |

Confusion rows: no/minor/major/destroyed; columns: no/minor/major/destroyed/missed.

```text
1145 289 48 19 19
394 386 115 50 20
97 104 186 59 14
15 56 24 186 16
```

Major-damage recall remains 0.40435, identical to MobileNet; destroyed recall rises by one correctly classified target, from 185/297 to 186/297. Some recovered major targets are assigned destroyed, increasing combined severe recall without increasing exact major recall.

## Source and event breakdown

| Held-out source | Buildings | Macro F1 | Severe recall | Severe FN | False severe alerts |
|---|---:|---:|---:|---:|---:|
| 1001-Kennedy-Green-Mobile-Homes.geo.tif | 988 | 0.41733330 | 0.64090909 | 79 | 197 |
| 1001-San-Carlos-Island.geo.tif | 577 | 0.51307920 | 0.58593750 | 53 | 39 |
| 1002-Ft-Myers-Beach-TFD.geo.tif | 761 | 0.57826474 | 0.70351759 | 59 | 63 |
| 20210902-LA-DIV-01.geo.tif | 342 | 0.40744816 | 0.51891892 | 89 | 31 |
| 20230830-SteinhatcheeRiver.geo.tif | 574 | 0.29519461 | 0.12000000 | 22 | 22 |

| Event | Buildings | Macro F1 | Severe recall |
|---|---:|---:|---:|
| Hurricane Ian | 2326 | 0.52012821 | 0.65082267 |
| Hurricane Ida | 342 | 0.40744816 | 0.51891892 |
| Hurricane Idalia | 574 | 0.29519461 | 0.12000000 |

All imagery is UAS. Three separately held-out Ian sources do not constitute an unseen-Ian evaluation. Idalia has only one destroyed target, limiting its robustness assessment.
Three of four inherited YOLO safeguards fail: severe recall, severe FN and supported severe-class cells. The equal-source macro F1 floor passes. Compared with YOLO, destroyed recall drops 0.125 in Kennedy and 0.11486 in Ft.Myers; major recall drops 0.08333 in Idalia. These are supported cells with at least 20 examples.

## Geometry, calibration and visual evidence

Original geometry is unchanged:3,173 matched targets, 69 misses, 403 extra detections; coverage 0.97871684, missed rate 0.02128316, mean IoU 0.64033201, foreground IoU 0.79400486, Dice 0.87291646.
Class-aware mask AP50=0.37820622, AP50:95=0.19087684. Full per-class AP and source/event/modality breakdowns are saved in the ignored comparison JSON.
Diagnostic localization-confidence Brier=0.35615399, ECE=0.35475621. The discrete rule has no four-class probability distribution; saved MobileNet probabilities are explicitly upstream scores, not fused calibration.
Five paired sheets/60 individual panels show the same 20 registered representatives, four per source. All five sheets were visually inspected. There are 0 eligible overrides in these representatives; candidate panels preserve MobileNet labels and shared RGB/targets/geometry. Existing errors remain visible. These examples do not demonstrate the four recoveries and are not a prevalence sample. No representatives were selected after inspecting the new result.

## Verification and boundaries

Twelve behavioral tests and five alpha-validity tests PASS. Native verification checks 748 source/weight hashes and 61,746 input/reference hashes, source/building/group/hash isolation, complete five-round coverage and original classifier receipts. Both baseline metric breakdowns reproduce exactly. Zero scientific model forwards, training and final-event asset reads.
Independent standard-library QA performs 33,721 checks: every proposal class decision, pairing and geometry/score preservation; upstream probability semantics; pooled and source/event/modality confusion-derived metrics; success criteria and override counts; input/output/source hashes, severe recoveries/losses and all five prior state namespaces/cancellation markers. AP/calibration use the unchanged native evaluator; independent arithmetic specifically verifies confusion/severity/geometry, not a second AP/calibration implementation.
Cached execution including native checks and visuals took 83.73 seconds. The original evaluation files preserve the pre-review PENDING label.
The [aggregate export](../../reports/comparisons/selective-margin.json) records the reviewed REJECT decision alongside that earlier label.
The hypothesis used previous development results; one seed, annotation-centered crops, in-sample TRAIN proposals, possible pretraining overlap and unresolved cross-source flight/perceptual links remain limitations. Laura stays sealed. No unseen-event claim. No independent confirmation or additional margin/rule/seed/model run is authorized.

Versionable additions: fixed config, evaluator, tests, frozen protocol and this results record. README/registry updated; ignored plan/workflow/state/advisor progress and review records synchronized. No source imagery/data, generated predictions/images, weights, private notes or credentials enter versionable paths. No dependency, external service, Git/remote, publishing or deployment.
Next action: review this failed fixed rule with Miguel/advisor. Any different experiment requires separately bounded authorization.

Reproducible independent review: `outputs/local_context/uav_hybrid_selective_margin_seed17/review/independent_review.py`. Reviewed Spanish summary: `outputs/local_context/uav_hybrid_selective_margin_seed17/review/resultado_revisado_es.md`.
