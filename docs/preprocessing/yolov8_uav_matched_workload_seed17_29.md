# Severe crop alerts at matched review workload

Experiment: `Y8-UAV-MATCHED-WORKLOAD-S17-S29`. Date: 2026-09-15.
Decision: **PENDING**. Cached exploratory analysis completed and independently verified. No automatic KEEP or operational threshold selection.

## Question and hypothesis

The fixed confidence 0.50 OR of ordinary R160 and H/V-flips models recovered 76/86 additional severe crops in seeds 17/29, but required 196/249 additional reviews. The dataset-specific question is whether complementarity remains useful when each single model receives the same review budget, and whether combining two ordinary R160 models can account for a comparable improvement.

Miguel authorized this bounded cached comparison. The protocol, source hashes, deterministic selection rules and chart contract were frozen before computing new outcomes. The study reuses twenty existing epoch 30 caches covering 3,242 unique out-of-fold buildings, 757 severe (460 major, 297 destroyed), across five development orthomosaics. Each source is held out completely once. Three sources belong to Ian; the others to Ida and Idalia. The final event remains isolated and unread.

## Design

Four single-model strategies (R160/flips × seeds 17/29), two within-seed mixed OR strategies, and one ordinary OR pair 17+29 are evaluated. Each crop score is the maximum saved confidence among predicted classes 2/3, with no score when absent. Ensemble score is the maximum available member score. No target label or mask geometry participates in ranking. Predictions are retained post-detector filtering, with cached confidence floor 0.001; absent class scores cannot be reconstructed as probabilities.

The primary comparison fixes reviews inside each source to the existing mixed-OR confidence 0.50 workloads. Seed 17 quotas are Kennedy 535, SanCarlos 136, FtMyers 340, Ida 138, Idalia 65 (total 1214); seed 29 quotas 458,190,296,154,48 (total 1146). Each strategy selects topK scored crops, ties ordered by immutable sample ID. Insufficient scored crops fail closed rather than receiving padded negative scores. All 84 actual selection boundaries were attainable with no cutoff ties.

Secondary comparisons fix only global review count. Full global rank-prefix curves are descriptive and unsmoothed. Both workload anchors and all strategies are retained; neither a best seed nor a threshold is selected. Workload matching is not false-positive-rate matching. Equal-source mean recall, source/event/class stratification, binary confusion matrices, precision, F1, balanced accuracy and false-positive rate accompany pooled results. Calibration is not estimated for maximum detector confidence; it is not assumed to be a calibrated crop probability.

## Primary results

| Strategy | Seed 17 anchor: TP / FP / FN | Seed 29 anchor: TP / FP / FN |
|---|---:|---:|
| Own-seed ordinary R160 | 579 / 635 / 178 | 585 / 561 / 172 |
| Own-seed flips | 603 / 611 / 154 | 587 / 559 / 170 |
| Own-seed mixed OR | 601 / 613 / 156 | 603 / 543 / 154 |
| Ordinary pair 17+29 | 591 / 623 / 166 | 597 / 549 / 160 |

The mixed OR advantage over its ordinary single model is 22/18 severe recoveries at equal source workload, versus 76/86 at the original unequal workloads. This is a descriptive comparison, not a causal decomposition. Against flips alone, mixed OR loses 2 severe recoveries in seed 17 and gains 16 in seed 29; there is no consistent winner. It exceeds the ordinary pair by 10/6 severe recoveries, with no significance claim. The ordinary pair is the same pair under two anchors, not two independent ensemble replicates.

Equal-source mean recall (ordinary/flips/mixed/ordinary-pair): seed 17 67.67/71.89/70.91/69.73%; seed 29 68.52/70.44/71.45/70.54%. The pooled pattern is not reversed by equal zone weighting.

Minority-class review alerts, counting any severe alert regardless of exact predicted class:

| Strategy | Seed 17: major TP / destroyed TP | Seed 29: major TP / destroyed TP |
|---|---:|---:|
| Ordinary | 311 / 268 | 311 / 274 |
| Flips | 339 / 264 | 333 / 254 |
| Mixed | 330 / 271 | 333 / 270 |
| Ordinary pair | 318 / 273 | 319 / 278 |

Mixed OR recovers 7/16 more destroyed crops than flips alone. The ordinary pair recovers still more destroyed crops, but fewer severe crops overall. This tradeoff prevents describing a total-recall win as uniform protection of all severe subclasses. Exact four-class detector and segmentation outputs remain unchanged; this analysis does not rescue failed exact-destroyed recall guardrails or establish the macro F1 after lowering a detector operating threshold.

At globally matched workload, ordinary/flips/mixed/pair recover 566/618/601/589 severe crops at 1214 reviews, and 570/590/603/577 at 1146. The absence of a consistent mixed-versus-flips winner persists. At fixed confidence 0.50 the new ordinary pair produces 1212 reviews:589 TP, 623 FP, 168 FN, recall 77.81%, precision 48.60%.

## Evidence, limitations and decision

Twelve implementation tests passed. A separate standard-library reconstruction read all twenty raw caches without importing the implementation's score, ranking or metric functions. It reproduced 22,694 scores, 35 complete decision sets and all associated metric families, seven complete rank curves, 84 selection boundaries, and both original workload anchors. All 132 historical source/evidence hashes, 13 previous report artifacts, 53 study-registration hashes and 21 generated outputs remained intact. Split/group isolation was verified. Zero new training, model inference, external access or final-event source reads. Original calculation took 16.95 seconds.

Two scientific figures were reviewed for axes, values, labels, scope and clipping. All twelve new sheets of the same 56 previously selected examples were reviewed; original image/target hashes match, no relabeling or new favorable selection. Examples illustrate errors and changed review decisions; they cannot estimate visual-pattern prevalence.

This is a development-only crop-alert ranking study. It does not evaluate discovery of buildings in full scenes, require mask-IoU matching, establish independence between seeds or folds, or measure untouched-event performance. Source-specific cuts merely control review workload and are not a deployable policy. Outcome-informed study selection remains exploratory despite freezing the calculation before its new results. No p-values or confidence intervals are claimed.

Decision **PENDING**: share the tradeoff with the advisor; do not claim mixed-OR superiority over flips alone. Recommend agreeing on review/false-alert budget and the relative cost of missed destroyed versus major buildings before a separately specified selection/evaluation study. No new training is recommended before the meeting. Bootstrap bagging remains untested/deferred; this ordinary-model pair does not constitute a bootstrap ensemble.

Implementation: `configs/yolov8_uav_matched_workload_seed17_29.json`, `scripts/evaluate_yolov8_uav_matched_workload.py`, `tests/test_yolov8_uav_matched_workload.py`. Generated evidence remains ignored under `outputs/local_context/yolov8_uav_matched_workload_seed17_29/`, including frozen protocol/registration, `summary.json`, `decisions.json`, `crop_scores.json`, PNG/SVG figures, original `resultado_es.md`, independent `review_matched_workload.py` / `validation.json`, `visual_review.json` and additive `revision_es.md`. The registry and local operational handoff record completion; no prior scientific code/configuration or registered result was rewritten.
