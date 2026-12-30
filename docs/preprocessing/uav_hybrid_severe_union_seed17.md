# Fixed severe-class union of YOLO and MobileNet — seed 17

Prepared 2026-10-12, `UAV-HYBRID-SEVERE-UNION-R160-S17`. Scientific **PENDING**.
Miguel authorized this cached evaluation with “vale vamos a probar eso” after
the exact rule and its false-alarm risk were proposed. Assistant execution is
limited to this one saved-prediction comparison; no model training or inference.

## Hypothesis and frozen rule

The five-source MobileNet hybrid improves macro F1 (0.51657 versus YOLO 0.42358)
but recognizes fewer severely damaged buildings (59.58% versus 64.07%). The two
classifiers may make complementary errors on identical proposals. Preserve
MobileNet's prediction except when MobileNet predicts class 0/1 and the original
YOLO proposal predicts class 2/3; then use that YOLO class. When both predict
severe damage, keep MobileNet's class. This is a four-class prediction override,
not a separate binary crop alert or a new segmentation method.

Pair proposals by the saved `proposal_index`, never by true labels or target
mask overlap. The decision function receives only the two prediction lists;
class, identity and unchanged localization score determine the output. Target
labels, masks, IoU and source identity are used only to audit pairing and score
the already-frozen predictions. No threshold search, new NMS, probability
averaging, learned weighting or per-source rule. Confidence/mask-match remain
0.50 and original YOLO geometry/localization confidence is preserved.

The class override has no four-class probability distribution. Do not relabel
MobileNet softmax values as fused probabilities. Retain upstream values only
for traceability; detection-confidence calibration is diagnostic, with no fused
four-class calibration claim.

## Controlled comparison and population

Use all 3,242 paired buildings in the five original 4+1 source holdouts, with
each building evaluated once by models trained on the other four complete
orthomosaics. Seed 17/fixed epoch 30. Reuse the completed
[five-source results](uav_hybrid_five_orthomosaics_seed17_results.md), masks and
native verified receipts. Original outputs and old consumed gates remain intact.
All 8,467 saved proposals pair exactly;3,576 pass confidence 0.50, with no eligible
confidence ties. The whole-set score includes misses and extra detections.

Report pooled and equal-source macro F1, weighted F1, balanced accuracy,
per-class precision/recall/F1, confusion, severe recall/FN/false alerts, coverage,
mean/foreground/per-class IoU, Dice, mask AP and diagnostic calibration, split
by source/event/modality. Reconstruct both baselines before scoring the rule.
Show exact differences from each constituent and unchanged mask geometry.
Use the same 20 representatives selected before this candidate, across all five
sources, for paired YOLO/MobileNet/fused mask-label panels.

The desired tradeoff is higher severe recall than YOLO while retaining as much
of MobileNet's macro F1 as possible. Report whether both macro F1 and severe
recall exceed YOLO; also apply the existing source/minority-class safeguards.
No false-alarm budget was agreed; neither aggregate improvement nor safeguard
passing automatically produces a KEEP decision.

## Scope, verification and limitations

Independent ignored output:
`outputs/local_context/uav_hybrid_severe_union_seed17/`. Freeze config, source
and input hashes before scoring. Native baseline registration verifies source,
building/group/hash isolation and full coverage; models/forwards and network
are blocked during evaluation. No repair inference or fallback when inputs
change. Preserve partial/completed outputs; no automatic retry or extra rule.

Ten synthetic behavioral tests cover all 16 class pairs, subclass preference,
unchanged inputs/geometry/confidence, probability semantics, target/source
independence, reordered proposals, identity/count mismatches, mislabeled/
duplicate buildings and unchanged confidence eligibility.

This rule was proposed after inspecting development results: the experiment is
exploratory, even though the rule is frozen before scoring. One seed, known
sources, annotation-centered upstream crops, in-sample TRAIN proposals,
possible pretraining overlap and unresolved cross-source flight/perceptual links
remain limitations. It cannot resolve the existing overfitting concern or
establish unseen-event generalization. Hurricane Laura stays sealed. No new
training/inference/dependency/download/external service/Git/deploy is authorized.

Run the single cached evaluation in the existing local environment:

```bash
.venv/bin/python -m scripts.uav_hybrid_severe_union evaluate
```

The completed output can be checked with `verify` without scoring another rule.
This command is executed by the assistant within Miguel's explicit cached-test
authorization; it does not reopen any manual model-training launch.

Versionable changes: config, cached-evaluation script, behavioral tests, this
protocol, README and the scientific registry. Private execution plan/workflow/
candidate state/advisor progress and all generated outputs remain ignored.
No source image, prediction dataset, model weight or credential is added to
versionable paths. Final scientific decision remains PENDING after review.
