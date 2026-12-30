# R160 + flips with an OR safety alert: seed 17 exploratory evaluation

Date: 2026-09-14. Experiment `Y8-UAV-FLIPS-OR-ALERT-S17`. Decision **PENDING**.
Miguel authorized preparing and manually executing this cached-prediction
analysis. No new training, inference, threshold search, seed or external action.

## Hypothesis and fixed scope

The reviewed seed 17 detectors make partly different errors. A separate safety
alert may recover severe cases while keeping the entire flips detector output
unchanged. The cost to measure is additional false alarms and review workload.
This hypothesis was proposed after viewing development results, so the new
evaluation is exploratory even though the rule is fixed before its execution.

Use all 3,242 original paired out-of-fold building crops, including 757 severe
targets, from the same five whole-orthomosaic holdouts. Both constituent models
were trained without the source they evaluate. No fold, event, crop, polygon,
alpha policy, label, checkpoint (epoch 30) or confidence threshold (0.50) changes.
No final-event imagery is accessed. Five development orthomosaics do not prove
generalization to an unseen event; three sources belong to Ian.

## Two separate outputs and an explicit prediction-only decision

1. **Detector/classification output:** the original complete R160 + flips
   prediction set is unchanged. Its previous four-class and segmentation
   metrics remain identical by construction, not as evidence of a better
   fused classifier. Ground-truth matching remains part of evaluation only.
2. **Safety alert:** for each existing building crop, activate one alert if
   either model has **any** saved proposal of class 2 or 3 with confidence≥0.50.
   A qualifying severe proposal activates the alert even if another proposal
   has a higher nonsevere score. Count each crop once. No probability averaging,
   learned model selection, class relabeling or extra NMS is introduced.

The alert generator receives predicted class, confidence, rank and box only.
Neither true damage labels nor mask-IoU can choose a model or suppress an alert.
In particular, do not reuse the previous error-review `selected_prediction`
helper as the alert generator: its target-IoU matching is an evaluation rule,
not a target-independent inference rule.

Compare R160 alerts, flips alerts and their OR **using the same any-proposal
definition for all three**. Their crop-level recalls are distinct from the
historical matched-mask severe recall (0.64069/0.63804). No direct subtraction
across those metric definitions is reported as a gain from the combination.

## Evaluation, workload and limitations

Per pooled dataset, source and event, report binary TP/FP/TN/FN, confusion matrix,
severe recall, precision, F1, specificity, false-positive rate, balanced accuracy,
alert count and review fraction. Give equal-source means and alert counts for
each original damage class. Undefined denominators are N/A, not invented zeros.
Compare incremental severe recoveries, new false alarms and extra review count
against each constituent, including false alarms per recovered severe case.

A true-positive crop alert means its crop label is severe; it does **not** prove
that the severe proposal localized that target. Report separately how many
severe alerted crops lack any activating severe proposal with mask-IoU≥0.50.
Geometry is assessed after the alert is frozen and never fed back to it. A
background/neighboring proposal can activate a crop alert; this is not a
whole-scene detection evaluation or a claim to improve segmentation.

The JSON also preserves all original detector metrics, including per-class
precision/recall/F1, confusion matrices, segmentation metrics, event/source
breakdowns, modality and the existing diagnostic calibration. The binary OR
output is not a calibrated probability. Prediction caches are post-native-NMS
0.70, confidence floor 0.001, maximum 300 detections; no new masks or network
scores are reconstructed. Original four-class metrics are independently
recomputed from the same cached proposals before reporting.

OR cannot reduce either TP or FP counts relative to either constituent on the
same paired population. Its recall advantage alone is therefore not a selection
criterion. No numerical false-alarm budget was agreed, so no automated KEEP or
claim that the tradeoff is acceptable is allowed. The original flips screen
remains failed under its original criteria. A separate independent confirmation
and an explicit acceptance decision would be needed before adopting the alert.
Future operational use requires two detector inferences; the cache analysis
does not measure production latency.

## Visual evidence and integrity

Generate panels on exactly the same 56 reviewed representatives: all 45 new
severe misses, three recovered severe examples and eight Kennedy nonsevere
losses. Preserve the original selection order within source. Panels show the
original target contour and each model's highest-confidence **activating severe
proposal box**, with individual and combined alert states. Original predicted
mask pixels are unavailable. Do not mistake these boxes for predicted masks.
This sample is outcome-stratified, not blinded, and not a prevalence estimate.
Human review of the new panels remains pending after the terminal command.

Preflight checks the expected branch, ignored output location, analysis
registration, all 100 original runtime/input hashes, ten prediction hashes,
3,242 paired IDs/classes/sources and strict source/group isolation. All 56 image
and original target hashes are rechecked. A missing/changed cache stops the
analysis; no model is loaded to repair it. The script uses the existing Python
environment and Pillow without installing anything.

## Manual command

From any Terminal directory, copy this one command:

```bash
/bin/bash "/path/to/research-workspace/scripts/evaluate_yolov8_uav_flips_or_alerts_seed17.sh"
```

Expected time: seconds to a few minutes, rather than training hours. Completion
prints `COMPLETADO: comparación de alertas con predicciones guardadas.` and the
absolute path to `resultado_es.md`. The same command validates and reuses a
completed result. It refuses changed completed artifacts or a different
registered protocol. A local process lock prevents concurrent writers.

Outputs remain ignored/local under
`outputs/local_context/yolov8_uav_flips_or_alerts_seed17/`: registration,
summary, per-crop alerts, Spanish report, visual panels and execution state.
`--check-only` validates the inputs without calculating the new alert results.
Only that preflight and synthetic tests are run during preparation; Miguel
launches the actual evaluation. No further seed starts automatically.

## Changed files and checks

- `configs/yolov8_uav_flips_or_alerts_seed17.json`
- `scripts/evaluate_yolov8_uav_flips_or_alerts_seed17.py`
- `scripts/evaluate_yolov8_uav_flips_or_alerts_seed17.sh`
- `tests/test_yolov8_uav_flips_or_alerts_seed17.py`
- This scientific record and an appended UAV decision-registry entry.
- Ignored local plan, workflow, state, advisor context and registration.

Thirteen behavioral tests cover confidence boundaries, nonsevere predictions,
multiple proposals, OR combinations, missing denominators, invalid confidence,
target/geometry independence, unchanged original predictions, paired workload,
geometry-only diagnostics and a synthetic end-to-end report with idempotent
rerun/tamper rejection. Existing frozen scientific files are not rewritten.
No Git mutation, dependency install, network access, dataset/weight addition
to source control, publishing or deployment is part of this change.


## OR crop-alert execution and independent review (2026-09-14)

`Y8-UAV-FLIPS-OR-ALERT-S17` completed in 1.4877 seconds with no new model,
training or inference. Independent reconstruction PASS for all 3,242 paired
alerts/drivers, global/source/event/class metrics and equal-source means.
All 100 historical hashes, 11 analysis hashes and 13 result artifacts verify.
Original detector metrics are exactly unchanged and source/group isolation
passes. The assistant reviewed all 10 new sheets (56 paired representatives);
labels are unchanged and predicted mask pixels remain unavailable.

| Crop-alert system | Severe alerted /757 | Severe without alert | False alerts | Review count | Precision |
|---|---:|---:|---:|---:|---:|
| Ordinary R160 | 525 (69.35%) | 232 | 493 | 1018 | 51.57% |
| R160 + flips | 508 (67.11%) | 249 | 306 | 814 | 62.41% |
| OR combination | 601 (79.39%) | 156 | 613 | 1214 | 49.51% |

Relative to R160, OR adds 76 severe alerts and 120 false alerts:196 extra reviews,
1.58 extra false alerts per severe recovery. Relative to flips, it adds 93 severe
alerts and 307 false alerts:400 extra reviews. Kennedy accounts for 87 of 120
extra false alerts versus R160; Ida adds 25 severe alerts with one extra false
alert. Idalia adds 38 false alerts and zero severe recoveries versus flips.
No per-source rule was selected after observing these differences.

The endpoint is crop-level review alerts without target-IoU gating; it is not
the historical matched-mask severe recall. Twelve of 601 severe OR-alerted
crops lack an activating severe proposal with mask-IoU≥0.50. Flips macro F1
0.51708, matched severe recall 0.63804 and coverage 0.94386 remain unchanged by
identity, not as a newly improved fused classifier or segmenter. OR necessarily
preserves both TP and FP from either constituent; recall gain alone is not a
confirmation criterion. The current 56-image cohort is selected on previous
errors and cannot estimate visual-pattern prevalence.

Scientific decision **PENDING**. The observed recovery/workload tradeoff is
promising for a separately authorized paired-seed replication if review cost
is acceptable. No false-alarm budget or KEEP decision was approved. Another
seed on the same sources would assess training variability, not unseen-event
generalization. Performance against a single model at matched alert workload
has not been established. Thresholds and rule are unchanged; no new training,
inference or final-event access is authorized. The original flips screen
remains failed and its historical decisions unchanged.

Local review artifacts: `yolov8_uav_flips_or_alerts_seed17/postrun_review.json`,
`visual_review.json` and `revision_es.md`. Original registered results remain
intact, including their historical at-execution visual-review-pending flag;
the new review supersedes that progress flag without rewriting the results.
No code/configuration changed in this review. Scientific record, registry and
ignored operational handoff updated; no Git mutation or external action.
