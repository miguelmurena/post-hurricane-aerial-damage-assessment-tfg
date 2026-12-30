# Completed RTMDet five-orthomosaic comparison — seed 17

Reviewed on 2026-10-21. **Operationally complete and validated; scientific decision PENDING.** RTMDet improves pooled/global macro F1, with lower severe recall and approximately twice the historical training cost. It passes 2/5 registered checks and does not meet the joint improvement objective.

## Scope and validation

Five independent 4+1 source rounds, 30 fixed epochs each, seed 17; all 3,242 development buildings are evaluated once. The owner ran the planned 3+2 sessions. Exact frozen input/alpha/native-loss/optimizer/schedule and epoch 30 confidence/mask-match thresholds 0.5 remain unchanged. The pooled YOLO reference is 0.42357982120034654, not Kennedy-only 0.29608 or equal-source 0.38561. Extra detections and missed buildings are retained in F1.

Original scientific configuration, registrations, model/optimizer files, predictions, masks, report and completion receipts are preserved. Read-only completed-result verification reconstructs saved-mask predictions/metrics and checks hashes/epoch coverage. Independent standard-library calculations pass 20,615 checks including five edge-case fixtures; they reproduce pooled and all source/event/modality class, confusion, severe, geometry and calibration metrics. The five saved model tensors and AdamW states reproduce their recorded hashes/step counts/final learning rate. No new model forwards or training occurred during review.

## Whole-set results

| Metric | YOLOv8n | RTMDet |
|---|---:|---:|
| Pooled/global macro F1 | 0.42358 | 0.46291 |
| Weighted F1 | 0.47073 | 0.49483 |
| Balanced accuracy | 0.48518 | 0.49301 |
| Severe recall (major+destroyed) | 0.64069 | 0.56011 |
| Building coverage | 0.97872 | 0.98334 |
| Missed-building rate | 0.02128 | 0.01666 |
| Binary mean IoU (ignore-aware) | 0.64033 | 0.64931 |
| Foreground mean IoU | 0.79400 | 0.79810 |
| Dice | 0.87292 | 0.87763 |
| Severe true positives | 485 | 424 |
| Severe false negatives | 272 | 333 |
| Severe false alerts (including extras) | 597 | 369 |
| Geometrically missed buildings | 69 | 54 |
| Extra detections | 403 | 426 |
| Equal-source mean macro F1 | 0.38561 | 0.40505 |

Macro F1 delta **+0.03933** (+9.29% relative); severe recall delta **-8.06 percentage points**. Severe misses rose from 272 to 333 (+61), while false severe alerts fell from 597 to 369 (−228). Of 757 severe buildings, 347 are recognized by both systems, 77 recovered only by RTMDet, 138 lost by RTMDet and 195 missed as severe by both. Severe omissions include safe-class predictions and absent valid matches; they are not the same as geometric building misses.

## Damage classes

| True class | Support | YOLO precision / recall / F1 | RTMDet precision / recall / F1 | YOLO / RTMDet foreground IoU |
|---|---:|---|---|---|
| no damage | 1520 | 0.5991 / 0.6882 / 0.6405 | 0.5865 / 0.6803 / 0.6299 | 0.8254 / 0.8303 |
| minor damage | 965 | 0.3262 / 0.2528 / 0.2849 | 0.3251 / 0.3565 / 0.3401 | 0.7927 / 0.7933 |
| major damage | 460 | 0.2860 / 0.3196 / 0.3018 | 0.3652 / 0.3326 / 0.3481 | 0.7654 / 0.7711 |
| destroyed | 297 | 0.3556 / 0.6801 / 0.4671 | 0.4786 / 0.6027 / 0.5335 | 0.6817 / 0.6909 |

F1 improves in minor, major and destroyed classes, and falls for no damage. Destroyed F1 improves alongside higher precision and lower recall (0.6801 → 0.6027). Geometry IoU/Dice are class-agnostic per-building masks; per-class foreground IoU is conditional on the true damage class, not four-class semantic pixel IoU. Class-aware mask AP and damage confusion matrices retain class errors.

## Held-out sources and events

| Source | Buildings | YOLO / RTMDet macro F1 | YOLO / RTMDet severe recall | YOLO / RTMDet severe FN |
|---|---:|---|---|---|
| Kennedy Green | 988 | 0.29608 / 0.35923 | 0.68182 / 0.55455 | 70 / 98 |
| San Carlos | 577 | 0.42561 / 0.46889 | 0.50000 / 0.53125 | 64 / 60 |
| Ft. Myers | 761 | 0.51427 / 0.49681 | 0.86935 / 0.66834 | 26 / 66 |
| Ida | 342 | 0.38244 / 0.40059 | 0.48649 / 0.50811 | 95 / 91 |
| Idalia | 574 | 0.30967 / 0.29971 | 0.32000 / 0.28000 | 17 / 18 |

Macro F1 improves in 3/5 sources; severe recall improves in 2/5. Ft. Myers severe recall falls 86.93% → 66.83%, the largest source decline. Four of nine supported severe source/class cells fail the recall-drop floor: Kennedy major, Ft. Myers major/destroyed, and Ida destroyed. Idalia has only one destroyed example, reported in the saved metrics but below the supported-cell floor.

| Event | Buildings | YOLO / RTMDet macro F1 | YOLO / RTMDet severe recall |
|---|---:|---|---|
| Hurricane Ian | 2326 | 0.42238 / 0.45180 | 0.70750 / 0.59049 |
| Hurricane Ida | 342 | 0.38244 / 0.40059 | 0.48649 / 0.50811 |
| Hurricane Idalia | 574 | 0.30967 / 0.29971 | 0.32000 / 0.28000 |

All imagery in this block is UAS. The Ian sources are held out separately; this does not constitute uniformly unseen-event evaluation.

## Segmentation, confidence and training dynamics

Class-aware mask AP50 rises 0.42135 → 0.50653; AP50–95 rises 0.21378 → 0.26830. Detection-confidence Brier improves 0.40018 → 0.31667 and ECE 0.39614 → 0.28629. ECE remains substantial; this diagnostic concerns class-correct detection confidence, not a calibrated four-class probability vector.

All five loss curves show declining training loss and rising held-out loss after an early minimum. Diagnostic minima occur at epochs 5,5,6,3,7; final validation losses are 1.57–2.33 times their minima. This is consistent with overfitting and/or overconfidence under source shift. It does not establish which earlier epoch would maximize F1. Epoch 30 remains the registered endpoint; earlier checkpoints/thresholds must not be selected retrospectively from these evaluation sources.

All five saved curves and 20 frozen representative panels were inspected locally. Panels show RGB/target/predicted geometry at confidence 0.5; their common orange mask color does not demonstrate damage-class correctness. The authoritative classification evidence is the paired saved predictions. Contact sheets and underlying images remain ignored/local.

## Time, interpretation and limits

Observed training/validation time is 8.94465 h (about 8 h 57 min), versus historical YOLO 4 h 28 min: **2.01×**. RTMDet inference/scoring/saving adds 7.13 min; process startup, source checks, other saving/plots and the pause between sessions are not all included. Framework versions, native losses, optimizer and CPU load differ; this is a complete-system comparison, not an architecture-only causal estimate.

The checks passed are pooled macro-F1 improvement and the equal-source macro-F1 floor. Severe-recall improvement, no additional severe misses, and supported source/class recall floors fail. The model is not adopted as a joint improvement. Formal PENDING is retained for this one-seed recipe; this is not a rejection of every RTMDet setup.

For historical context, the previously reviewed [YOLO→MobileNet hybrid](uav_hybrid_five_orthomosaics_seed17_results.md) has global macro F1 0.51657 on the same 3,242-building protocol, higher than RTMDet 0.46291; its severe-recall tradeoff is also documented there. That comparison is context, not a new baseline execution.

One seed, reused development sources, annotation-centered crops, unknown pretraining overlap, and incomplete flight/sequence/perceptual duplicate groups limit claims. Available source/building/group/hash checks pass; complete flight-level or perceptual independence is not established. Hurricane Laura remains sealed. No new seed, retry, threshold/stopping rule, architecture or model execution is authorized by this review.

## Reproducible evidence and changed files

Frozen metrics/predictions/completion and checkpoints: `outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/split_execution_20261020/`. Review evidence is in its `review_20261021/` directory: `independent_validation.py/.json`, `checkpoint_tensor_validation.json`, local contact sheets and Spanish reviewed report. Cached reconstruction command: `bash scripts/run_uav_rtmdet_split.sh verify-results`. Independent review: `.venv/bin/python outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/split_execution_20261020/review_20261021/independent_validation.py`.

New versionable file: this results document. README and the formal UAV registry are updated. Local plan/workflow/state and generated review artifacts remain ignored. Original code/configuration/reports/model files are unchanged. No versionable data/weights/private imagery/credentials, dependency, network, Git mutation or publishing/deployment.

Assessment: **Share with caveats**. No incomplete blockers remain for the fixed-epoch comparison; the scientific caveats and failed joint goal prevent an automatic winner/KEEP decision.
