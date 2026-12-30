# Completed five-orthomosaic hybrid comparison — seed 17

Reviewed on 2026-10-12. **Operationally complete; scientific decision PENDING.**
MobileNet has the highest pooled macro F1, but YOLO recognizes more severely
damaged buildings. Neither hybrid passes all registered severe-damage safeguards.

## Population and protocol

All **3,242 development buildings** are evaluated exactly once per system.
Each of five rounds trains on four complete orthomosaics and evaluates on the
remaining orthomosaic. The evaluation source rotates; all three systems use
the same split in each round. The protocol is recorded in
[the preparation document](uav_hybrid_five_orthomosaics_seed17.md).

Seed 17, 30 fixed epochs, final epoch 30, confidence and mask-match thresholds
0.50. No independent stopping split or early stopping. The preprocessing,
optimizer and CPU/fp32/four-thread recipe remain unchanged. The completed block
adds only the four missing DINO fits (120 epochs, approximately 3 h 39 min total);
verified five-source YOLO/MobileNet and completed Kennedy DINO results are reused.

Pooled macro F1 combines all building predictions and detection extras before
calculating the four class F1 scores. It is distinct from the unweighted average
of five source macro F1 values. Missed targets and extra detections are included.
Severe recall combines `major damage` and `destroyed` (757 buildings).

## Whole-set results

| System | Pooled macro F1 | Weighted F1 | Balanced accuracy | Equal-source mean macro F1 | Severe recall | Severe FN | Severe false alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8n | 0.42358 | 0.47073 | 0.48518 | 0.38561 | 0.64069 | 272 | 597 |
| YOLO → MobileNet | 0.51657 | 0.55199 | 0.54539 | 0.44330 | 0.59577 | 306 | 344 |
| YOLO → DINOv3 | 0.44302 | 0.48161 | 0.44353 | 0.38085 | 0.42272 | 437 | 236 |

MobileNet improves pooled macro F1 by 0.09299 and reduces severe false alerts by
253 relative to YOLO, while increasing severe false negatives by 34. DINO has
lower macro F1 and severe recall than MobileNet, although it produces fewer
severe false alerts. DINO's pooled macro F1 exceeds YOLO's slightly, while its
equal-source mean is slightly lower; these aggregations must not be interchanged.

## Source results

| Held-out orthomosaic | Buildings | YOLO macro F1 | MobileNet macro F1 | DINO macro F1 | YOLO severe recall | MobileNet severe recall | DINO severe recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kennedy Green | 988 | 0.29608 | 0.41828 | 0.31471 | 0.68182 | 0.63182 | 0.34091 |
| San Carlos | 577 | 0.42561 | 0.51661 | 0.40666 | 0.50000 | 0.57813 | 0.40625 |
| Ft. Myers | 761 | 0.51427 | 0.57756 | 0.51784 | 0.86935 | 0.69849 | 0.58794 |
| Ida | 342 | 0.38244 | 0.40820 | 0.36300 | 0.48649 | 0.51892 | 0.36757 |
| Idalia | 574 | 0.30967 | 0.29585 | 0.30206 | 0.32000 | 0.12000 | 0.32000 |

MobileNet improves macro F1 in four sources but deteriorates on Idalia; its
combined severe recall falls especially in Ft. Myers and Idalia. Small severe
class cells remain unstable and are reported with their support in the saved
JSON. Results by event and modality are also saved there; all imagery is UAS.
The three Ian sources are held out separately, so their evaluations do not
establish generalization to an unseen disaster event.

## Class results and segmentation

The following table gives precision / recall / F1, including extra detections.

| Class | Support | YOLO P / R / F1 | MobileNet P / R / F1 | DINO P / R / F1 |
|---|---:|---|---|---|
| No damage | 1,520 | 0.5991 / 0.6882 / 0.6405 | 0.6326 / 0.7533 / 0.6877 | 0.5601 / 0.6803 / 0.6144 |
| Minor damage | 965 | 0.3262 / 0.2528 / 0.2849 | 0.3986 / 0.4010 / 0.3998 | 0.3118 / 0.3793 / 0.3422 |
| Major damage | 460 | 0.2860 / 0.3196 / 0.3018 | 0.4276 / 0.4043 / 0.4156 | 0.4112 / 0.2870 / 0.3380 |
| Destroyed | 297 | 0.3556 / 0.6801 / 0.4671 | 0.5139 / 0.6229 / 0.5632 | 0.5404 / 0.4276 / 0.4774 |

MobileNet improves F1 in all four pooled classes, but destroyed recall falls.
Shared YOLO proposals give the same class-agnostic mask geometry: 3,173 matched
targets, 69 missed targets, 403 extra detections; coverage 0.97872, missed rate
0.02128, ignore-aware mean IoU 0.64033, foreground mean IoU 0.79400 and Dice
0.87292. Foreground IoU by true class is 0.82545 / 0.79269 / 0.76538 / 0.68170.
These shared masks do not demonstrate a segmentation improvement from either
classifier. Class-aware mask AP differs with the damage labels.

Full four-class confusion matrices, per-source/event/modality class metrics,
class-aware mask AP and calibration diagnostics are in the saved
`outputs/local_context/uav_hybrid_five_orthomosaics_seed17/comparison.json`.
Conditional classifier metrics cover only 3,173 localized buildings, excluding
69 misses; they must not replace the whole-set result. Detection-confidence
calibration is diagnostic only and is distinct from four-class probability
calibration. Conditional classifier ECE is 0.29946 for MobileNet and 0.42007 for
DINO; no threshold or calibration parameter was selected from these evaluations.

## Safeguards, overfitting and decision

Both hybrids fail three of four existing safeguards: severe recall improvement,
no increase in severe false negatives, and supported source-specific severe
class checks. Both pass the equal-source macro F1 floor. Formal **PENDING**;
no automatic architecture winner or KEEP decision follows from a single seed.

All ten classifier loss histories show decreasing training loss while final
held-out loss exceeds first-epoch held-out loss. Diagnostic minimum held-out
loss occurs in epochs 1–3. This is consistent with overfitting and/or increasing
overconfidence under source shift; loss alone cannot show which earlier epoch
would maximize whole-set macro F1. Always epoch 30 was evaluated as registered.
Do not retrospectively select checkpoints from the evaluation orthomosaics.

Known development-source reuse, one seed, annotation-centered upstream crops,
in-sample training proposals, possible pretraining overlap and unknown
cross-source flight/perceptual links remain limitations. Hurricane Laura remains
sealed. The current results support advisor discussion of the classification
versus severe-recall tradeoff, not final unseen-event performance.

## Verification and handoff

Offline completed-batch verification PASS. All 748 registered source/weight pins
and 61,746 input/reference pins verify. Five source rounds isolate four TRAIN
sources from the evaluation source and cover 3,242 unique buildings once.
Independent standard-library arithmetic reproduces whole-set and every
source/event/modality classification, confusion, severe and geometry metric;
1,940 checks PASS, including ten full-classifier receipts and their artifact
hashes, 30-epoch histories and full-training evidence.

Reproducible local QA is saved at
`outputs/local_context/uav_hybrid_five_orthomosaics_seed17/completion_review_20261012/independent_review.py`
and `independent_validation.json`; original report/comparison/batch artifacts,
historical namespaces and four owner cancellation markers remain unchanged.
Review used zero model forwards, training runs or final-event asset reads.
No code changed, so implementation tests were not repeated; the prepared block's
12 scope/integration tests and five alpha tests remain the recorded baseline.

README and the scientific registry now point to this completion record; private
execution plan, candidate workflow/state and review note record COMPLETED_REVIEWED.
All generated models, images and QA remain ignored; no Git/remote operation,
external service or deployment was performed. Next action: discuss these results
with the advisor. Any new experiment or method change requires Miguel's separate
authorization.
