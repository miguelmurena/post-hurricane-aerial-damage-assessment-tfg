# Five-source hybrid comparison with internal checkpoint selection

Experiment: `UAV-HYBRID-NESTED-ORTHO-R160-S17`  
Date: 2026-10-10  
Status: preparation; scientific decision `PENDING`; no new scientific execution.

Miguel requested the entire set of orthomosaics and explicitly selected a new
comparison with overfitting control. This supersedes the one-source preference
for this experiment only. The completed fixed-epoch experiments, including the
four cancelled DINO trainings, remain unchanged and closed.

## Dataset-specific hypothesis

The earlier Kennedy full-classifier runs showed decreasing TRAIN loss and
increasing held-out loss. That is consistent with overfitting and/or source
shift, but does not prove that an earlier epoch would have improved F1. Those
held-out data cannot now choose a historical checkpoint; only epoch 30 was kept.
This prospective comparison tests whether an independently selected hybrid can
improve damage classification without sacrificing severe-damage recall against
a YOLO baseline using exactly the same training and evaluation populations.

## Prospective partition and selection

All 3,242 existing development buildings participate. Each of the five original
source holdouts becomes OUTER once. Within its four TRAIN sources, choose one
whole INNER orthomosaic by maximizing its minimum support across the four damage
classes, with lexicographic source name breaking ties. This calculation uses
only original TRAIN metadata, never OUTER labels, losses or metrics. The other
three sources become CORE TRAIN. There is no random crop split.

| OUTER orthomosaic | CORE TRAIN buildings | INNER orthomosaic | INNER buildings | OUTER buildings |
|---|---:|---|---:|---:|
| Kennedy Green | 1,912 | Ida | 342 | 988 |
| San Carlos | 2,323 | Ida | 342 | 577 |
| Ft Myers | 2,139 | Ida | 342 | 761 |
| Ida | 2,323 | San Carlos | 577 | 342 |
| Idalia | 2,326 | Ida | 342 | 574 |

Source, building identity, building/duplicate grouping, split grouping and exact
image hashes must stay disjoint across all three roles. The original group
audit remains mandatory. The manifests contain no separate flight/frame
identifiers: keeping each entire orthomosaic together preserves existing source
groups, but cannot establish isolation of unknown flights or unknown perceptual
duplicates beyond the frozen grouping. No such guarantee is added. Hurricane
Laura remains sealed; no source image, annotation or class-distribution reads.

Each fold starts a fresh YOLOv8n-seg from the already local COCO weight and trains
only CORE TRAIN. INNER is excluded from detector updates, including batch-normalization
updates. Thus neither stage has trained on its checkpoint-selection set.
Select the minimum sum of INNER box, segmentation, classification and DFL losses.
Keep the earliest epoch in an exact tie. Stop after five consecutive epochs
without strict improvement; maximum 30. Validation and inference use EMA weights;
the selected detector checkpoint is saved in fp32. Native AP-based checkpoint
selection, automatic NaN recovery, batch reduction and additional final
revalidation are disabled or blocked.

Freeze that detector. Generate its proposals for CORE TRAIN and INNER. Fully
fine-tune MobileNetV3 Small and DINOv3 ViT-S/16 independently from the original
local pretrained weights. Training and INNER loss each use the first eligible
confidence-ranked proposal matching the target at mask IoU 0.50, one per building.
The proposal/mask bounding box, rather than ground truth geometry, constructs
the classifier input. Require all four classes to remain represented in both
roles; otherwise stop for review instead of changing the split or threshold.
Report attrition by source, event and class, including the INNER misses.

Classifier selection minimizes mean cross entropy on detected INNER buildings,
with the same earliest-tie/patience 5/max 30 rule. Keep a complete selected model;
restore it before OUTER prediction. Missed INNER buildings contribute no
classifier loss: this conditional selection limitation is explicit. No OUTER
dataset or evaluation callback enters either fitting loop. Save all loss traces,
selected epochs, checkpoint hashes and the loss curves. The patience and loss
rules are bounded prospective choices, not demonstrated optimal settings.

All three checkpoints are frozen before predicting the OUTER orthomosaic.
Evaluate the fresh YOLO baseline and both hybrids using the same proposal masks,
localization confidence and complete OUTER population, including undetected
buildings and extra proposals. No refit on CORE+INNER is performed.

## Fixed recipe and comparison boundary

Retain seed 17, R160, batch 16, local CPU/fp32, four threads, zero workers, plain
sampling and no augmentation. Retain classifier AdamW LR 0.0003, weight decay 0.0001,
cosine schedule over the maximum 30-epoch horizon, and the existing model heads.
This LR is a starting recipe, not an established DINO optimum. Retain alpha>0,
black invalid RGB, IGNORE 255 and rejection only above 50% alpha-invalid building
polygon. Do not reintroduce rejected preprocessing. Fixed localization confidence
and matching IoU are both 0.50; classifier class is softmax argmax without a new
confidence threshold. No backbone/model/LR/threshold search, extra seed or final
event access is included.

The old YOLO/MobileNet results trained on four sources and used epoch 30.
This experiment trains on three sources to reserve an independent INNER source.
Historical metrics are contextual, not a paired causal ablation of early stopping;
an improvement could also reflect training-population changes. The new YOLO is
the matched baseline. All hybrids inherit its geometry, so this comparison tests
damage classification and severe-error tradeoffs rather than an independent
segmentation improvement. Inputs remain annotation-centered building crops,
and CORE TRAIN proposals are in-sample rather than cross-fitted. This is source
holdout development evidence, not unseen-event generalization or inference over
the complete GeoTIFF rasters.

## Outputs, metrics and decision

Keep new data, symlinks, masks, checkpoints, visuals, logs, manifests and receipts
only under ignored `outputs/local_context/uav_hybrid_nested_orthomosaics_seed17/`.
Never overwrite or copy the old scientific outputs into the new run.
Every building appears in pooled OUTER evaluation exactly once per system.
Do not publish an all-source comparison until all five folds are complete and
their saved predictions/metrics have been independently reconstructed.

Report pooled and equal-source macro F1, weighted F1, balanced accuracy,
per-class precision/recall/F1, the confusion matrix including misses, severe
recall/FN/false alerts, per-source/event/modality results, detection calibration
and conditional classifier calibration with denominators. Also report mean IoU,
foreground mean IoU, per-class IoU, Dice, coverage, missed-building rate and mask
AP. Keep the existing severe-class safeguards against the new matched YOLO.
Use the same first representative sample per source/class for all three visual
comparisons and keep loss plots with each selected epoch marked.

Decision remains `PENDING` until the complete comparison is reviewed. One seed
cannot establish stable superiority, and no automatic winner or KEEP is allowed.
No new metrics are claimed before manual execution.

## Local manual execution

There are exactly 15 planned fits: five fresh YOLO, five MobileNet and five DINO;
at most 450 total epochs. Early stopping may reduce this. Runtime is not yet
measured; do not promise one overnight completion. The installed local CPU recipe
is retained; local MPS speed/compatibility was not tested for this protocol.
Only existing local dependencies and weights are used; networking is blocked.

Preparation and verification perform zero scientific fits/inference:

```bash
bash scripts/run_uav_hybrid_nested_orthomosaics.sh prepare
bash scripts/run_uav_hybrid_nested_orthomosaics.sh verify
```

Miguel starts the entire prepared comparison manually, without typed consent:

```bash
bash scripts/run_uav_hybrid_nested_orthomosaics.sh all
```

The shell prevents idle sleep while running. Keep the Mac connected to power,
its lid open and Terminal running. Completion prints `TERMINADO` and saves
`resultado_es.md` and `comparison.json` in the ignored output root. Any error or
interruption preserves partial files and stops the batch; no automatic retry or
resume. A repeated command on a complete batch verifies stored results without
running models. Another experiment, seed, backend, refit, or a partial retry
requires a separate request from Miguel. No Git or publishing operation is part
of this workflow.

## Preparation validation

Fifteen new tests cover real development metadata/group isolation, OUTER-label
independence of INNER selection, detector dataset exclusion, earliest-tie and
patience behavior, full classifier checkpoint restoration, missed-building
denominators, loss rather than AP detector selection, stale/consumed/partial
launch guards, and rejection of incomplete pooled comparisons. A two-epoch
native trainer integration uses artificial images and random YOLO initialization
only, entirely in temporary storage; no pretrained weights or scientific images
enter that training. All fifteen tests PASS. The five existing alpha-validity
tests also PASS. Shell syntax is valid. These are implementation checks, not
scientific performance evidence. Preparation separately hashes and audits the
frozen development inputs without fitting or executing a scientific model.
