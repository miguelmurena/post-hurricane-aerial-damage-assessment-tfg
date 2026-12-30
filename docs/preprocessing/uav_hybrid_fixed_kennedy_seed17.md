# Fixed Kennedy 4+1 hybrid repeat — seed 17

Experiment: `UAV-HYBRID-FIXED-KENNEDY-R160-S17`. Prepared 2026-10-11; scientific
decision **PENDING**, no new scientific execution during preparation.

Miguel explicitly requested the historical method: train with four complete
orthomosaics and evaluate with the fifth. Kennedy Green remains the fixed
evaluation source. This replaces the unexecuted nested 3+1+1 preparation as the
active manual workflow. Its files and preparation evidence remain historical;
its launch gate is closed. Cancelled historical DINO folds remain closed.

## Population and training

| Role | Orthomosaics | Buildings |
|---|---|---:|
| TRAIN | San Carlos, Ft. Myers, Ida, Idalia | 2,254 |
| Evaluation | Kennedy Green | 988 |

There is no INNER split and no early stopping. Full MobileNet and DINOv3-S each
train for **30 fixed epochs**, seed 17, using **epoch 30** regardless of logged
evaluation loss. The fifth source never contributes gradients or checkpoint,
hyperparameter or threshold selection. Per-epoch evaluation loss is logging
only, as in the historical implementation. There is no live architecture choice
or retrospective earlier-checkpoint selection.

The existing four-source YOLOv8n-seg epoch 30/seed 17 checkpoint and its complete
Kennedy/TRAIN mask cache are verified and reused. Zero new YOLO fits or forwards.
The two classifiers start from their original local pretrained weights; previous
UAV classifier checkpoints are evidence, not initialization or continuation.
Budget: **two new classifier fits / 60 classifier epochs**, no other fold/seed.

The complete TRAIN population is 2,254 buildings. As in the historical recipe,
only TRAIN buildings with an eligible associated predicted mask enter classifier
updates. In this verified Kennedy cache, all 2,254 are retained; the preserved
association/attrition audit reports coverage by source/event/class. Evaluation
always includes all 988.

The pinned historical full-training configuration supplies all architecture,
optimizer, preprocessing, matching and metric settings. The new config is a
strict scope overlay; no historical code/config/result is edited. Local
CPU/fp32/four threads is retained, along with batch 16, AdamW LR 0.0003, cosine LR,
plain R160, no augmentation, the predicted-mask bounding-box ROI and fixed 0.50
localization/mask-matching thresholds. Class prediction is four-class argmax.
Alpha validity remains `alpha>0`, invalid RGB black, invalid target `IGNORE255`,
reject only if >50% of the original polygon is alpha-invalid. Rejected dark-RGB,
global auto-contrast and median 3x3 steps remain excluded.

## Evaluation and limitations

All 988 evaluation buildings count, including missed buildings; extras remain
false detections/alerts. Geometry and representative images are shared across
YOLO and both hybrids. Report macro/weighted F1, balanced accuracy, per-class
precision/recall/F1 and confusion matrices, detected-only calibration with its
explicit excluded-miss denominator, severe recall/FN/false alerts, per-class
IoU, mean/foreground IoU, Dice, coverage/missed rate and mask AP. Source/event/
modality summaries refer to Kennedy / Hurricane Ian / UAS only. Existing four
minority/severe safeguards remain mandatory; no automatic KEEP or winner.

This is an **exact historical recipe repeat**, not a new overfitting-control
experiment. Earlier Kennedy YOLO/MobileNet/DINO full-training results already
exist and remain separate. Identical recipe repetition does not demonstrate
improvement, and higher macro F1 alone cannot justify the hybrid if severe
buildings are missed more often. Results are limited to Kennedy, not pooled
five-source performance. Kennedy has already informed development; it is not an
untouched final test. One source/seed, in-sample TRAIN proposals, upstream
annotation-centered crops and possible pretraining overlap limit claims.

The inherited audit verifies building/source/group and exact-hash isolation;
the additional audit requires exactly the four named TRAIN sources and Kennedy
only for evaluation. Unknown cross-source flight/perceptual-duplicate
relationships are not proven absent. **Hurricane Laura stays sealed**, with no
asset/class-distribution/metric access. No unseen-event generalization claim.

## Manual launch

1. On the Mac, press `Command + Space`, type `Terminal`, press Enter.
2. Paste this complete command and press Enter:

```bash
bash "/path/to/research-workspace/scripts/run_uav_hybrid_fixed_kennedy.sh" all
```

3. Keep the Terminal open and the Mac connected to power. Expect MobileNet
   epochs 1–30 followed by DINO epochs 1–30. `caffeinate` prevents idle sleep while
   the process runs; leave the lid open. No confirmation word is requested.
4. Successful completion prints `TERMINADO: comparación 4+1` and the report
   path. If `DETENIDO` appears, preserve files and share the message; do not
   relaunch a partial run.

All output stays ignored under
`outputs/local_context/uav_hybrid_fixed_kennedy_seed17/`. The report is
`resultado_es.md`, with metrics in `comparison.json` and per-model artifacts.
Historical observed classifier times were approximately 2 h 47 min and 1 h 44 min;
these are context, not a duration guarantee. Actual new runtime is unknown.

Preparation/saved-result verification prohibit model construction and forwards.
Execution is manual only, locked and bound to current local candidate state and
source/input hashes. A repeated command after verified completion only checks
saved results; partial work never resumes automatically. No downloads,
installation, external GPU/service, Git/remote operation, publishing or deploy.
The assistant has prepared this workflow and has not launched its training.
