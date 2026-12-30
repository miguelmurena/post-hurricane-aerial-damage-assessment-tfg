# Native pretrained instance segmentation and damage comparison

**Owner scope correction 2026-10-04:** Miguel requests one manually launched
YOLO26 training against the historical YOLOv8 control for the same source fold.
The [single-fold protocol](uav_yolo26_single_kennedy_seed17.md) is the current
executable scope. The five-fold proposal below is preserved as historical
preparation; it is not authorized and its launcher must not be used for the
current request. The new driver also handles native YOLO26 L1/semantic CSV
loss columns separately, preserving this preparation's original source pins.

Prepared 2026-10-03. ID: `UAV-NATIVE-INSTANCE-R160-S17`.
**Preparation only; scientific execution, weights, installations and timing are
not authorized.** YOLO26n-seg and YOLO11n-seg: `PENDING`.
RTMDet-Ins-Tiny: `BLOCKED` for technical feasibility, not a performance rejection.

## Question and planned systems

Which native pretrained system segments a building and classifies its damage
best under the frozen UAV development protocol and severe-damage safeguards?

| Order | System | Adaptation | Current technical gate |
|---|---|---|---|
| Reference | YOLOv8n-seg | Reuse five completed full-model controls | Exact inputs, targets, predictions and final checkpoints verified |
| 1 | YOLO26n-seg | Full native model; four damage classes; both training heads | Real-weight check and one technical timing epoch pass; scientific authorization pending |
| 2 | YOLO11n-seg | Full native model; four damage classes | Synthetic integration passes; real weights and timing pending |
| 3 | RTMDet-Ins-Tiny | Proposed full native model; four damage classes | Isolated environment, CPU operators, validity integration and checkpoint verification pending |

Weights trained on COCO do not already recognize hurricane damage. The
experiment adapts the complete model, retaining compatible pretrained weights.
This differs from the preceding frozen DINOv3/ConvNeXt/LingBot encoders plus
new decoder experiment; those historical results and closed permissions remain.

Dataset-specific hypotheses: YOLO26's multiscale masks and small-object
assignment may retain fragmented roofs and improve severe recall; YOLO11 may
improve roof boundaries and damage features with the existing nano software;
RTMDet's dynamic masks may reduce localization misses with another architecture.
All three hypotheses are untested here. Generic public accuracy is not UAV
evidence. Official model/weight sources:

- [YOLO26](https://docs.ultralytics.com/models/yolo26/),
  [YOLO11](https://docs.ultralytics.com/models/yolo11/).
- [Ultralytics release assets and full published SHA-256](https://github.com/ultralytics/assets/releases/expanded_assets/v8.4.0).
- [RTMDet-Ins official configuration and model table, v3.3.0](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/rtmdet/README.md).
- [MMDetection installation/CPU documentation](https://mmdetection.readthedocs.io/en/latest/get_started.html).

YOLO weight URLs and full SHA-256 values are pinned in the new config, with
approximately 6.41 MiB / 5.90 MiB release sizes and a 10 MB acquisition bound
per file. On 2026-10-04 Miguel separately authorized acquisition of YOLO26n-seg
and its synthetic real-weight check: both passed (6,719,965 bytes; 740 exact
compatible state tensors). YOLO11/RTMDet remain unacquired. This completed
technical scope is consumed; all further acquisition/execution gates are closed.
Use only verified existing local paths;
the launcher has no downloader or installer. Ultralytics declares AGPL-3.0 or
Enterprise; RTMDet code is Apache-2.0 and the specific weight terms remain a gate.

## Frozen data and selection boundaries

Reuse all 3,242 R160 crops: class counts 1,520 / 965 / 460 / 297;
757 combined major/destroyed cases. Five existing whole-source folds, each
building OOF once; original building, equivalent and near-duplicate groups
remain disjoint. Three sources are Ian, one Ida and one Idalia. This is source
holdout development, not uniform event holdout. Hurricane Laura remains sealed.
Do not read new source imagery or rebuild splits. Registered duplicate groups
are checked; unknown pretraining-corpus overlap cannot be excluded.

Original tight polygon crop, zero context margin, R160, native YOLO RGB/255,
black alpha-invalid fill, `alpha > 0`, `IGNORE=255`, reject only when native
building-polygon invalid fraction is **strictly greater than 0.50**. No
augmentations, auto-contrast, denoising, masking, DSM, resampling or loss search.
Reuse exact historical Pillow 9 evaluation masks by SHA-256; do not re-rasterize
with the current Pillow 12. The unchanged dataset/targets and representative IDs
are shared evidence, not new preprocessing candidates requiring subset screens.

These are annotation-centered building crops. At prediction time only RGB is
given to the model; no target polygon, mask, box or damage label is an input.
This does not evaluate discovery of every building in a complete orthomosaic.

## YOLO training and validity integration

CPU/fp32, seed 17, batch 16, workers 0, four threads; 30 epochs, fixed final epoch 30,
save every epoch, no early stopping or retrospective best-checkpoint selection.
Reuse the historical training arguments and `optimizer=auto` rule. On the
registered four-class/fold workload this resolves to AdamW, not the public
YOLO26 MuSGD training recipe. Record the actual optimizer/arguments and refuse
a changed optimizer. Native architecture losses and parameter counts differ;
this compares adapted systems under a common development budget, not each
architecture's fully tuned maximum. Thirty epochs are not equal compute.

The old `ValiditySegmentationModel` deliberately refuses end-to-end heads.
It is unchanged. A separate `NativeValiditySegmentationModel` retains native
YOLO26 `E2ELoss` branches, assignment and decay, and protects instance mask
BCE plus the new auxiliary semantic BCE/Dice. Invalid pixels contribute to
neither semantic numerator nor denominator and have zero direct mask-logit
gradient; all-valid losses/gradients match native behavior. Alpha is not an
RGB-darkness heuristic. Box/class losses remain native as in the reference.

Changing 80 COCO classes to four also changes intermediate classification-branch
widths in the installed models. Allow those documented classification tensors
and YOLO26's final semantic-class layer to initialize anew. Require exact transfer
of every compatible tensor; reject missing backbone/mask weights or topology
changes. Never fall back to a random backbone. Real-weight transfer and finite
R160 synthetic outputs must pass before timing or training.

Freeze the installed Ultralytics 8.4.104 implementation. **YOLO26 prediction uses
`end2end=True`**, the native one-to-one path; YOLO11 uses `end2end=False` and NMS
IoU 0.70. In this installed version `nms` is an export option and is not a
substitute for the predictor's `end2end` switch. Do not choose a head after
seeing outcomes. Native architecture differences are part of the system.

## Common evaluation and decision

Confidence 0.50, mask match IoU 0.50, proposal floor 0.001, max 300,
full R160 masks (`retina_masks=True`). Predictions precede loading targets.
Keep all predicted instances and save their binary masks, class and confidence.
Reuse the common historical evaluator: wrong damage, missed buildings and extra
detections all count. Independently reconstruct geometry from saved masks.

Report severe recall/omissions and matched-safe plus unmatched severe false
alerts; macro/weighted F1, balanced accuracy, class precision/recall/F1 and
confusion matrix with `missed`; coverage/missed rate, mean/background and
foreground IoU, per-true-class foreground IoU, Dice, mask AP50:95, detection
calibration; source/event/UAS slices and equal-source macro F1. Geometry is the
historical matched-instance metric, not a new semantic pixel mIoU definition.
Loss curves, training wall time, peak memory and identical representative
RGB/GT/predicted-mask samples accompany each result.

Reuse the registered screen safeguards: severe recall strictly improves,
severe FN do not rise, equal-source macro F1 drop at most 0.01, and every
source/major-or-destroyed cell with support>=20 has recall drop at most 0.05.
Show all segmentation/false-alert/cost tradeoffs. No automatic winner or KEEP;
only the strongest eligible systems should be proposed for separately approved
seeds 29/43. If advantages trade off, report the tradeoff rather than claiming
one model is best in everything. Fixed diagnostic thresholds do not tune the
primary endpoint. One seed and these known development events limit claims.

The historical endpoint verified for this preparation is macro F1 0.42358,
severe recall 0.64069, severe FN 272, severe FP total 597, coverage 0.97872,
foreground IoU 0.79400 and Dice 0.87292. There are no candidate results yet.

## RTMDet feasibility specification

MMDetection/MMCV/MMEngine are absent from the current environment. Do not
upgrade or replace `.venv`. An explicitly authorized isolated environment must
first demonstrate compatible locked versions and compiled CPU NMS operators;
`mmcv-lite` is not proof of operator availability. Pin the actual native instance
checkpoint's full hash and terms. Audit inherited SyncBN on CPU and any necessary
conversion to BatchNorm, including affine and running buffers.

The official tiny configuration inherits downloads and mosaic/resize/crop/HSV/
mixup/flip pipelines. Replace these only through a separately reviewed concrete
adapter: R160 without additional geometry, four damage classes, native documented
RGB normalization, no random transforms, no implicit backbone downloads. Native
mask Dice must exclude alpha-invalid pixels in numerator and denominator for
each assigned instance. Demonstrate gradients, all-valid equivalence, actual
loader pairing, output conversion and common evaluator before activation.
Its final optimizer/scheduler/CPU normalization recipe and launcher must be
frozen after feasibility and before outcomes. No executable RTMDet training
path is advertised today; `run rtmdet_ins_tiny` refuses execution.

## Run plan, budget and manual commands

Proposed screen: five folds per model, 15 scientific trainings/evaluations and
450 epochs total, conditional on RTMDet feasibility. Zero new YOLOv8 controls.
The five historical YOLO control trainings took 267.5 minutes, excluding final
inference/preparation. On 2026-10-04 the separately authorized YOLO26 first-fold
technical epoch completed:2,254 TRAIN crops/141 batches, 260.223067 seconds,
sampled process peak RSS 747.9 MB. Its 30-epoch first-fold projection is 130.11 min.
Scaling by registered fold batches 141/167/156/182/167 gives 12.5036 h for all
five training folds. This cold-start extrapolation includes initialization and
checkpoint writing repeated in the arithmetic; later epochs may be faster.
Validation/final inference and workload/thermal variations remain unmeasured.
This is not a guaranteed end-to-end duration. Other model times are unknown.
Separately authorized
one-epoch technical timing runs will estimate costs; quality metrics are
prohibited. The prepared timing path measures training only, with validation
disabled, and explicitly excludes validation/final inference from its projection.
Miguel reviews that incomplete time estimate before a scientific block.
There is no automatic next model, later seed, partial retry/resume or wall-time
cutoff in the proposed scientific launcher. Errors/interruption require review.

Currently safe offline verification, in Terminal:

```bash
cd /path/to/research-workspace
bash scripts/run_uav_native_instance_screen.sh verify
```

Expected: `Preparación y todas las huellas verificadas. No se ejecutó un modelo.`
The preparation command is `bash scripts/run_uav_native_instance_screen.sh prepare`;
it audits existing development assets and controls without training/inference.

**After separate explicit authorization and the corresponding recorded gate**,
the first candidate's prepared commands are:

```bash
bash scripts/run_uav_native_instance_screen.sh check-weights yolo26n
bash scripts/run_uav_native_instance_screen.sh timing yolo26n
bash scripts/run_uav_native_instance_screen.sh run yolo26n
```

They are separate stages, not a command sequence to run now. The first requires
the verified downloaded official file; the second its passed technical receipt;
the third a reviewed timing receipt and exactly five explicitly authorized runs.
Each action checks the current candidate and exact per-model authorization
before loading a model. The launcher's external calls are blocked. Partial runs
cannot overwrite/retry; complete results are verified and reused. The same
commands accept `yolo11n` only after its own approvals. `compare` reads complete
cached artifacts; an incomplete table never selects a winner.

Outputs remain ignored/local under
`outputs/local_context/uav_native_instance_screen_seed17/`: registration/audit,
exact source/reference hashes, weight-check/timing receipts, all epoch checkpoints,
loss curves, raw records/masks/representatives, metrics, status and comparison.
Scientific scopes from earlier experiments remain closed. No Git operation,
publication or deployment is included.

## Preparation verification

New synthetic checks cover native YOLO11/26 forward/backward integration,
semantic/instance alpha exclusion, all-valid parity, both E2E branches/schedule,
strict pretrained transfer, prediction-before-target ordering, scope isolation,
partial/completed artifacts, offline requests and fixed scientific arguments.
Reused alpha/endpoint tests and a full development-asset/reference audit are
recorded in the ignored preparation report. Artificial fixtures establish
technical behavior, not pretrained accuracy or a scientific timing result.

The acquisition/synthetic check and one first-fold technical timing epoch
were completed on 2026-10-04; both authorizations are consumed. Next exact
authorization: **assistant execution of five YOLO26n-seg scientific folds**,
each 30 epochs/seed 17 (150 total), starting afresh from the official checkpoint,
with all frozen input/evaluation safeguards. Estimated 12.5 h training only;
validation/final inference add unmeasured cost. No automatic elapsed-time
cutoff, other model/seed, installation/download, retry/resume or final-event
access is included. No scientific fold has run. RTMDet remains blocked.
