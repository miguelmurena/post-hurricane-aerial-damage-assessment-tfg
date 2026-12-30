# RTMDet-Ins-Tiny: manual five-source experiment, seed 17

This execution protocol extends the immutable 2026-10-17 preparation snapshot.
It does not rewrite its receipts. Execution status and authorizations are in
the ignored candidate-state JSON; scientific decision remains `PENDING` until
the completed outputs are reviewed. No experiment was run to select this recipe.

## Question and comparator

Can a fully fine-tuned native RTMDet instance-segmentation system improve damage
classification on the existing development population at a practical CPU cost?
The primary comparator is pooled out-of-fold YOLOv8n-seg macro F1
**0.42357982120034654**, across 3,242 distinct buildings and five 4+1 source rounds.
It is not Kennedy-only F1, the equal-source mean, overall accuracy or the hybrid
MobileNet result. Historical severe recall is 0.6406869220607662, with 272 severe
false negatives and 597 false severe alerts. Cached YOLO predictions are
recomputed with the existing evaluator; no additional YOLO runs are performed.

Hypothesis: a different native assignment and dynamic-mask architecture can
reduce localization and damage-classification errors on unchanged tight R160
building crops. The official COCO mask AP of 35.4 is motivation, not UAV evidence
or a Mac CPU speed claim. Source: [official v3.3.0 model table](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/configs/rtmdet/README.md).
MMDetection's [code license](https://github.com/open-mmlab/mmdetection/blob/v3.3.0/LICENSE)
is Apache-2.0; that statement does not establish separate training-data or
checkpoint redistribution rights. The official checkpoint is used locally for
research, with provenance/size/full SHA256 recorded; no redistribution is planned.

## Frozen experiment

- Five existing source folds; each building evaluated once, after training on
  the other four sources. Exact manifests, groups, RGB, alpha and historical
  Pillow 9 target masks are verified before execution.
- Seed 17, 30 complete epochs per fold, fixed epoch 30 for evaluation; no early
  stopping, best-epoch choice, threshold search, retry or automatic resume.
- Native RTMDet-Ins-Tiny, four damage classes, full-model fine-tuning from the
  official COCO checkpoint. Only the final class-prediction tensors are newly
  initialized; backbone, neck, box and dynamic-mask tensors must transfer.
- Isolated arm64 Python 3.11.10 / PyTorch 2.1.2 / torchvision 0.16.2 / MMCV 2.1.0 /
  MMEngine 0.10.7 / MMDetection 3.3.0. Original YOLO environment remains separate.
- CPU, four threads, batch 16, workers 0, fp32 and deterministic algorithms.
- AdamW, learning rate 0.00025 (= official 0.004 scaled from batch 256 to 16),
  weight decay 0.05, zero decay for normalization/bias parameters,
  betas(0.9,0.999), epsilon 1e-8. Linear three-epoch warmup from factor 0.001,
  then cosine to factor 0.05 at the last step. No EMA or gradient clipping.
  This short-data schedule is registered prospectively, not tuned on held-out
  scores. It does not reproduce the public 300-epoch COCO augmentation recipe.
- Native QualityFocal/GIoU/Dice losses and dynamic soft-label assignment.
  No replacement with the old random-decoder/frozen-backbone method.
- Original R160 RGB, no resize, context expansion, contrast, denoising or random
  augmentation. Loader changes RGB to upstream BGR order, then applies the
  native mean[103.53,116.28,123.675]/std[57.375,57.12,58.395] in 0..255 units.
  This affine/channel conversion preserves geometry and is required by weights.
- CPU BatchNorm replaces SyncBatchNorm while retaining pretrained affine values
  and running buffers. Inherited initialization downloads are explicitly disabled.

This compares complete systems: architecture, native losses, optimizer and
software versions differ from YOLO. It cannot attribute a difference exclusively
to architecture. Absolute training-loss values are not comparable across systems.

## Alpha supervision and inference separation

Keep `UAV-P01`: alpha>0 is valid, invalid RGB is black, target IGNORE=255, reject
only when >50% of the polygon is invalid. Exact historical raster masks are
reused, not redrawn by the newly installed Pillow version. Invalid anchor centers
are excluded from native assignment/classification/regression. Dynamic-mask
Dice masks both sigmoid probabilities and target before its numerator and
denominator, using the native stride 4 sampling. All-valid inputs reproduce the
unmodified native losses exactly. Artificial tests check zero invalid-pixel
gradient, invalid-target invariance and full native backward/inference.

`predict_rgb(model, rgb)` accepts only RGB. Target geometry, alpha and class enter
evaluation after prediction. Native output masks retain 160x160 geometry. Scores
are retained from 0.001 for diagnostic AP/calibration, with NMS IoU 0.7, maximum 300
detections and mask threshold 0.5. Primary confidence/matching mask-IoU are both
0.5. Extra and missed instances retain the same penalties as the YOLO evaluator.
Diagnostic threshold curves cannot select the reported operating threshold.

## Timing and storage

The owner starts one technical first-fold train epoch and one validation-loss
pass. No quality metrics are used. Training/validation batch cost projects the
five complete 30-epoch rounds, with a checkpoint-save allowance. Science starts
only if the projection is <=1.5 times the historical 16,051.5054 seconds (about
6 h 41 min). This estimate excludes final inference, may change with thermal load and
is not a guaranteed elapsed-time limit. No mid-science time-based truncation is
used. The technical model is discarded; all scientific folds initialize afresh.

Only the final model+optimizer checkpoint per fold is saved, with per-epoch
losses, counts, model hashes and curves for all 30 epochs. Individual earlier
epoch checkpoints are not retained. This storage change does not affect fixed
epoch 30 selection; it limits possible later retrospective analysis. At least
4 GiB free is required at launch and 1 GiB before each fold. Existing artifacts are
never deleted to make room. Masks are packed and compressed; all data, weights,
checkpoints, curves and reports remain under ignored `outputs/` paths.

## Required readiness and manual command

Before handing over the command, verify artificial unit tests, full metadata/
input/reference audit, official checkpoint provenance/hash, and a real-weight
artificial native optimizer/prediction check. These are preparation checks;
they do not train or infer on UAV imagery. Acquisition requires Miguel's explicit
permission as specified in AGENTS.md. The scientific launcher is offline and
does not install software or acquire weights.

From macOS Terminal, in the prepared working copy:

```bash
cd /path/to/research-workspace
bash scripts/run_uav_rtmdet.sh all
```

Keep the Mac connected to power with the lid open and Terminal running.
The launcher uses `caffeinate -i` on macOS, checks the expected branch and all
pins, reports timing, and conditionally runs 5x30 epochs. It consumes bounded
manual timing/science authorizations. It never enables assistant scientific
execution, other models/seeds, partial reruns, Git operations or Laura access.
On failure it preserves partial outputs and requires review before retry.
On completion it prints `TERMINADO` and the report location:

`outputs/local_context/uav_rtmdet_five_orthomosaics_seed17/execution_20261018/resultado_es.md`.

Read-only readiness verification (no model execution):

```bash
bash scripts/run_uav_rtmdet.sh verify
```

After completion, `verify-results` reconstructs predictions/metrics from saved
masks and checks epoch coverage/checkpoint/artifact hashes without model forwards.
Invoking `all` again on a complete run verifies it rather than retraining.

## Review and scientific limitations

Save pooled and equal-source macro F1, weighted F1, balanced accuracy, per-class
precision/recall/F1, confusion matrices, severe recall/FN/false alerts, calibration,
mask AP, foreground/background and per-damage-class IoU, Dice, building coverage
and missed-building rate, including source/event/modality breakdowns.
Use the same registered representative sample IDs for visual panels. Review
minority damage classes, including small cells; Idalia has only one destroyed
building. Improvements in pooled macro F1 and severe recall are required, severe
FN must not increase, equal-source macro F1 delta must be >=-0.01, and supported
source/class severe-recall drops (support>=20) must be >=-0.05. No automatic KEEP.

One seed is exploratory. Existing 10/20/30% screens informed the baseline, but
this explicitly authorized next model uses all five development source rounds
for a comparable pooled endpoint. Further seeds require a later authorization.
Source/building/group/hash isolation is audited; complete flight/sequence and
perceptual duplicate equivalence is not established. Same-event sources may
occur in train and validation, annotation-centered crops differ from full-image
discovery, and COCO pretraining overlap is unknown. Laura remains sealed and
cannot guide architecture, input, hyperparameters, stopping or thresholds.

## Files

New execution files: `configs/uav_rtmdet_execution_seed17.json`,
`scripts/uav_rtmdet_adapter.py`, `scripts/uav_rtmdet_experiment.py`,
`scripts/run_uav_rtmdet.py`, `scripts/run_uav_rtmdet.sh`,
`tests/test_uav_rtmdet_adapter.py`, and this protocol. README, the formal UAV
registry and ignored operational handoff/state are synchronized at completion.
The earlier environment receipts and preparation snapshot are preserved.
