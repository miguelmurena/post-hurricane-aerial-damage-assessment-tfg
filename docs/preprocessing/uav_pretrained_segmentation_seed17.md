# Direct segmentation + damage comparison: DINOv3, ConvNeXt V2, LingBot

Prepared 2026-10-01. Formal decision: **PENDING**. No new scientific model
training, pretrained inference, package installation or weight download during
preparation. This replaces the classification-only proposal after Miguel's
explicit correction of the desired task.

## Question and systems

Which system best segments the annotated building in the current YOLO input
and assigns its four-class damage label, including failed localization and
extra detections in the score?

| System | Pretrained component | Newly trained component |
|---|---|---|
| DINOv3 ViT-S/16 + spatial decoder | `vit_small_patch16_dinov3.lvd1689m` | Joint foreground/background and damage decoder |
| ConvNeXt V2 Tiny + spatial decoder | `convnextv2_tiny.fcmae_ft_in22k_in1k` | Same decoder recipe |
| LingBot-Vision Small + spatial decoder | `vit_small_patch16_lingbot.robbyant` | Same decoder recipe |
| YOLOv8n-seg control | Historical complete seed 17 model | Reuse all five verified completed controls; no new YOLO runs |

The first three are pretrained **encoders**, not ready-made pretrained damage
segmenters. Each receives a new trained spatial decoder. The dataset-specific
hypotheses, licenses, full weight hashes and immutable revisions are in the
config. General-purpose pretraining is not proof of hurricane-damage superiority.
ConvNeXt V2 is a mature 2023 comparator; LingBot is a newer 2026 representation.

Public model sources and the pinned implementation:

- [DINOv3 author repository](https://github.com/facebookresearch/dinov3).
- [ConvNeXt V2 author repository](https://github.com/facebookresearch/ConvNeXt-V2).
- [LingBot-Vision author repository](https://github.com/Robbyant/lingbot-vision).
- [timm 1.0.30 spatial model definitions](https://github.com/huggingface/pytorch-image-models/blob/v1.0.30/timm/models/eva.py).

LingBot uses the converted safetensors checkpoint explicitly adopted by timm.
The publisher's reported conversion parity is not independently reproduced here.
Weights retain their original license requirements. No new external research
or acquisition was necessary for this preparation.

## Controlled endpoint and data

The existing YOLO protocol uses **annotation-centered R160 building crops**,
not complete orthomosaics. This comparison uses those exact same inputs. The
model must infer the building mask and damage from RGB; it is never given the
target polygon, target box, target mask, damage label or annotation-derived
prompt at prediction time. Nevertheless, cropping already narrows the search
using annotation locations. This is not evidence of independent discovery of
all buildings in full imagery. That objective needs a common full-image/tile
protocol for all systems and a new YOLO evaluation.

Keep the frozen 3,242 crops (class counts 1,520/965/460/297, severe 757), five
whole-orthomosaic folds, seed 17,30 epochs, fixed final epoch 30, primary confidence
0.5 and mask matching IoU 0.5. Every building is OOF once. Hold out entire source
and its registered building/equivalent/near-duplicate groups. Three sources
belong to Ian; one each to Ida and Idalia. This is source-held-out development,
not uniformly event-held-out testing. Laura remains sealed and is not read.

RGB 160, existing context/crop geometry, black alpha-invalid fill, required
ImageNet input normalization, no resize/center crop/new pixel treatment.
No flips, shadows, contrast, denoising, oracle masks, sampling experiment or
loss grid. The alpha rejection rule stays strictly >50% polygon invalidity.
No historical preprocessing decision is reopened.

Reuse the **exact binary target masks** from the historical evaluator,
hash-verified against its Pillow 9.0.1 rasterization. Re-rasterizing with the
installed Pillow 12 could change boundary pixels and invalidate direct IoU
comparison. Supervision is background 0, no damage 1, minor 2, major 3, destroyed 4,
alpha-invalid 255. `IGNORE=255` never contributes to loss or geometry scores.

## New model recipe

Each frozen encoder is in evaluation mode, without gradients or stochastic
augmentation. Extract unpooled final spatial features once per crop:

- DINOv3/LingBot: exclude CLS and four register tokens;384 channels, 10x10.
- ConvNeXt V2:768 channels, 5x5; no spatial average pooling.

Caching all crops is safe because the fixed encoder fits no statistics or
parameters to any development images. No validation image changes another
image's representation. Feature caches stay ignored/local on disk.

Shared decoder recipe: Conv1x1 C→64, GroupNorm 8, GELU, bilinear upsample 40,
Conv3x3 64 → 32, GroupNorm 8, GELU, Conv1x1 32 → 5, bilinear upsample 160.
GroupNorm operates within the individual sample, without cross-sample fitted
population statistics. The learned decoder produces five joint pixel logits.

Seed 17 per fold, CPU/fp32, four threads, batch 16, unweighted pixel cross entropy
with IGNORE 255; AdamW lr 0.001, wd 0.0001, betas 0.9/0.999, eps 1e-8; cosine 30 to
lr 0.00001. All training samples occur once per epoch. Exactly 30 epochs, no
early stopping, checkpoint search or validation-driven threshold tuning.
Training curves record pixel-weighted optimization-batch loss; validation
curves record the full held-out source after each epoch. Curves are diagnostic.

At inference, foreground probability is `1 - P(background)`. Fixed 0.5 threshold,
8-connected components, no GT selection, no area tuning/removal. Every component
gets damage `argmax(mean joint damage probabilities within its own predicted
mask)` and that maximum mean joint probability as confidence. Keep confidence
≥0.001 candidates, at most 300, ranked by confidence then class. Primary metrics
subsequently apply the same 0.5 confidence threshold as YOLO. The foreground
and confidence thresholds are distinct and explicitly fixed.

Connected components are a semantic-to-instance conversion. Adjacent touching
buildings can merge; this is a limitation, not a full query-based instance
segmentation architecture. The current one-target-per-crop evaluator makes that
limitation visible through mask overlap, misses and extra detections.

Total: three encoder extractions;15 newly trained segmentation+damage decoders;
450 decoder epochs. Raw spatial caches total about 1.25 GB plus targets/results.
Leave several GB free. No wall-time estimate has been measured. R160 gives
coarser spatial features than the nominal pretrained resolutions, particularly
LingBot 512. Full encoder fine-tuning and higher resolution are not included.

The YOLO control was trained with its own registered loss/optimizer and full
network, while the new encoders are frozen with the decoder trained. Therefore
the **output/evaluation comparison is direct**, and the three new recipes are
controlled against each other, but it compares these specific trained systems,
not each architecture's maximum possible performance or identical adaptation
budgets. Epoch 30 has the same selection rule, not the same compute cost.
MobileNet's classification-only score cannot occupy this localization table.

## Exact common evaluation

Reuse `yolov8_uav_phase9_metrics.py` unchanged for every system, including all
historical YOLO raw predictions. Match each crop's one target to the first
confidence-ranked prediction with ignore-aware mask IoU≥0.5, independently of
class. Wrong damage is an error. No qualifying mask means the target is missed.
Every remaining eligible detection contributes a false positive for its class.

Report macro F1, weighted F1, balanced accuracy, per-class precision/recall/F1,
confusion matrix including the `missed` column, severe recall and omissions,
severe false alerts, building coverage/missed rate, mean IoU, foreground mean
IoU, foreground IoU by true damage class, Dice, class-aware mask AP50/AP50:95,
and detection-confidence calibration (ECE/Brier). Separate source, event and
UAS modality; report equal-source macro F1. The legacy evaluator averages all
four recall/F1 labels including zero-support classes as zero; do not silently
switch to another balanced-accuracy definition for new systems.

IoU/Dice are the **historical matched-instance geometry metrics**, not five-class
pixel mIoU. Wrong damage affects classification/AP; it does not redefine mask
geometry. Per-class foreground IoU groups targets by true damage. Missed targets
receive foreground IoU/Dice 0; mean IoU includes historical background IoU. All
systems use exactly these definitions. Calibration assesses detection confidence
against class-correct mask matches, not a four-class crop probability vector.

Severe omissions include both missed buildings and major/destroyed predicted
as safe. Severe false alerts include matched safe buildings called severe **and
unmatched severe detections**, reported separately and as a total. These counts
are recomputed under the same rule for YOLO and every new candidate; the total
is explicitly distinguished from older matched-building-only FP summaries.

Primary: severe recall, with macro F1 and the minority safeguards. A candidate
is eligible for review before multiseed confirmation only if severe recall
strictly improves YOLO, severe FN do not increase, equal-source macro F1 drops
by no more than 0.01, and every source/class major/destroyed cell with support≥20
drops recall by no more than 0.05. Rank eligible systems by severe recall then
macro F1 then ID. Report all FP and segmentation tradeoffs. If none qualify,
retain YOLO as comparator; never declare a new model better automatically.
Formal decision remains PENDING after a one-seed screen.

The report also records fixed diagnostic thresholds 0.05–0.95. They do not select
the primary threshold or change historical results. Correlated crops are not
treated as independent evidence for a significance claim.

## Terminal commands

Use these commands instead of the retired classification-only launcher.
Open Terminal, keep the Mac plugged in with the lid open, and run:

```bash
cd /path/to/research-workspace
bash scripts/run_uav_pretrained_segmentation.sh setup
```

Setup requires the expected branch and exact base environment. It explains four
isolated packages (timm 1.0.30, huggingface-hub 0.34.4, safetensors 0.6.2,
tqdm 4.67.1) and asks for **INSTALAR** before installing from PyPI under ignored
outputs with `--target --no-deps --only-binary=:all:`. It preserves `.venv`.
Technical zero-image tests then check each actual architecture and spatial map.

Run one model at a time, waiting for `TERMINADO` before the next:

```bash
bash scripts/run_uav_pretrained_segmentation.sh dinov3
```

```bash
bash scripts/run_uav_pretrained_segmentation.sh convnextv2
```

```bash
bash scripts/run_uav_pretrained_segmentation.sh lingbot
```

Each download asks for **DESCARGAR** after explaining the specific file, size,
license and destination. Total weights 287.3 MB. No images are uploaded, no token
is required/stored. HTTPS hostname/certificates remain verified. Each file has
immutable revision, exact size and full SHA-256; strict state loading precedes
any scientific extraction. A real-weight zero-image spatial check must pass.
No random-weight fallback or partially loaded backbone.

Compare/read-only artifact verification:

```bash
bash scripts/run_uav_pretrained_segmentation.sh compare
```

Outputs: `outputs/local_context/uav_pretrained_segmentation_seed17/comparison_es.md`,
`comparison.json`, `comparison.csv`, grouped metrics, per-model loss curves,
same representative RGB/GT/prediction sheets, all OOF predicted masks,
decoder_epoch30 checkpoints, spatial caches, status and logs. No binary output
is added to version control. The report compares YOLO plus the three new systems.

Each completed candidate is hash-verified and reused without retraining.
Stored predicted masks independently reproduce geometry scores against the
fixed targets, and metrics are recomputed from the resulting records. Partial
scientific runs cannot retry/resume or advance to another model without review
and separate authorization. Control+C stops; preserve files and share the error.
The launcher prevents concurrent launches within this block and keeps the Mac
awake with caffeinate. Do not run other training processes at the same time.

## Preparation evidence and boundaries

Full 3,242 RGB/validity/label/target-mask hash audits and source/group isolation;
20 common source/class examples visually reviewed, normalization pixel-exact,
target/IGNORE overlay consistent. Exact supervised polygon pixel counts checked.
All five historical YOLO checkpoints, fixed evaluation summaries and prediction
records are pinned and endpoint metrics reproduce exactly. No new YOLO inference.

Offline tests use artificial tensors/images only: joint outputs, alpha-ignore
loss/gradients, individual-sample GroupNorm, exclusion of ViT prefix tokens,
spatial map retention, RGB-only inference, connected components, missing/extra
detection penalties, saved masks, epoch 30 and validation-label independence,
full five-fold synthetic pipeline with tamper rejection, workspace isolation,
and manual-scope preservation. Reused classifier/infrastructure and alpha tests
also pass. They do not establish real scientific accuracy.

Real timm packages/weights remain uninstalled and unexecuted during preparation;
actual compatibility checks occur after manual consent in Terminal. No accuracy
or timing of the new systems is claimed. Generic pretraining overlap cannot be
certified. All formal decisions remain PENDING, with no final-event access.

Changed versionable files: new segmentation config/runtime/launcher Python+shell,
protocol/test; retirement notice in the prior protocol/launcher; additive UAV
registry. Ignored registration, audit, report and continuity records are updated.
Prior shadow and classification records remain historical with closed scopes.
No Git state mutation, remote action, publication or deployment.
