# YOLOv8 UAV experiment protocol

## Protocol status

**Protocol ID:** `Y8-UAV-PROTOCOL-v1`  
**Date:** 2026-08-05  
**Phase:** YOLO execution plan, phase 1  
**Status:** `COMPLETE — READY FOR MIGUEL'S REVIEW`  
**Machine-readable configuration:** `configs/yolov8_uav_protocol.json`

This protocol fixes the scientific and operational rules for the new UAV
experiments requested by Miguel's professor. Phase 1 itself did not select
data, inspect the future final event, download model weights, install
Ultralytics, or start training. The phase-8 addendum below records the later
authorized environment pin and technical smoke test.

## Authority and relationship to earlier work

The approved local phased plan governs this YOLO stage. Earlier documents that
describe a 70/15/15 satellite split or default augmentation describe the
historical segmentation baseline and do not govern these experiments.

The UAV preprocessing registry remains the source of truth for completed UAV
decisions. Repeating a question with YOLO can produce new YOLO-specific
evidence, but it must not overwrite or reinterpret the historical CNN result.
In particular:

- UAV-P00 remains `REJECT`: RGB darkness is not a validity signal;
- UAV-P01 remains `KEEP`: alpha validity and the strict greater-than-50%
  building rejection rule are retained;
- UAV-P02 and UAV-P03 remain `REJECT`: global auto-contrast and median 3x3
  denoising are absent;
- the baseline starts from the original released polygon, 0% context margin,
  96x96 padded-bilinear input, and no augmentation;
- resolution, polygon placement, and augmentation can be retested only as
  separately identified YOLO experiments against this same baseline.

## Scientific question and claim boundary

The immediate question is whether `YOLOv8n-seg` can learn building instance
segmentation and four-class damage assessment from 3,000–5,000 annotated UAV
building crops drawn from five UAS sources.

The development split is deliberately within known sources. Different
buildings from one source file may occur in both training and validation,
following Miguel's approved interpretation of the professor's instruction.
The resulting metrics estimate **within-source validation**. They are not
evidence of transfer to a new orthomosaic, flight, region, hurricane, or free
detection over a complete orthomosaic.

A separate complete disaster event must remain sealed until the complete
system is frozen. Phase 3 declared Hurricane Laura for that role. Until its
evaluation is run once, the project cannot make a definitive cross-hurricane
generalization claim.

### Phase-3 final-event addendum

Miguel confirmed `Hurricane Laura` as the reserved final event on 2026-08-05.
The pinned official catalogue revision confirms two sUAS orthomosaics with
paired building-damage annotation files. The check was restricted to names,
paths, source modality, platform, publisher partition, and annotation
availability. No Laura imagery or annotation file was opened or downloaded,
and no class distribution or metric was inspected. The public dataset card
did automatically expose its aggregate event summary and one annotation-schema
example after Laura had already been selected provisionally. That example
contained no image pixels and was not used to choose the event or any model
decision. This limited exposure is recorded in the machine-readable seal, so
the final evaluation is event-held-out but not perfectly metadata-blind.

Laura is stored by the publisher in its `Train` partition. This project uses
the complete event as a custom project-level final holdout, so the future
result must not be described as performance on the publisher's untouched
official `Test` partition. Its suitability is based on event independence,
UAV modality, paired annotation availability, absence from development, and
absence of prior data use—not on its hidden class distribution.

The machine-readable seal is
`configs/yolov8_uav_final_event_seal.json`. Every future development manifest
must pass `scripts/validate_yolov8_uav_final_event_seal.py`, which rejects both
the normalized event name and either sealed source identifier across every
CSV column. Imagery, annotations, examples, distributions, and metrics remain
sealed until phase 13.

## Model, case, and labels

### Model

- architecture: `YOLOv8n-seg`;
- initialization: COCO-pretrained `yolov8n-seg.pt` weights;
- task: single-building instance segmentation with a bounding box, instance
  mask, and damage class;
- Ultralytics: `8.4.104`;
- PyTorch: `2.13.0`;
- Torchvision: `0.28.0`;
- weights SHA-256:
  `a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c`;
- the complete resolved phase-8 configuration is recorded locally and the
  dependency set is pinned in `requirements-yolov8-lock.txt`.

### Phase-8 environment addendum

Miguel approved the phase-7 visual sheet and separately authorized the local
environment, official-source checks, dependency installation, and pretrained
weights on 2026-08-09. The technical run used Python 3.13.2 on an Apple M2
with MPS, input 96x96, batch 16, one epoch, seed 17, and all registered
augmentation controls set to zero.

PyTorch accepted `deterministic=True` but warned that
`index_put_with_accumulate_mps` and `scatter_reduce_mps` do not have
deterministic MPS implementations. MPS therefore provides best-effort rather
than bitwise determinism in this environment. Two authorized CPU repeats then
matched every recorded model metric and all 3,275,566 learned tensor values
exactly. On 2026-08-10 Miguel approved CPU with automatic mixed precision off
as the backend for phase 9. That approval closed phase 8 but did not by itself
authorize phase-9 training. Miguel separately requested phase 9 later on
2026-08-10; its completed result is documented in
`docs/preprocessing/yolov8_uav_phase9_baseline.md`.

### Experimental case

One case is one annotated building crop. The baseline crop is the original
released building-polygon bounding box with 0% added context. It contains one
target instance. The original polygon defines the instance mask and its
bounding box.

The baseline input is 96x96 because that is the current UAV-P06 reference, not
because it is assumed optimal for YOLO. Aspect ratio is preserved, symmetric
black padding makes the canvas square, RGB uses bilinear interpolation, and
categorical masks and validity masks use nearest-neighbor interpolation.
Phase 10 may compare resolution and geometry one variable at a time.

### Class map

| YOLO class ID | Label | Slug |
|---:|---|---|
| 0 | no damage | `no_damage` |
| 1 | minor damage | `minor_damage` |
| 2 | major damage | `major_damage` |
| 3 | destroyed | `destroyed` |

`un-classified` and `obscured` are excluded from the main task. They must not
be remapped to one of the four damage classes.

## Development split and leakage boundary

Each of the five sources is split independently, approximately 70% training
and 30% validation, stratified by the four damage classes with split seed 17.
The five training partitions can be joined only after the five source-level
splits pass validation. Source identity is retained on every row so that
source-specific metrics remain available.

The following must stay entirely in one role:

- original `building_id` and its source-scoped identity;
- every crop, view, or derived sample of the building;
- confirmed exact-duplicate group;
- confirmed perceptual-duplicate group.

Augmentation is generated only after splitting and only for training. No
training may begin if a selected source has an empty validation cell for any
of the four classes; phase 2 or phase 5 must then return `NEEDS DECISION`
instead of silently changing the metric definition.

Phase 6 must additionally verify zero final-event rows and freeze digital
fingerprints of the manifests before any training begins.

## Fixed training schedule

- epoch budget: exactly 30 epochs for every comparable run;
- approved device: CPU;
- automatic mixed precision: disabled on CPU;
- early stopping: disabled;
- baseline batch size: 16;
- deterministic mode: enabled where supported;
- screen seeds: 17, 29, and 43;
- confirmation seeds: 17, 29, 43, 59, and 71;
- every epoch checkpoint is saved locally so the registered selection rule can
  be applied;
- the optimizer and all version-dependent defaults are expanded from the
  pinned Ultralytics version in phase 8 and then held identical across paired
  variants.

If batch size 16 or another fixed setting is infeasible in the phase-8 smoke
test, the protocol must be amended before comparative training. It must not be
changed silently for one variant.

The target is less than 60 minutes per run. A projected duration of 60–240
minutes must be shown to Miguel before the full run. A projection above 240
minutes stops the run and requires a controlled alternative; data, input size,
or epochs must not be reduced silently.

## Baseline augmentation is completely disabled

The semantic requirement is stronger than setting one switch: the baseline
must contain no stochastic geometry, crop, color, mixing, erasing, or
multi-scale transformation. The registered Ultralytics arguments are:

| Family | Required baseline value |
|---|---:|
| HSV hue, saturation, value | 0 |
| Rotation, translation, scale, shear, perspective | 0 |
| Horizontal and vertical flip | 0 |
| Channel-order/BGR augmentation | 0 |
| Mosaic, MixUp, CutMix, Copy-Paste | 0 |
| Random erasing | 0 |
| Crop fraction | 1.0 |
| Multi-scale training | false |

Phase 8 must inspect the complete resolved configuration for the pinned
version. If that version adds another default transform, it must also be set
to its identity value before the baseline smoke test passes. Validation and
inference remain deterministic and unaugmented.

## Preserving UAV-P01 `IGNORE=255` semantics

### Why a sidecar is required

The standard YOLO polygon text format carries class and polygon coordinates,
but it has no pixel value equivalent to semantic-segmentation `IGNORE=255`.
Removing alpha-invalid regions from the polygon would incorrectly label them
as background. Keeping them as ordinary positive pixels would incorrectly
train on unavailable imagery. Neither is equivalent to UAV-P01.

### Registered representation

For each materialized image, phase 7 must write:

1. the standard YOLO class and original polygon label;
2. a lossless binary validity sidecar named with suffix `.valid.png`, where
   valid is exactly `alpha > 0`;
3. black RGB at every alpha-invalid pixel.

Reject the crop only when:

```text
building_polygon_alpha_invalid_fraction > 0.50
```

A fraction equal to 0.50 remains eligible. RGB intensity is never used to
infer validity.

### Registered loss and evaluation behavior

The project must use a local trainer/loss adapter rather than editing the
installed Ultralytics package:

- the original polygon and its original box remain the instance targets;
- the instance-level box and class losses remain active for every eligible
  building;
- the segmentation loss is multiplied by the resized binary validity mask,
  so alpha-invalid pixels contribute zero positive or negative mask loss;
- IoU and Dice calculations exclude alpha-invalid pixels;
- standard YOLO box metrics remain reportable;
- standard mask metrics must be accompanied by the ignore-aware project
  metrics, which are authoritative for pixel-mask selection.

Before any real training, automated checks must prove that invalid pixels have
zero segmentation-loss gradient, all-valid sidecars reproduce the ordinary
loss, dark-but-alpha-valid pixels remain supervised, and the strict 0.50
rejection boundary is unchanged.

## Checkpoint and confidence-threshold selection

The final event is never used for checkpoint, threshold, or stopping choices.
For each run:

1. train all 30 epochs without early stopping;
2. evaluate epochs 1–30 only on the five development-validation partitions;
3. evaluate a global confidence threshold grid from 0.05 through 0.95 in
   increments of 0.05;
4. for damage metrics, greedily match predictions to the one target building
   class-agnostically at mask IoU at least 0.50; class-aware box and mask AP
   are calculated separately;
5. record missed targets in a `missed` confusion-matrix column and count
   unmatched predictions as detection false positives;
6. calculate four-class macro F1 for every source and give the five sources
   equal weight;
7. select the epoch/threshold pair with the highest equal-source macro F1;
8. when primary scores are within 0.005, prefer higher combined
   major-plus-destroyed recall, then the higher minimum of major and destroyed
   recall, then higher ignore-aware mask mAP50-95, then the earlier epoch, then
   the higher threshold;
9. save the complete selection table, chosen epoch, chosen threshold, and
   reason.

Ultralytics `best.pt` may be retained as a diagnostic artifact but is not the
authoritative checkpoint unless it independently matches this rule.

This procedure uses validation data for development selection, so its metric
is not an unbiased final estimate. The sealed event is the only final external
evaluation.

## Required metrics

### Damage classification

- macro F1 and weighted F1;
- balanced accuracy;
- per-class precision, recall, and F1;
- confusion matrix with missed buildings visible;
- combined recall for `major damage` plus `destroyed`;
- dangerous false negatives, especially major/destroyed predicted as
  no/minor damage or missed;
- calibration when viable.

### Detection and segmentation

- precision, recall, mAP50, and mAP50-95 for boxes and masks;
- ignore-aware mean IoU, foreground mean IoU, and per-class IoU;
- ignore-aware Dice;
- building coverage and missed-building rate.

Every metric is reported pooled and separately by source, event, and damage
class where applicable. Imagery modality remains explicitly `UAS` for this
stage.

### Training curves

Every run records training and validation box, segmentation, classification,
and distribution-focal losses, plus the total or closest version-specific
equivalent. Missing validation-loss components must be identified explicitly;
training loss must not be relabeled as validation loss.

Training curves retain epoch on the horizontal axis and the observed loss on
the vertical axis. A separate explanatory figure plots binary cross-entropy
(log loss) against predicted probability for true labels 0 and 1. That figure
applies to the binary decisions used by the classification and instance-mask
components; it does not describe the box or distribution-focal losses and does
not replace the empirical epoch curves.

## Variant selection rules

Miguel approved a staged resource screen on 2026-08-10. Every candidate first
uses seed 17 with identical splits, initial weights, sample order, epochs, and
all non-tested settings. This single run is a filter only: it cannot produce a
`KEEP` or definitive `REJECT`, and its formal label remains `NEEDS FULL DATA`.
Its equal-source macro-F1, `major` and `destroyed` recall, dangerous false
negatives, source slices, segmentation metrics, and loss curves must be shown
to Miguel before deciding whether the candidate is promising or uncertain
enough to spend more computation.

Only candidates approved after that review expand to the paired seeds 17, 29,
and 43. At this three-seed screen, a candidate can advance only when:

- its mean equal-source macro-F1 difference is positive;
- it wins at least two of three paired seeds;
- mean major recall does not fall by more than 0.05;
- mean destroyed recall does not fall by more than 0.05;
- all geometry, validity, leakage, and artifact checks pass.

Confirmation uses all five paired seeds. `KEEP` requires:

- mean primary improvement of at least 0.01;
- a paired 95% uncertainty interval entirely above zero;
- no source losing more than 0.02 macro F1 on average;
- no mean major or destroyed recall loss greater than 0.05;
- evidence that the result is not driven by one source or one seed.

A geometrically unsafe or reliably harmful candidate is `REJECT`. A promising
but unresolved result is `NEEDS FULL DATA`; it is not forced into `REJECT`.
When overall performance differs by at most 0.005, dangerous-building recall
is the ethical tie-break.

## Experiment and artifact names

Experiment IDs use `Y8-UAV-<family><number>`:

| ID | Purpose |
|---|---|
| `Y8-UAV-B00` | no-augmentation baseline |
| `Y8-UAV-R01` | input-resolution comparison |
| `Y8-UAV-G01` | polygon placement/context comparison |
| `Y8-UAV-A01` | flips and rotations |
| `Y8-UAV-A02` | photometric augmentation |
| `Y8-UAV-A03` | translation augmentation |
| `Y8-UAV-A04` | zoom/resolution augmentation |

A run ID is:

```text
<experiment_id>__<variant_slug>__seed<seed>
```

Heavy and private artifacts remain local under:

```text
outputs/yolov8_uav/<experiment_id>/<run_id>/
```

Each run produces at least:

- resolved configuration and protocol snapshot;
- environment and weight-version record;
- split and dataset fingerprints;
- complete training/validation loss curves;
- checkpoint/threshold selection table;
- selected-checkpoint record;
- pooled, source, event, and class metrics;
- confusion matrix and ignore-aware segmentation metrics;
- timing and resource measurements.

Small sanitized summaries may be stored under
`reports/yolov8_uav/<experiment_id>/`. Datasets, imagery, generated crops,
validity sidecars, raw predictions with private paths, weights, checkpoints,
credentials, and `.env` files must never be committed.

## Phase-1 exit checks

- model, task, cases, labels, epochs, seeds, metrics, and selection rules are
  fixed;
- the final-event prohibition covers checkpoint and threshold selection;
- all baseline augmentations are explicitly disabled and must be re-audited
  against the pinned library version;
- UAV-P01 has a YOLO-compatible sidecar and loss policy without changing its
  alpha rule;
- artifact paths and names are fixed;
- no data, model weight, dependency, external service, or training run was
  used in phase 1.

This was the historical phase-1 exit. Phase 2 is now complete, and the
phase-3 final-event addendum above is active.
