# YOLOv8 UAV phase 11 — P04 masked-building experiment

## Current status

**Candidate:** `Y8-UAV-P04-MASK`  
**Exact alias:** `Y8-UAV-P09-BLACK`  
**Control:** `Y8-UAV-B00`  
**Status:** `CLOSED — REJECT MASKING, RETAIN B00`

Miguel authorized preparation of the next single phase-11 candidate on
2026-08-14. Both corrected v2 no-training gates now pass. Miguel subsequently
authorized exactly one timing epoch on the frozen full development population
with seed 17. The epoch is for cost measurement only: automatically printed
model metrics are prohibited. Attempt 01 stopped after opening the local model
weights but before any epoch, batch, training directory, checkpoint, or timing
metric because the shared deterministic-validation allowlist omitted the P04
family. The integration is corrected and the no-training preflight passes, but
the failed authorization is consumed. On 2026-08-15 Miguel explicitly chose
to skip another timing attempt and authorized exactly one 30-epoch P04 v2
scientific run with seed 17 against B00. The candidate-specific duration is
therefore unknown before execution. The run completed all 30 epochs on
2026-08-15 in 37.08 wall-clock minutes and passed every scientific check.
Later seeds, another P04 candidate, downloads, installations, and Hurricane
Laura access remain unauthorized.

## Loader correction after the first audit attempt

The v1 static audit passed all 3,242 hash-verified inputs. The first real-loader
attempt then failed before completing the first TRAIN sample comparison. The
candidate RGB matched the mask produced from Ultralytics' internal geometry,
but that geometry had already resampled the six-point label to 1,000 float32
points. On the first failing sample, this changed 146 boundary pixels relative
to the exact frozen label.

V2 fixes the cause rather than weakening the audit. The transform now derives
the mask from the exact paired YOLO label text, caches it locally, and refuses
any canvas other than frozen B00-96. The previously failing case now has zero
RGB mismatch pixels and bit-exact targets. A clean v2 static audit over all
3,242 inputs and a real-loader audit over 20 TRAIN and 20 VALIDATION cases now
both pass. Their frozen report hashes are
`97a307df78cedb2438729b140d4052928d178c42c1dc7193905b3272822f2135` and
`9001a6db0a75994f7d17b4614870fed96bbf81106b646a37f4c3313ed22da858`.
No model, epoch, candidate metric, final-event access, download, or external
service was involved in either audit.

## V2 no-training result

- 3,242 total samples: 2,270 TRAIN and 972 VALIDATION;
- 3,173 samples change and all valid exterior pixels become black;
- building RGB is preserved bit-for-bit;
- labels and geometry remain unchanged;
- leakage overlaps, Laura references, and Laura source reads are all zero;
- severe buildings lose a median 47.745% valid exterior area and have median
  RGB MAE 50.1421, so lost severe-damage context remains the main risk;
- real-loader targets are bit-exact to B00 in all 40 audited cases.

The scientific decision remains `PENDING`. Passing these gates proves that the
treatment is implemented as specified; it does not show that masking improves
the model.

## Problem and hypothesis

The B00 0% bounding box retains incidental pixels outside the released
building polygon. Those pixels may help because they can contain debris,
flooding, displaced materials, fallen vegetation, and nearby damage. They may
also create background shortcuts that distract the model from damage to the
building itself.

The candidate hypothesis is that replacing the entire polygon exterior with
black will force the model to use building evidence and improve damage
recognition. The main risk is the opposite: removing useful exterior evidence
may reduce recall for `major damage` and `destroyed`.

## Frozen definition

For every TRAIN and VALIDATION sample:

1. load the exact frozen 96×96 B00 RGB image and UAV-P01 validity sidecar;
2. rasterize the original released polygon on the unchanged B00 canvas;
3. preserve every alpha-valid RGB pixel inside the polygon bit-for-bit;
4. set every pixel outside the polygon to black;
5. restore every alpha-invalid pixel to black;
6. leave labels, boxes, masks, validity, population, roles, normalization, and
   zero-augmentation settings unchanged.

The treatment is deterministic and is applied identically to TRAIN and
VALIDATION. It is exactly the registered P09 black-exterior treatment, so one
future scientific result may serve both logical aliases after the equivalence
checks pass. It is still being executed now only as the current P04 candidate.

The mask uses the hash-verified frozen YOLO label as the geometry source of
truth and freezes Pillow 12.3.0 as its rasterizer. A preparation check found
that this version assigns 1--4 additional boundary pixels in 62 of 3,242
labels compared with the polygon-pixel count stored by the earlier dataset
build environment. The labels, boxes, targets, images, and splits are not
changed. The audit records this known boundary-only diagnostic explicitly so
that it cannot be mistaken for a population or geometry change.

## Historical evidence

The earlier small-CNN focused tie-break compared 0%, masked building, and
+12.5% context across five seeds. Masking lost to 0% in every seed:

| Metric | Historical masked-minus-0% change |
|---|---:|
| Equal-event macro F1 | −0.0461 |
| Major-damage recall | −0.1543 |
| Destroyed recall | −0.2648 |

That evidence supports caution but does not decide the YOLO result. The new
comparison uses the full frozen 3,242-building development population and the
current YOLOv8n-seg protocol.

## Fixed safeguards

- 2,270 TRAIN and 972 VALIDATION buildings from five known sources;
- same building, duplicate, and split-group assignments as B00;
- validation within known sources, not unseen-source or unseen-event evidence;
- UAV-P01 `alpha > 0`, invalid RGB black, and invalid target loss excluded;
- no P00 dark-RGB rule, P02 auto-contrast, P03 median filter, or augmentation;
- same 20 deterministic TRAIN samples for visual evidence;
- Hurricane Laura remains sealed with zero references and zero reads;
- one seed can never produce `KEEP`;
- the 0.05 recall guardrails for `major damage` and `destroyed` remain fixed.

## Timing attempt 01 and corrected runner

The runner first revalidates the two v2 report hashes, exact population,
environment, sealed final event, transform profile, one-epoch limit, seed 17,
96×96 input, batch 16, and zero augmentation. It refuses an existing timing
result so that the authorization cannot be reused accidentally.

Attempt 01 exposed a missing shared-runner registration before training. P04
was already implemented in the validity-aware loader, but its family was not
in the upstream allowlist and was not routed to its own profile validator. The
correction adds those two exact connections and makes preflight exercise the
shared registration before a timing attempt. All 48 relevant tests and the
3,242-sample no-training preflight pass after the correction.

There is no authorized timing retry. The recorded failure is
`reports/yolov8_uav/Y8-UAV-P04-MASK/timing_attempt_01_failure.json`.

## Seed-17 scientific result

The registered rule selected epoch 16 and confidence 0.60 after evaluating all
30 checkpoints and 570 checkpoint/threshold pairs. All population, target,
alpha, loader, preprocessing, metric-completeness, and Laura gates pass.

| Metric | P04 minus B00 seed 17 |
|---|---:|
| Equal-source macro F1 | -0.00389 |
| Pooled macro F1 | -0.02504 |
| Weighted F1 | -0.02574 |
| Balanced accuracy | -0.01017 |
| Building coverage | -0.01132 |
| Combined major/destroyed recall | +0.04386 |
| Major-damage recall | +0.00725 |
| Destroyed recall | +0.05556 |
| Dangerous false negatives | -10 |
| Ignore-aware Dice | +0.02920 |
| Foreground mean IoU | +0.05857 |
| Ignore-aware mask mAP50-95 | +0.13507 |

Four of five sources improve slightly, but Kennedy Green Mobile Homes falls
-0.05777 macro F1. The source-balanced change remains inside normal B00 seed
variation (±0.01943), so it is not a strong improvement. Classification also
loses precision in both severe classes and minor-damage recall falls -0.09689.
The severe-recall and segmentation gains are useful counter-signals: combined
severe recall rises and dangerous false negatives fall from 77 to 67.

The formal one-seed decision is `NEEDS FULL DATA — INCONCLUSIVE`. It is neither
a `KEEP` nor a definitive rejection from this YOLO run. The practical default
recommendation is to preserve the existing 0% B00 pipeline because primary
classification does not improve reliably across sources. Additional seeds
would be justified only if confirming the severe-safety signal becomes a
specific priority. The calibration output is diagnostic only (ECE 0.26347;
Brier 0.29105), not full four-class calibration.

The scientific command is consumed and must not be rerun.

## Owner closure — 2026-08-15

Miguel accepted the practical recommendation and closed P04 without additional
seeds. The one-seed scientific label remains `NEEDS FULL DATA — INCONCLUSIVE`;
the operational pipeline decision is `REJECT`. The current pipeline retains
`Y8-UAV-B00`, its 0% building bounding box, and its exterior context. Exact
black polygon-exterior masking is excluded. The severe-recall and segmentation
gains remain documented as future research evidence, not as authorization to
change the current pipeline.

No later P04 seed or next-candidate preparation is authorized by this closure.

## Prepared artifacts

- configuration: `configs/yolov8_uav_phase11_p04_mask.json`;
- transform: `scripts/yolov8_uav_phase11_p04_mask.py`;
- static audit: `scripts/audit_yolov8_uav_phase11_p04_mask.py`;
- real-loader audit: `scripts/audit_yolov8_uav_phase11_p04_mask_loader.py`;
- single-use timing runner: `scripts/run_yolov8_uav_phase11_p04_timing.py`;
- single-use scientific runner:
  `scripts/run_yolov8_uav_phase11_p04_scientific.py`;
- tests: `tests/test_yolov8_uav_phase11_p04_mask.py`;
- sanitized audit reports under `reports/yolov8_uav/Y8-UAV-P04-MASK/`;
- local-only visual and per-sample effects under
  `outputs/local_context/yolov8_uav_phase11_p04_mask/`.

No dataset, crop, source image, model weight, or checkpoint is added to the
repository by this preparation.
