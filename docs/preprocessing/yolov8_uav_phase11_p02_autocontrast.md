# YOLOv8 UAV phase 11 — P02 global auto-contrast result

## Outcome

`Y8-UAV-P02-AUTOCONTRAST` completed its candidate-specific gates, one timing
epoch, and the separately authorized 30-epoch seed-17 scientific experiment.
Its registered YOLO decision is:

```text
NEEDS FULL DATA — INCONCLUSIVE
```

This is not evidence that auto-contrast improves the model and it is not a
`KEEP`. The primary equal-source macro F1 is essentially unchanged, while
pooled classification and `major damage` recall deteriorate. The historical
CNN decision remains `UAV-P02 — REJECT`; the new YOLO result is kept beside it
as inconclusive one-seed evidence.

## Dataset-specific question

Some UAV crops may have a narrow tonal range that makes roof breaks, debris,
or subtle texture changes difficult to see. The registered hypothesis is that
per-crop global RGB auto-contrast may reveal those signals. The main risk is
that the same operation may amplify shadows, glare, sensor variation, or
background cues and reduce recall for `major damage` or `destroyed`.

## Frozen definition

Miguel approved the historical ordering and the B00-isolation adaptation on
2026-08-13:

1. read the native released-polygon crop;
2. apply the fixed UAV-P01 rule and fill alpha-invalid pixels with black;
3. derive the exact Pillow 9.0.1 `ImageOps.autocontrast` lookup table for each
   RGB channel using cutoff 0, no ignored value, and no tone preservation;
4. apply those source-derived lookup tables to the frozen B00 96×96 RGB;
5. restore alpha-invalid pixels and padding to black; and
6. divide RGB by 255 through the unchanged YOLO processor.

The lookup tables are derived before reduction, preserving the historical
tonal definition. Applying them to the frozen B00 pixels prevents GeoTIFF
overview selection or another resize implementation from becoming a second
experimental variable.

P02 is deterministic preprocessing for both TRAIN and VALIDATION. It is not
augmentation. Every other setting remains B00: 3,242 buildings, 2,270/972
roles, five sources, original polygon, 0% context, 96×96, labels, masks,
validity, zero augmentation, and the sealed Hurricane Laura barrier.

## Complete static audit

All 3,242 effective buildings were checked. The audit verifies:

- 3,242/3,242 B00 RGB, validity, and label file hashes;
- exact Pillow parity for every native-crop lookup table;
- zero determinism failures;
- zero changed validity sidecars, labels, boxes, masks, or building decisions;
- zero nonblack alpha-invalid pixels;
- zero cross-role sample, building, building-group, or split-group overlaps;
- zero augmentation rows; and
- zero references or source reads for Hurricane Laura.

The local lookup-table registry contains all 3,242 samples, is about 222 KiB,
and has SHA-256:

```text
04495b02cfcc5d92f62143ab5f2d15857b60260e61bd53d1bbbd91e22d2cdd96
```

## Pixel effect

P02 changes 2,928/3,242 samples; 314 are identical because their native tonal
range already produces an identity mapping. Although the median changed-pixel
fraction is 100%, the typical numerical change is small:

| Slice | Samples | Median changed valid pixels | Median mean absolute RGB change | Mean luminance-standard-deviation change |
|---|---:|---:|---:|---:|
| All classes | 3,242 | 100.0% | 1.77 / 255 | +1.88 |
| `major damage` + `destroyed` | 757 | 100.0% | 1.55 / 255 | +1.40 |
| `major damage` | 460 | 100.0% | 1.56 / 255 | +1.47 |
| `destroyed` | 297 | 100.0% | 1.55 / 255 | +1.31 |

There are stronger outliers: the maximum per-sample mean absolute RGB change
is 53.66 overall and 18.06 among dangerous classes. These cases do not fail a
static safety gate because geometry and evidence support remain intact, but
they make per-source and severe-class recall checks mandatory after any
scientific run.

The new local-only visual uses the same 20 deterministic TRAIN buildings as
the registry sheet. It shows B00, P02, and a four-times-amplified absolute
difference. No geometric or alpha anomaly is visible. The prior combined
P00/P02/P03 sheet is not reused for the P02 definition because it calculated
auto-contrast after the 96×96 render.

## Real YOLO loader audit

The registered Ultralytics 8.4.104 loader was exercised without loading model
weights. It checked the same 20 TRAIN examples and one deterministic
VALIDATION example from each of the 20 source/class cells. P02 RGB was
bit-exact to the source-derived lookup tables in both roles. Boxes, masks,
classes, and validity were bit-exact to B00, and invalid RGB remained black.

## Cost and next gate

The complete source, hash, LUT, visual, and static audit took about 129.1
seconds. Applying all 3,242 lookup tables to B00 took about 1.19 seconds in the
audit. This does not measure model training time.

Miguel separately authorized exactly one timing epoch on 2026-08-13. It passed
with the full 3,242-building population, seed 17, CPU, 96×96 input, the frozen
P02 profile, and zero final-event references or reads. The measured epoch,
including validation and checkpoint writing, took 143.549 seconds; the full
one-epoch wall time was 191.096 seconds. The protocol projection is therefore
71.7745 minutes for 30 epochs, within the 60–240 minute approval band.

Ultralytics automatically emitted its routine one-epoch metrics to the local
console, but they were not extracted into the timing report, interpreted,
compared, or used for scientific selection. Miguel then separately authorized
exactly one 30-epoch scientific run with seed 17. That authorization has been
consumed. No later seed and no later candidate is authorized.

## Scientific seed-17 result

The run completed 30 epochs and retained all 30 checkpoints. The registered
evaluation covered the same 972 validation buildings and all 570
checkpoint/threshold pairs. It selected epoch 9 at confidence threshold 0.45.
The runner measured 64.85 minutes of active training work, close to the
71.77-minute timing projection. The trainer's calendar elapsed time was 5.355
hours because the computer paused or lost resources several times; no epoch or
checkpoint was repeated. The 30-checkpoint evaluation then took 15.02 minutes.
All population, alpha, geometry, leakage, metric-completeness, and final-event
checks pass. The exact phase-7 target masks from B00 were reused only after all
972 files and their registered SHA-256 values were verified. P02 was applied
deterministically to both TRAIN and VALIDATION; labels, masks, validity, and
the split were unchanged. Hurricane Laura had zero references and zero reads.

| Metric | B00 seed 17 | P02 seed 17 | P02 − B00 |
|---|---:|---:|---:|
| Equal-source macro F1 | 0.5041 | 0.5031 | −0.0010 |
| Pooled macro F1 | 0.6263 | 0.5729 | −0.0534 |
| Weighted F1 | 0.6452 | 0.5867 | −0.0585 |
| Balanced accuracy | 0.6313 | 0.5976 | −0.0337 |
| Building coverage | 0.9681 | 0.9825 | +0.0144 |
| `major damage` recall | 0.4855 | 0.3623 | −0.1232 |
| `destroyed` recall | 0.7667 | 0.7778 | +0.0111 |
| Dangerous false negatives | 77 | 94 | +17 |
| Ignore-aware Dice | 0.8988 | 0.9050 | +0.0061 |
| Ignore-aware mask mAP50–95 | 0.3805 | 0.3811 | +0.0006 |

Only Steinhatchee River improves its source macro F1 (+0.2276). Kennedy Green
(−0.0960), San Carlos Island (−0.0157), Fort Myers Beach (−0.0426), and the
Ida source (−0.0784) decline. Thus only one of five sources is non-negative.
The main minority-class risk materialized in `major damage`: correct recalls
fall from 67/138 to 50/138, and dangerous false negatives increase by 17.
`destroyed` improves slightly, from 69/90 to 70/90.

The preregistered large-change boundary is ±0.01943 equal-source macro F1.
P02's −0.00102 lies inside normal B00 seed variation, so the registered rule
does not permit `REJECT`. It also fails every strong-improvement requirement:
the primary delta is not above +0.01943, fewer than three sources improve, and
the `major damage` recall drop exceeds 0.05. The result is therefore
`NEEDS FULL DATA — INCONCLUSIVE`, with an explicit severe-class warning.
One seed cannot produce `KEEP`. P02 is closed pending Miguel's review; P03 and
all later seeds remain locked.

## Evidence

- Configuration: `configs/yolov8_uav_phase11_p02_autocontrast.json`
- Sanitized audit:
  `reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/no_training_audit.json`
- Loader audit:
  `reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/loader_integration_audit.json`
- Timing audit:
  `reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/timing_epoch.json`
- Scientific summary:
  `reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/summary.json`
- Comparison with B00 seed 17:
  `reports/yolov8_uav/Y8-UAV-P02-AUTOCONTRAST/comparison_to_b00_seed17.json`
- Local-only visual:
  `outputs/local_context/yolov8_uav_phase11_p02_autocontrast/P02_autocontrast_visual.png`
- Local-only per-sample effects and LUT registry:
  `outputs/local_context/yolov8_uav_phase11_p02_autocontrast/`

## Reproduction

```bash
python scripts/audit_yolov8_uav_phase11_p02_autocontrast.py \
  --data-root /absolute/path/to/crasar_uas_preprocessing_dev_v1

YOLO_CONFIG_DIR=/temporary/writable/path \
  .venv/bin/python scripts/audit_yolov8_uav_phase11_p02_loader_integration.py
```
