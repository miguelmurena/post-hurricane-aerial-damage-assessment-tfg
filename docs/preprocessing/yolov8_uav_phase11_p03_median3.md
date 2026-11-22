# YOLOv8 UAV phase 11 — P03 median 3x3 experiment

## Current status

`Y8-UAV-P03-MEDIAN3` is closed. Miguel approved its
exact definition on 2026-08-14. The full static and real-loader audits pass.
Miguel separately authorized exactly one timing epoch on 2026-08-14. It
completed successfully and the authorization is consumed. Miguel then
separately authorized exactly one 30-epoch scientific comparison with seed 17
against B00. That run completed and the authorization is consumed. Its
registered one-seed result is `NEEDS FULL DATA — INCONCLUSIVE`. Miguel closed
the candidate on 2026-08-14 without further seeds and kept median 3x3 excluded
from the UAV pipeline. P04 preparation and final-event access remain
unauthorized.

The historical CNN decision remains `UAV-P03 — REJECT`. This YOLO experiment
is separate and cannot overwrite that decision without new controlled model
evidence.

## Problem and hypothesis

Isolated pixel noise could hide small roof breaks, debris edges, and texture
cues. The candidate hypothesis is that a fixed median filter can suppress
that noise without changing the building geometry, labels, alpha validity, or
sample population.

The principal risk is excessive smoothing, especially for `major damage` and
`destroyed` buildings whose useful evidence may consist of small sharp edges.
The audit therefore measures the RGB effect and high-frequency-energy change
for the complete development population and separately for both severe
classes.

## Approved definition

The approved option is `B00_ISOLATED_96`:

1. start from the frozen 96x96 B00 `uint8` image;
2. apply `cv2.medianBlur(image, 3)` to all B00 pixels;
3. restore every UAV-P01 alpha-invalid pixel to black;
4. divide RGB by 255 only after preprocessing, as in B00;
5. apply the same deterministic transform to TRAIN and VALIDATION;
6. retain zero random augmentation.

This keeps the B00 renderer, resampling, padding, labels, geometry, validity,
population, and split assignments fixed. OpenCV's median operation is
per-channel, so the loader's temporary BGR order does not change the result.

## Difference from the historical experiment

The historical CNN script used OpenCV on the native crop before a 256x256
resize. The shared phase-11 visual used Pillow on an already rendered 96x96
image. Those definitions are not equivalent.

Miguel approved the 96x96 OpenCV option because it changes only denoising
relative to B00. Its limitation must remain explicit: a 3x3 window at 96x96
covers a larger physical area than a 3x3 window on most native crops, so the
YOLO treatment is a stronger smoother than the historical candidate.

## No-training audit result

All 3,242 development buildings pass the implementation, identity, alpha,
grouping, and sealed-event gates. P03 changes every crop and a median 77.59%
of alpha-valid pixels. Median RGB MAE is 3.74/255, while median
high-frequency energy is reduced to 63.74% of B00.

The effect is stronger in the 757 `major damage` and `destroyed` buildings:
median RGB MAE is 4.66/255 and median high-frequency energy is reduced to
60.02% of B00. The fixed 20-TRAIN visual confirms visible smoothing of roof
edges, debris, and fine break patterns. This is a severe-class risk, not
evidence of benefit.

The real Ultralytics loader passes the same 20 TRAIN visual samples and one
VALIDATION example from each of the 20 source/class cells. Candidate RGB is
bit-exact to direct OpenCV median filtering; labels, boxes, masks, and validity
remain bit-exact to B00. Invalid RGB remains black. Both report hashes match
the terminal handoff.

The technical decision is
`PASS_NO_TRAINING_GATES_NEEDS_TIMING_EPOCH_AUTHORIZATION`. The scientific
decision remains `PENDING`; static denoising evidence cannot produce `KEEP` or
`REJECT` without the registered controlled model comparison.

## Fixed safeguards

- 3,242 effective development buildings: 2,270 TRAIN and 972 VALIDATION;
- five development sources and the frozen group assignments;
- original released polygon and 0% context margin;
- 96x96 B00 renderer and UAV-P01 validity sidecars;
- black restoration for alpha-invalid pixels;
- unchanged YOLO labels, boxes, masks, and class IDs;
- no source GeoTIFF needed for the static P03 audit;
- zero Hurricane Laura references and source reads;
- no model load, epoch, candidate metric, download, or external service.

## Reproduction of the no-training gates

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_yolov8_uav_phase11_p03_median3.py'
.venv/bin/python scripts/audit_yolov8_uav_phase11_p03_median3.py
.venv/bin/python scripts/audit_yolov8_uav_phase11_p03_loader_integration.py
```

The first audit checks all 3,242 B00 inputs, produces a fixed 20-TRAIN visual,
quantifies the effect overall, by source, by class, by role, and for severe
classes, and verifies the leakage and Laura barriers. The second audit checks
20 TRAIN and 20 VALIDATION cases through the real Ultralytics loader without
loading a model.

Expected local artifacts:

- `reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/no_training_audit.json`;
- `reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/loader_integration_audit.json`;
- `outputs/local_context/yolov8_uav_phase11_p03_median3/sample_effects.csv`;
- `outputs/local_context/yolov8_uav_phase11_p03_median3/P03_median3_visual.png`.

Passing the static commands did not itself authorize training. The separately
authorized timing epoch is complete; its automatically emitted model metrics
remain prohibited for scientific selection.

## Completed timing command

The consumed timing authorization covered exactly this one-epoch command:

```bash
.venv/bin/python scripts/run_yolov8_uav_phase11_p03_timing.py --stage timing
```

It used CPU, 96x96 input, batch 16, seed 17, all 2,270 TRAIN and 972
VALIDATION buildings, one epoch-specific checkpoint, and the frozen P03
profile. Console metrics were an unavoidable trainer side effect and were not
extracted, interpreted, compared, or used for scientific selection.

The measured epoch including validation and checkpoint writing took 67.6739
seconds; total one-epoch wall time was 104.7479 seconds. The registered
30-epoch projection is 33.83695 minutes and is `WITHIN_TARGET`. All safety
checks pass, including zero Laura references and reads. Passing the timing gate
did not itself authorize a 30-epoch run or P04 preparation.

## Completed scientific run

Miguel separately authorized and completed exactly one scientific execution with these
fixed controls:

- 30 epochs and seed 17;
- all 2,270 TRAIN and 972 VALIDATION buildings;
- CPU, 96x96, batch 16, deterministic mode, and zero extra augmentation;
- identical B00 weights, checkpoint schedule, evaluation masks, threshold
  grid, and selection rule;
- deterministic P03 preprocessing in TRAIN and VALIDATION;
- zero Hurricane Laura references and reads;
- no later seed, P04 preparation, or automatic `KEEP` decision.

The executed command was:

```bash
MPLCONFIGDIR=/tmp/p03-matplotlib .venv/bin/python scripts/run_yolov8_uav_phase11_p03_scientific.py --stage all
```

The runner verified the three previous report hashes before loading a model.
It evaluated all 30 epoch checkpoints and 570 registered
checkpoint/threshold pairs, compared the result with B00 seed 17, and emitted
a bounded `P03_SCIENTIFIC_HANDOFF` block. One seed may produce `REJECT`,
`NEEDS FULL DATA — INCONCLUSIVE`, or
`NEEDS FULL DATA — STRONG IMPROVEMENT`, but never `KEEP`.

## Scientific result — seed 17

All scientific checks pass. The run completed 30 epochs and selected epoch 24
with confidence threshold 0.65. Hurricane Laura remained sealed with zero
references and zero source reads.

The primary equal-source macro F1 falls from 0.50408 for B00 to 0.50040 for
P03, a delta of -0.00368. This is inside the frozen B00 seed-variation boundary
of +/-0.01943 and therefore is neither a strong improvement nor a registered
large deterioration. Only two of five sources improve. Pooled macro F1 rises
slightly by 0.00477, but balanced accuracy falls by 0.00949 and building
coverage falls by 0.00720.

The severe-class result is unfavorable. `major damage` recall falls from
0.48551 to 0.36957, a delta of -0.11594 that exceeds the 0.05 guardrail.
`destroyed` recall rises by 0.03333, but combined major/destroyed recall falls
by 0.07018 and dangerous false negatives increase from 77 to 93. Dice and
foreground mean IoU also fall, while ignore-aware mask mAP50-95 rises by
0.01928.

The preregistered one-seed decision is
`NEEDS FULL DATA — INCONCLUSIVE`, not `KEEP`. The primary decline is too small
for the formal one-seed `REJECT` gate, but there is no stable cross-source
benefit and the minority/severe-class guardrail fails materially. The practical
recommendation is to keep median 3x3 excluded from the UAV pipeline, preserve
the historical CNN `REJECT`, and spend no additional seed unless Miguel
explicitly prioritizes resolving this remaining statistical uncertainty.

Miguel accepted that recommendation on 2026-08-14. The pipeline decision is
therefore `REJECT`, no later P03 seed is authorized, and P03 is formally
closed. This pipeline decision does not relabel the preregistered one-seed
scientific result, which remains `NEEDS FULL DATA — INCONCLUSIVE`.

Sanitized evidence:

- `reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/summary.json`;
- `reports/yolov8_uav/Y8-UAV-P03-MEDIAN3/comparison_to_b00_seed17.json`.
