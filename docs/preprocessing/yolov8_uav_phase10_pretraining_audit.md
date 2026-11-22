# YOLOv8 UAV phase-10 pretraining audit

## Status

**Experiment family:** `Y8-UAV-P10`  
**Date:** 2026-08-11  
**Status:** `PHASE 10 COMPLETE`  
**Reference:** `Y8-UAV-B00`  
**Protocol:** `Y8-UAV-PROTOCOL-v1`

Miguel approved 160 pixels on 2026-08-10 and then approved the complete staged
closure: seed 17 followed by paired seeds 29 and 43 for the baseline, 160-pixel
candidate, and independent 10% margin candidate. All nine controlled runs are
complete. The final three-seed result is documented in
`docs/preprocessing/yolov8_uav_phase10_multiseed_conclusion.md`.

## Controlled comparison boundary

Every materialized candidate contains the same 3,242 effective buildings as
the phase-9 baseline: 2,270 training and 972 validation cases. Building IDs,
split groups, five source files, initial weights, seed 17, 30-epoch target,
batch 16, CPU backend, disabled mixed precision, zero augmentation, and the
UAV-P01 alpha policy remain fixed. Rejected dark-RGB validity, global
auto-contrast, and median filtering remain absent.

All source hashes and split checks passed. There are zero cross-role sample,
building, or split-group conflicts. Hurricane Laura produced zero references
and zero source reads.

## Resolution hypothesis and measured geometry

The dataset-specific hypothesis is that 96x96 removes roof-detail cues that
may be important for damage severity, particularly `major damage` and
`destroyed`. The training crops have a median native long side of 511 source
pixels, and 2,191 of 2,270 training cases (96.52%) are downsampled at the
96-pixel baseline.

The geometry audit used only the fixed training population for selection.
Validation geometry was summarized but did not choose the resolution.

| Input | Training crops downsampled | Training crops upsampled | Measured 30-epoch projection | Pretraining decision |
|---:|---:|---:|---:|---|
| 96 baseline | 2,191 / 2,270 (96.52%) | 74 / 2,270 (3.26%) | 52.39 min actual baseline | Reference |
| 128 | 2,064 / 2,270 (90.93%) | 206 / 2,270 (9.07%) | 43.27 min | `NEEDS FULL DATA` |
| 160 | 1,959 / 2,270 (86.30%) | 307 / 2,270 (13.52%) | 56.78 min | `NEEDS FULL DATA` — recommended screen |
| 192 | 1,915 / 2,270 (84.36%) | 354 / 2,270 (15.59%) | 67.52 min | `BLOCKED` pending time approval |
| 256 | 1,862 / 2,270 (82.03%) | 407 / 2,270 (17.93%) | 110.46 min | `BLOCKED` pending time approval |

Each cost projection used one complete epoch over all 3,242 cases with the
registered phase-9 controls. Model metrics from these one-epoch runs are
prohibited from candidate selection and were not used. The projection is 30
times the measured training-epoch plus first validation-pass duration; model
setup and Ultralytics' extra final validation are excluded.

The geometric return begins to flatten after 160 pixels: moving from 128 to
160 reduces the downsampled training share by 4.63 percentage points, while
160 to 192 reduces it by only 1.94 points and crosses the one-hour approval
boundary. Therefore 160 is the recommended single full resolution screen. It
is not a `KEEP` decision; performance and minority-class evidence are still
required.

### Minority-class geometry

At 160 pixels, 95.65% of `major damage` and 99.52% of `destroyed` training
crops are still downsampled, compared with 74.18% of `no damage`. This supports
testing a higher resolution because the severe classes retain the greatest
potential to recover native detail. It does not prove a model benefit. Exact
precision, recall, F1, dangerous false negatives, and segmentation effects for
the minority classes remain unavailable until the controlled 30-epoch screen.

## Ten-percent margin

The candidate adds 10% of the original bounding-box width and height on every
side before raster clipping, while retaining 96x96 output and all baseline
controls. Its hypothesis is that nearby context and imperfect released
polygon placement may contain useful evidence. Its cost is loss of building
detail: mean training polygon area falls from 53.70% to 37.17% of the fixed
canvas, a relative reduction of 30.79%.

The same 20 validation buildings were compared visually. The added context is
present, the target building remains aligned with its mask, and no empty or
wrong-building crop was observed. Historical small-CNN evidence rejected this
margin, including a reduction in `destroyed` recall, but the phase plan
requires a YOLO-specific controlled comparison before carrying that decision
to this model family.

**Pretraining decision:** `NEEDS FULL DATA` against `Y8-UAV-B00`.

## Partial corrected-polygon Oracle

The official nearest-vector correction can be reproduced only for San Carlos,
Ft. Myers Beach, and Louisiana DIV-01. It covers 1,680 of 3,242 cases (51.82%)
and leaves Kennedy Green and Steinhatchee unchanged. The covered and uncovered
sets are therefore also different sources and events; a pooled five-source
score could not isolate polygon correction from source composition.

Coverage includes all four damage classes, but it is uneven. In validation,
corrected/uncorrected counts are 193/262 for `no damage`, 157/132 for `minor
damage`, 72/66 for `major damage`, and 82/8 for `destroyed`. This imbalance is
especially dangerous for interpreting minority-class effects.

The same 20 validation cases were inspected. Corrected crops move as expected
where vectors exist, uncovered sources remain pixel-identical to the original
geometry, and no empty target or obvious mask displacement was found. The
vectors are human-curated reference data and are not assumed to exist for a
new disaster.

**Decision:** `BLOCKED` as a uniform five-source candidate and prohibited from
an automatic production `KEEP`. A restricted source-matched diagnostic would
require a separate, explicitly labelled design decision.

## Visual and local artifacts

The six candidate datasets and their source-image comparison sheets remain
local under:

```text
outputs/local_context/yolov8_uav_phase10/
```

The sheets use the same 20 fixed validation sample IDs for the baseline and
each candidate. Source imagery, crops, masks, model weights, and one-epoch
checkpoints remain ignored by Git and must not be committed or published.

## Completed controlled screen

The approved screen compared `Y8-UAV-R160` and `Y8-UAV-M10` independently
against `Y8-UAV-B00` with paired seeds 17, 29, and 43. Every run completed 30
epochs and the registered 30-checkpoint/19-threshold evaluation. The primary
metric was equal-source macro F1 so that a large source could not dominate the
decision.

R160 improved the primary metric in all three paired seeds. Its mean delta was
+0.04659, mean `major damage` recall delta was -0.01932, mean `destroyed`
recall delta was +0.04815, and mean dangerous-false-negative delta was -1.0.
It passed all five registered screen checks.

M10 improved the primary metric in seeds 17 and 29 but lost in seed 43. Its
mean delta was +0.01219, mean `major damage` recall delta was -0.00725, mean
`destroyed` recall delta was +0.01111, and mean dangerous-false-negative delta
was +2.67. It also passed the registered mean guardrails and the two-of-three
win rule, but its result is less stable and substantially weaker than R160.

**Decisions:** R160 = `NEEDS FULL DATA`; M10 = `NEEDS FULL DATA`; partial
Oracle = `BLOCKED`. A three-seed screen is not allowed to issue `KEEP`. Both
performance candidates are therefore eligible for later five-seed
confirmation, but R160 is the provisional phase-11 base because it achieved
the largest mean primary gain and won all three seeds. R160 and M10 must not be
combined.

The previous UAV-P06 small-CNN decision retains 96x96 for that model and
evaluation design. It is not silently overwritten. Phase 10 supplies
model-specific YOLOv8 evidence favoring R160 provisionally; only phase-12
five-seed confirmation can turn that into a final frozen decision.

Hurricane Laura remained sealed with zero references and zero source reads
across all nine runs. Phase 11 was not started.
