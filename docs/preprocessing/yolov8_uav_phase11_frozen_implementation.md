# YOLOv8 UAV phase-11 frozen-transform implementation audit

## Current result

**Implementation ID:** `Y8-UAV-P11-FROZEN-IMPLEMENTATION-v1`  
**Transform protocol:** `Y8-UAV-P11-FROZEN-TRANSFORMS-v2`  
**Status:** `PASS — READY FOR VISUAL REVIEW AND SEPARATE TIMING APPROVAL`  
**Model or timing epoch executed:** none

The six definitions approved by Miguel are integrated into the validity-aware
YOLOv8 data loader and fail closed if a parameter, role boundary, seed, or
protocol identifier changes. The audit loaded no model, computed no candidate
metric, and did not start a timing or scientific epoch. Hurricane Laura
remained sealed with zero references and zero source reads.

The machine-readable definition is
`configs/yolov8_uav_phase11_frozen_implementation.json`. Sanitized evidence is
stored in
`reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/frozen_implementation_audit.json`
and `frozen_loader_integration_audit.json`. Source imagery, individual crops,
and the visual audit remain under ignored `outputs/local_context/` paths.

## Implemented treatments

| Variant | Exact implementation | Role scope |
|---|---|---|
| `Y8-UAV-P09-BLUR` | Pillow Gaussian radius 3.0; replace only alpha-valid exterior RGB; building RGB remains bit-exact; invalid RGB returns to black | Same deterministic preprocessing in TRAIN and VALIDATION |
| `Y8-UAV-P09-ATTENUATED` | Multiply alpha-valid exterior RGB by 0.50, round to nearest uint8; building RGB remains bit-exact; invalid RGB returns to black | Same deterministic preprocessing in TRAIN and VALIDATION |
| `Y8-UAV-A03-CROP90` | Uniform direction among eight source-window directions; uniform integer step from zero through the per-building safe maximum; at least 90% B00-visible polygon retention; fixed 96 renderer | TRAIN only; VALIDATION bit-exact to B00 |
| `Y8-UAV-A03-CROP80` | Same adaptive source-window sampler with at least 80% retention | TRAIN only; VALIDATION bit-exact to B00 |
| `Y8-UAV-A05-SHADOW10-25` | Probability 0.5; one coherent linear half-plane; coverage 0.10–0.25; transmission 0.70–0.85; Gaussian edge radius 2–4 px | TRAIN only; VALIDATION bit-exact to B00 |
| `Y8-UAV-A05-SHADOW25-50` | Probability 0.5; coverage 0.25–0.50; transmission 0.55–0.75; Gaussian edge radius 3–6 px | TRAIN only; VALIDATION bit-exact to B00 |

Random A03 and A05 draws use a SHA-256-derived generator keyed by transform
protocol, variant, seed, epoch, and sample ID. Their result is independent of
data-loader order. The blocked `Y8-UAV-A05-SHADOW-OBSERVED` row is not
implemented.

## Approved A03 geometry amendment

The first exhaustive source render found that moving a rectangular window
across a concave released polygon can leave two disconnected visible
components. A single YOLO polygon cannot represent that result without a
self-intersection or an invented bridge of target area.

Miguel approved `Y8-UAV-A03-SINGLE-POLYGON-SAFETY-v1` on 2026-08-11. After the
original raster-and-retention maximum is computed, the implementation reduces
it to the largest integer prefix starting at zero for which every selectable
step produces one valid, non-self-intersecting polygon. The retention target,
eight directions, uniform distributions, TRAIN-only scope, and clean
VALIDATION do not change; no building is excluded.

The exhaustive 2,270-building × 8-direction audit found:

| Variant | Direction cells | Topology-limited cells | Unique buildings | Total maximum reduction | Largest single reduction |
|---|---:|---:|---:|---:|---:|
| crop 90 | 18,160 | 1 | 1 | 2 source px | 2 source px |
| crop 80 | 18,160 | 5 | 5 | 245 source px | 98 source px |

The minimum selected retention remained 0.900000 for crop 90 and 0.800044 for
crop 80. Convex polygons use the mathematical guarantee that the intersection
of two convex polygons remains convex and connected; concave polygons undergo
the complete integer-prefix check.

## Audit coverage and results

- P09 processed all 3,242 effective samples: 2,270 TRAIN and 972 VALIDATION.
  Maximum building-pixel difference was zero, and no alpha-invalid RGB value
  became nonblack.
- Each A03 variant rendered all 2,270 TRAIN samples at epoch 0, audited all
  18,160 building-direction cells, repeated the 20 common visual samples, and
  passed a lossless cache round trip. No VALIDATION sample was augmented.
- Each A05 variant audited 6,810 deterministic parameter draws: all 2,270
  TRAIN buildings at epochs 0, 1, and 7. Application fractions were 0.49721
  and 0.49486, close to the registered probability 0.5. Draw bounds, achieved
  rasterized building coverage, invalid fill, every source, and every damage
  class passed.
- The actual Ultralytics 8.4.104 loader accepted all six TRAIN profiles. A03
  and A05 validation tensors were bit-exact to B00. P09 changed validation RGB
  deterministically while leaving validity, boxes, and masks unchanged.
- TRAIN/VALIDATION sample, building, and split groups remained disjoint.

The local 20-row contact sheet compares B00 with all six variants on the same
representative TRAIN buildings. Visual inspection found the expected context
weakening, real source-window displacement, and coherent soft shadows without
invalid-pixel leakage or an unexplained rendering artifact. The sheet cannot
establish a performance benefit.

## Environment boundary and cache

The registered YOLOv8 environment contains Ultralytics but not `rasterio`; the
existing raster-preparation environment contains `rasterio` but not
Ultralytics. No dependency was installed. A03 therefore uses a lossless local
NPZ bridge keyed by variant, epoch, and sample ID. The audit cache contains
only the 20 visual TRAIN samples for two variants and three audit epochs (120
items, about 2.8 MB). It is ignored and must never be committed.

A complete timing or training cache has not been built. Preparing a timing
epoch requires a separate authorization and must verify all 2,270 cached
TRAIN items before YOLO loads them. Scientific training would require the
registered schedule for every authorized epoch; missing cache entries fail
closed. The ignored 36,320-row A03 geometry registry preserves the audited
direction-specific maxima so later authorized cache preparation does not need
to repeat the full topology search.

## Remaining gate

The implementation audit does not authorize execution. The next permitted
decision is whether to prepare and run a single timing epoch. The current
generic 96-pixel conservative projection remains 82.81 minutes per full
30-epoch candidate before transform-specific timing. Scientific runs and
candidate metrics remain prohibited until separately approved.

## Reproduction

```bash
python3 scripts/audit_yolov8_uav_phase11_frozen_implementation.py \
  --data-root /absolute/path/to/crasar_uas_preprocessing_dev_v1

.venv/bin/python scripts/audit_yolov8_uav_phase11_loader_integration.py

python3 -m unittest \
  tests/test_yolov8_uav_phase11_frozen_implementation.py
```

The first command uses only local development imagery. Neither command loads
a model, starts an epoch, evaluates a candidate, downloads data, installs a
dependency, or accesses an external service.
