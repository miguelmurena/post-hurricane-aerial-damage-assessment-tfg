# YOLOv8 UAV phase-11 parameter proposals

## Current result

**Proposal ID:** `Y8-UAV-P11-PARAMETER-PROPOSALS-v1`  
**Status:** `APPROVED AND FROZEN — IMPLEMENTATION/COST GATE PENDING`  
**Scientific training performed:** none

Miguel approved preparation of numerical proposals for the unresolved
`UAV-P09`, `UAV-A03`, and `UAV-A05` treatments on 2026-08-11. After reviewing
the resulting numbers and visual sheets, he approved and froze the six exact
definitions on the same date. The approval does not authorize a timing epoch
or a scientific run.

The audit used all 2,270 frozen TRAIN buildings and no VALIDATION or final-
event sample. It inspected no candidate model result. The machine-readable
definitions are in
`configs/yolov8_uav_phase11_parameter_proposals.json`; aggregate evidence is
in
`reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/parameter_proposals.json` and
`parameter_proposal_group_summary.csv`.

## Decisions already frozen

The same approval resolved four earlier preparation questions:

- `UAV-P00` applies the historical filter to both roles. The 13 filtered
  TRAIN crops are excluded. The four filtered VALIDATION crops remain in the
  frozen 972-building coverage denominator and count as missed buildings;
  severe filtered cases also count as dangerous false negatives. Metrics on
  retained predictions must be reported separately and cannot be used alone
  for selection. UAV-P01 alpha validity remains authoritative.
- `UAV-P07` repeats the exact historical 2–6 cm/pixel TRAIN augmentation
  range. It is not widened to 13 cm/pixel in this repetition. The 12.70
  cm/pixel Idalia source is an explicit limitation.
- `UAV-M01` remains `BLOCKED_NO_LOCAL_MATCHED_DSM`; no DSM download is
  authorized.
- the six runnable numerical definitions below are approved and frozen; the
  observed-condition A05 row remains blocked.

## UAV-P09 — exterior context

### Dataset-specific hypothesis

The original crop may let the model learn background or source-specific
context. Weakening only the valid exterior may make it rely more on the
released building while preserving the original polygon, building pixels,
alpha validity, and 96×96 geometry.

### Blur proposal

Gaussian radii 1.5, 3.0, and 5.0 pixels were compared on valid exterior pixels.
Building pixels were bit-exact unchanged and alpha-invalid pixels were restored
to black. The predeclared rule selected the smallest radius with at least 50%
median exterior gradient-energy reduction overall and at least 45% in every
TRAIN source.

| Radius | Overall median reduction | Weakest source | Rule |
|---:|---:|---:|---|
| 1.5 px | 46.68% | 40.83% | Fail |
| 3.0 px | 64.22% | 58.57% | Pass |
| 5.0 px | 74.04% | 69.24% | Pass |

**Proposal:** Gaussian radius **3.0 pixels**, applied only to alpha-valid
exterior pixels. It is the least aggressive candidate that passes. Two TRAIN
crops have no measurable exterior and are unchanged; the selection metric
uses the remaining 2,268 crops.

### Attenuation proposal

Exterior RGB multipliers 0.75, 0.50, and 0.25 produced median exterior
luminance ratios 0.7500, 0.5000, and 0.2500. The predeclared target was 0.50.

**Proposal:** multiply alpha-valid exterior RGB by **0.50**, with bit-exact
building pixels and black alpha-invalid pixels. The same two crops without
measurable exterior are unchanged.

Both proposals are `APPROVED_FROZEN`. Their visual comparison uses the same 20
TRAIN buildings as every prior phase-11 sheet.

## UAV-A03 — adaptive crop position

### Proposed interpretation

The crop 90/crop 80 rows vary position without changing scale. For each TRAIN
draw:

1. choose one of eight cardinal or diagonal source-window directions
   uniformly;
2. find the largest integer source-pixel displacement that stays inside the
   source raster and retains at least 90% or 80% of the released-polygon area
   visible in the original B00 window;
3. reduce that maximum, when necessary, to the largest zero-starting integer
   prefix whose every step produces one valid non-self-intersecting polygon;
4. sample an integer displacement uniformly from zero through that safe
   maximum;
5. read real neighboring source pixels and render the same-size source window
   with the fixed 96×96 B00 renderer.

The denominator is B00-visible polygon evidence because a small number of
buildings already touch an orthomosaic boundary. The transform cannot demand
roof evidence that lies outside the source image. VALIDATION remains clean.

| Proposal | Minimum retention at audited maximum | Median directional maximum | Buildings with all eight directions non-zero |
|---|---:|---:|---:|
| crop 90 | 90.00% | 14.35% of the applicable crop dimension (50 source pixels) | 2,265/2,270 |
| crop 80 | 80.00% | 21.87% (80.75 source pixels) | 2,265/2,270 |

Five buildings have at least one raster-edge direction whose safe maximum is
zero; the proposal handles that case without padding or invented pixels. The
geometry sheet is explicitly schematic because this audit used the frozen
materialized images plus master geometry, not the multi-gigabyte source
GeoTIFF pixels.

Both variants are `APPROVED_FROZEN`. This adaptive definition differs
from the already rejected fixed ±5% and ±10% translations: it guarantees the
target evidence per building and direction.

The single-polygon prefix is methodology amendment
`Y8-UAV-A03-SINGLE-POLYGON-SAFETY-v1`, approved by Miguel on 2026-08-11 during
implementation audit. It prevents a concave roof from becoming a disconnected
target that YOLO would represent with a false bridge. It affects 1/18,160
crop 90 direction cells and 5/18,160 crop 80 direction cells; no building is
excluded and the 90%/80% thresholds are unchanged.

## UAV-A05 — synthetic shadows

### TRAIN-only audit and limitation

The audit measured a deliberately weak proxy: pixels below 0.65 times the
within-building median luminance, and the building Q25/Q75 luminance ratio.
Across TRAIN, the proxy dark fraction has median 19.52% and interquartile range
11.39–28.28%; the transmission proxy has median 0.611 and interquartile range
0.447–0.759.

This is not a shadow detector. Dark roofs, roof materials, debris, and damage
are confounded with real cast shadows. The source medians also vary strongly:
the dark fraction ranges from 8.46% for LA DIV 01 to 28.54% for Kennedy Green.
By class it is 17.71% for no damage, 21.62% for minor, 24.12% for major, and
15.08% for destroyed. Those differences make a data-derived "observed
shadow" transform vulnerable to source and class bias.

### Synthetic proposals

Both proposed variants use a single linear half-plane cast-shadow mask with a
uniform direction from 0° to 180°. Coverage is defined on alpha-valid building
pixels; the soft mask continues coherently across all alpha-valid image pixels.
Alpha-invalid pixels return to black and VALIDATION is never augmented.

| Variant | Application probability | Building coverage | Transmission | Gaussian edge radius |
|---|---:|---:|---:|---:|
| soft 10–25% | 0.50 | uniform 0.10–0.25 | uniform 0.70–0.85 | uniform 2–4 px |
| moderate 25–50% | 0.50 | uniform 0.25–0.50 | uniform 0.55–0.75 | uniform 3–6 px |

The random draws must be deterministic from seed, epoch, and sample ID and
must not depend on source or damage class. Both rows are `APPROVED_FROZEN`.

`Y8-UAV-A05-SHADOW-OBSERVED` remains
`BLOCKED_PROXY_CANNOT_IDENTIFY_REAL_SHADOWS`. It needs a manual TRAIN-only
shadow annotation or another validated detector and a new approval. The
current proxy is useful for describing confounding, not for freezing an
observed-condition augmentation.

## Visual evidence

Three local-only sheets were inspected:

- `outputs/local_context/yolov8_uav_phase11_registry/parameter_proposal_visuals/P09_parameter_grid.png`;
- `outputs/local_context/yolov8_uav_phase11_registry/parameter_proposal_visuals/A03_crop_geometry_proposals.png`;
- `outputs/local_context/yolov8_uav_phase11_registry/parameter_proposal_visuals/A05_shadow_proposals.png`.

The P09 sheet confirms that exterior-only transformations preserve the
outlined building. The A03 sheet distinguishes the gray B00 window from the
blue proposed window and must not be read as a source-image rendering. The A05
sheet labels the red overlay as a dark-pixel proxy rather than ground-truth
shadow. The two synthetic shadow examples are visually coherent at their
range midpoints, but the sheet cannot establish a performance benefit.

## Frozen definitions and next gate

Miguel approved and froze all six runnable definitions:

1. P09 Gaussian exterior blur radius 3.0 pixels;
2. P09 valid-exterior multiplier 0.50;
3. A03 adaptive crop 90 sampling;
4. A03 adaptive crop 80 sampling;
5. A05 soft 10–25% parameters;
6. A05 moderate 25–50% parameters.

The observed-condition A05 row remains blocked and was not part of this
approval. Exact trainer integration and the no-training implementation audit
now pass; see `yolov8_uav_phase11_frozen_implementation.md`. No timing epoch
may start under the current authorization. Any 96-pixel timing or scientific
run still requires a separate approval against the current conservative
projection of 82.81 minutes.

## Reproduction

```bash
python scripts/prepare_yolov8_uav_phase11_parameter_proposals.py
python -m unittest tests/test_yolov8_uav_phase11_parameter_proposals.py
```

No download, dependency installation, external service, validation sample,
final-event source, timing epoch, or scientific model run is used.
