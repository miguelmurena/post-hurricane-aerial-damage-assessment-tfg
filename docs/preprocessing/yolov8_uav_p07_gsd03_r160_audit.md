# Y8-UAV-P07-GSD03-R160 no-training audit

## Decision

**Audit ID:** `Y8-UAV-P07-GSD03-R160-NO-TRAINING-AUDIT-v1`  
**Date:** 2026-09-01  
**Candidate decision:** `REJECT — REDUNDANT PHYSICAL SCALE, INTERPOLATION ONLY`  
**Models / epochs:** 0 / 0

Miguel authorized preparation of the registered 3 cm/pixel hypothesis under
the selected R160 control, without timing or scientific training. The audit
implemented the exact two-stage question over all 3,242 frozen development
buildings and used the same 20 deterministic TRAIN buildings for visual
review. Hurricane Laura remained sealed with zero references and zero source
reads.

The candidate is rejected without training. Its intermediate image really is
resampled to approximately 3 cm/pixel, but the next operation fits that same
tight building crop to the same R160 content dimensions. This cancels the
physical-scale normalization before the image reaches the model. The final
metres-per-model-pixel, polygon geometry, labels, validity mask and padding are
identical to R160 for every building. Only the RGB interpolation history
changes.

## Controlled definition

The control and candidate use the same frozen split, 2,270 TRAIN / 972
VALIDATION buildings, five known sources, original released polygon, zero
added context, R160 canvas, aspect-preserving black padding, UAV-P01 alpha
policy, labels and no augmentation.

The single candidate operation is:

1. read the source crop with bilinear RGB resampling to
   `round(physical crop extent / 0.03 m)`;
2. bilinearly fit that intermediate RGB crop to the exact R160 control content
   dimensions;
3. reuse the direct R160 nearest-neighbour validity rendering and restore
   alpha-invalid pixels to black.

This is a valid implementation of the registered two-stage renderer, but it
does not create a different physical footprint at the model input.

## Full-population diagnostics

| Check | Result |
|---|---:|
| Buildings audited | 3,242 |
| TRAIN / VALIDATION | 2,270 / 972 |
| Stage-1 operations | 3,242 upsamplings |
| Stage-2 operations | 3,241 downsamplings, 1 upsampling |
| Maximum 3 cm target rounding error | 0.3922% |
| Maximum final physical-scale delta versus R160 | **0.0** |
| Geometry / label / validity changes | 0 / 0 / 0 |
| Bit-exact RGB images | 0 / 3,242 |
| Mean changed-pixel fraction | 57.55% |
| Mean absolute RGB difference | 0.833 / 255 |
| 95th percentile per-image mean absolute difference | 1.918 / 255 |

The fact that no image is bit-exact is not evidence of scale normalization.
The pixel differences are widespread but small and arise from performing two
bilinear operations instead of the direct R160 read. Steinhatchee, whose
native GSD is 12.70 cm/pixel, receives the largest average perturbation
(1.233/255) because it is first upsampled by about 4.23× and then generally
downsampled. This cannot recover missing roof detail.

## Why the hypothesis fails in this pipeline

Let the physical long side of a tight crop be `L`. Direct R160 represents it
with 160 content pixels, so its physical scale is `L / 160`. GSD03 first
represents the same extent with about `L / 0.03` pixels, but the second stage
again maps the same extent to 160 pixels. Its final scale is therefore also
`L / 160`.

In other words, tight per-building cropping followed by a fixed canvas makes
the target GSD disappear geometrically. The model sees the building at the
same size; it only sees a slightly different interpolation filter.

This result rejects `Y8-UAV-P07-GSD03-R160`; it does not prove that every
possible physical-scale design is useless. A genuinely different design
would need a fixed physical footprint around each building or a model that
consumes variable-size inputs without refitting them to the same canvas. That
would also change context, padding and possibly target visibility, so it is a
new methodology requiring a new owner decision rather than a continuation of
this candidate.

## Gates and limitations

- The audit is an implementation and equivalence result, not a model-quality
  experiment.
- No trainable dataset, model, checkpoint, timing epoch or performance metric
  was produced.
- The frozen split and every development-manifest seal check pass.
- Claims remain limited to the frozen five-source development population.
- The original exhaustive phase-11 scope is not reduced by this decision;
  Miguel must still decide whether to examine A05 or approve scope reduction
  and freeze the selected pipeline.

## Reproduction

```bash
python scripts/audit_yolov8_uav_p07_gsd03_r160.py \
  --data-root /absolute/path/to/crasar_uas_preprocessing_dev_v1
python -m unittest tests/test_yolov8_uav_p07_gsd03_r160_audit.py
```

Machine-readable evidence:
`reports/yolov8_uav/Y8-UAV-P07-GSD03-R160/no_training_audit.json`.
The sample-level table and visual sheet remain local-only under
`outputs/local_context/yolov8_uav_p07_gsd03_r160_audit/`.
