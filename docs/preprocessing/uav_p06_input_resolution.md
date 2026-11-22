# UAV-P06: input resolution, aspect ratio, padding, and interpolation

## Current status

**`COMPLETE — KEEP the current 96 × 96 padded-bilinear input.`**

The completed TRAIN-30% screen found no larger input that passed the
preregistered promotion rule. The untouched final event, official-Test
sources, and the historical internal-test rows were not read.

## Scientific question

The current reference classifier receives a 96 × 96 RGB image for every
building. All native building crops are larger than that input, so 96 × 96
always discards source pixels. Subtle roof damage may therefore disappear.

Larger model inputs may retain useful damage evidence, but they also increase
training cost and may only enlarge already-small crops without adding native
detail. UAV-P06 asks whether a larger deterministic input produces a stable
classification benefit that justifies this cost.

## Approved protocol exception

Miguel approved the following exception on 2026-08-01:

- use only the exact fixed TRAIN-30% subset;
- do not run TRAIN-10% or TRAIN-20%;
- preserve scientific quality through paired seeds, the existing fixed
  cross-orthomosaic evaluation set, per-event reporting, severe-class
  guardrails, and staged promotion.

This saves computation but removes evidence about how the preprocessing effect
changes from 10% to 20% to 30% training data. That limitation must remain in
the final report.

## Frozen comparison boundary

UAV-P06 reuses the exact validated UAV-P04/P05 boundary:

| Role | Buildings | Orthomosaics | Events |
|---|---:|---:|---|
| TRAIN-30% | 207 | 2 | Ian and Ida |
| Fixed development evaluation | 331 | 2 different orthomosaics | Ian and Ida |

The reused manifest has zero prohibited overlap in sample ID, building ID,
orthomosaic/flight/sequence surrogate, exact-duplicate group, and pHash≤6
perceptual-duplicate group. Every source is from the official CRASAR `Train`
partition.

The following remain frozen:

- UAV-P01 alpha validity and black fill;
- UAV-P04 original 0% building bounding box with preserved aspect ratio and
  symmetric black square padding;
- UAV-P05 original released polygon, without correction or buffer;
- `SmallDamageCNN`, class-weighted cross-entropy, AdamW, 25 epochs, batch size
  16, no scheduler, no augmentation, and final-epoch evaluation;
- normalization `uint8 / 127.5 - 1.0`, pending UAV-P08.

## TRAIN-30% geometry audit

The no-training audit computed statistics only from the 207 fixed training
buildings.

| Input | Downsampled | Upsampled | Median scale | Mean square padding |
|---:|---:|---:|---:|---:|
| 96 | 207 (100.00%) | 0 (0.00%) | 0.2030× | 24.96% |
| 256 | 197 (95.17%) | 10 (4.83%) | 0.5412× | 24.95% |
| 384 | 150 (72.46%) | 57 (27.54%) | 0.8118× | 24.96% |
| 512 | 73 (35.27%) | 134 (64.73%) | 1.0825× | 24.95% |
| 768 | 13 (6.28%) | 194 (93.72%) | 1.6237× | 24.95% |
| 1024 | 4 (1.93%) | 203 (98.07%) | 2.1649× | 24.95% |

The audit demonstrates a dataset-specific problem at 96: every training crop
is reduced. It also shows that 1024 is not a useful use of computation for this
reference experiment because 203/207 inputs would be enlarged rather than
preserve additional native pixels. Therefore, 1024 is excluded before any
model result is seen. This exclusion is not evidence that a 1024 model would
have lower classification accuracy.

The high-resolution control remains 768. The area-downsampling comparison is
run only if the selected finalist downsamples at least 20% of TRAIN-30%; below
that threshold, the interpolation change affects too few training buildings to
justify another grid.

## Visual evidence

The deterministic visual comparison uses eight TRAIN-30% buildings covering
all four damage classes and includes small and elongated crops. It confirms
that 96 visibly removes fine detail, while the appearance becomes effectively
unchanged between the largest upsampled inputs.

The figure contains UAV source pixels and therefore remains local at:

```text
outputs/local_context/uav_p06_input_resolution/UAV-P06_visual-comparison.png
```

It must not be staged, committed, pushed, or published.

## Historical 96 × 96 baseline reuse

The existing five 96 × 96 `margin_0` runs from the UAV-P04 focused tie-break
use the same 207 training buildings, 331 evaluation buildings, model,
optimizer, batch size, epoch count, normalization, padding, interpolation, and
seeds required by UAV-P06.

The UAV-P06 96 × 96 renderer produced the same byte-level input digest as the
UAV-P05 original-0% reference:

```text
53d2c65e70e281d7361f0bf7d9d4ce00c3fcc63884841eddaac19382021e672d
```

All equivalence checks pass. Reusing those five runs avoids unnecessary
training while preserving paired initialization for seeds 17, 29, 43, 59,
and 71.

## Completed staged experiment

### 1. Feasibility

One epoch with seed 17 established operational cost only; its classification
metrics were not used for selection.

| Input | Seconds/epoch | Peak RSS | Inference/building |
|---:|---:|---:|---:|
| 96 | 1.53 | 0.40 GB | 1.15 ms |
| 256 | 7.49 | 0.52 GB | 5.93 ms |
| 384 | 22.30 | 0.83 GB | 21.40 ms |
| 512 | 44.78 | 1.25 GB | 41.01 ms |
| 768 | 95.36 | 1.50 GB | 117.92 ms |

All five sizes were feasible with batch size 16, but 768 required about 62
times the seconds per epoch and about 104 times the per-building inference
latency of 96 in this one-epoch measurement.

### 2. Size screen

The screen ran padded-bilinear 256, 384, 512, and 768 with seeds 17, 29, and
43. The equivalent historical 96 runs were reused. Promotion required all of:

- a positive mean paired equal-event macro-F1 difference versus 96;
- mean major-damage recall reduction no worse than 0.05;
- mean destroyed recall reduction no worse than 0.05.

| Input | Equal-event macro F1 | Paired Δ [95% CI] | Balanced accuracy | Major recall | Destroyed recall | Ordinal MAE |
|---:|---:|---:|---:|---:|---:|---:|
| **96** | **0.4004 ± 0.0325** | — | **0.4615** | **0.5381** | 0.3268 | **0.6784** |
| 256 | 0.3746 ± 0.0316 | −0.0258 [−0.1800, +0.1285] | 0.4346 | 0.4429 | 0.2145 | 0.6959 |
| 384 | 0.3710 ± 0.0422 | −0.0294 [−0.1790, +0.1202] | 0.4162 | 0.3794 | 0.2886 | 0.7628 |
| 512 | 0.3559 ± 0.0375 | −0.0445 [−0.2041, +0.1150] | 0.4102 | 0.4048 | 0.2466 | 0.7922 |
| 768 | 0.3771 ± 0.0113 | −0.0233 [−0.1183, +0.0717] | 0.4235 | 0.4111 | **0.3948** | 0.7684 |

No larger input improved the mean primary metric. In addition, every larger
input reduced major-damage recall by more than the allowed five points:

- 256: −0.0952;
- 384: −0.1587;
- 512: −0.1333;
- 768: −0.1270.

Balanced accuracy was lower and ordinal MAE was worse for every larger input.
The 768 input improved destroyed recall and Ida macro F1, but it simultaneously
reduced Ian macro F1 from 0.4032 to 0.3139 and failed both the primary-metric
and major-recall conditions.

### 3. Conditional finalist controls

No candidate was promoted. Therefore, the preregistered area-downsampling,
direct-square-stretch, and five-seed finalist stages did not open and were not
run. This is the planned early-stop result, not missing work. It avoids a
training grid that cannot change the size-screen decision. It also means this
experiment does not claim that every untested interpolation or aspect-ratio
treatment is intrinsically inferior.

## Independent final validation

The finalizer recomputed all 15 runs directly from their per-building
predictions:

| Validation check | Result |
|---|---:|
| Raw runs | 15 / 15 |
| Predictions | 4,965 |
| Metric values independently recomputed | 1,035 |
| Maximum absolute metric difference | 3.75×10⁻⁸ |
| Allowed numeric tolerance | 1×10⁻⁷ |
| Probability and argmax checks | Pass |
| Overall and per-event confusion matrices | Pass |
| Paired initialization and aggregation | Pass |
| Leakage and prohibited-data access | Pass |

All runs used the same 331 evaluation identities and labels. The raw
probabilities were finite, bounded, normalized, and consistent with the stored
predicted class. The aggregate tables, event tables, paired differences, and
the `STOP_AND_RETAIN_96` rule were reproduced. No internal-test row,
official-Test source, or final event was accessed.

## Final decision

**`KEEP` 96 × 96.** Preserve aspect ratio, center the resized RGB crop on a
symmetric black square canvas, use bilinear RGB interpolation, and use
nearest-neighbor interpolation for alpha or categorical masks. Reject 256,
384, 512, and 768 as replacements under this fixed reference comparison. No
further UAV-P06 training is required.

The decision is ready for internal scientific use. Its scope remains limited
to TRAIN-30%, three paired screen seeds, four development orthomosaics from Ian
and Ida, and the frozen small scratch CNN. The reference classifier is a
controlled preprocessing probe, not the final architecture, and the untouched
event remains reserved for final evaluation.

## Reproducibility and evidence

- Experiment runner and finalizer:
  [`run_uav_p06_input_resolution_experiment.py`](../../scripts/run_uav_p06_input_resolution_experiment.py)
- Automated checks:
  [`test_uav_p06_input_resolution_experiment.py`](../../tests/test_uav_p06_input_resolution_experiment.py)
- Final decision bundle:
  [`summary.json`](../../reports/preprocessing/uav_p06_input_resolution/summary.json)
- Independent validation:
  [`final_validation.json`](../../reports/preprocessing/uav_p06_input_resolution/final_validation.json)
- Complete tabular metrics:
  [`size_screen_variant_comparison.csv`](../../reports/preprocessing/uav_p06_input_resolution/size_screen_variant_comparison.csv)
- Paired differences:
  [`size_screen_paired_differences.csv`](../../reports/preprocessing/uav_p06_input_resolution/size_screen_paired_differences.csv)
- Per-event metrics:
  [`size_screen_event_comparison.csv`](../../reports/preprocessing/uav_p06_input_resolution/size_screen_event_comparison.csv)
- Audit summary:
  [`audit_summary.json`](../../reports/preprocessing/uav_p06_input_resolution/audit_summary.json)
- Geometry summary:
  [`geometry_summary.csv`](../../reports/preprocessing/uav_p06_input_resolution/geometry_summary.csv)
- Historical-baseline equivalence:
  [`baseline_equivalence.json`](../../reports/preprocessing/uav_p06_input_resolution/baseline_equivalence.json)
- [Confusion counts from the resolution screen](../../reports/preprocessing/uav_p06_input_resolution/size_screen_confusion_matrices.csv)

The source-image comparison remains local at
`outputs/local_context/uav_p06_input_resolution/UAV-P06_visual-comparison.png`
and must not be staged, committed, pushed, or published. The program writes
completed runs atomically, stores large rendered arrays only in
`/private/tmp`, and writes no source imagery, generated crop dataset, or model
checkpoint to the repository.
