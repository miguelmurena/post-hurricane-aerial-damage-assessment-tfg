# UAV-A01: flips and rotations

## Current status

**`COMPLETE — REJECT flips and rotations; retain no geometric augmentation.`**

No tested geometric augmentation produced a positive mean macro-F1 difference
against the unchanged training pipeline. Continuous rotations were rejected
before classifier training because they clipped building evidence in the
current 0% crop.

## Scientific question

An overhead building keeps the same damage label when its image is reflected or
rotated. Geometric augmentation could therefore reduce memorization of street
grids, flight orientation, or the small number of severe-damage examples.

That general argument is not sufficient to retain augmentation. UAV-A01 tests
whether the current dataset and reference classifier gain a stable
cross-orthomosaic classification benefit without harming `major damage` or
`destroyed` recall.

## Approved protocol exception

Miguel approved the following exception on 2026-08-02:

- use only the fixed TRAIN-30% subset;
- do not run TRAIN-10% or TRAIN-20%;
- preserve scientific quality with paired initialization, a three-seed screen,
  five-seed confirmation for at most one finalist, the fixed cross-orthomosaic
  evaluation set, per-event metrics, severe-class guardrails, and staged stops.

This saved the 10% and 20% grids but removes evidence about whether the
augmentation effect changes with training-set size.

## Literature boundary

Fan (2026) reports that data augmentation can reduce overfitting in high-
resolution UAV land-use classification. Its final configuration combines
rotation up to 40 degrees with width/height shifts, shear, zoom, batch
normalization, and dropout. It does not isolate flips or rotation and does not
study post-hurricane building-damage labels. It motivates testing UAV-A01 but
cannot determine the pipeline decision.

## Frozen data and model boundary

UAV-A01 reuses the validated UAV-P04/P05/P06 boundary:

| Role | Buildings | Orthomosaics | Events |
|---|---:|---:|---|
| Fixed TRAIN-30% | 207 | 2 | Ian and Ida |
| Fixed development evaluation | 331 | 2 different orthomosaics | Ian and Ida |

TRAIN-30% contains 77 `no damage`, 72 `minor damage`, 38 `major damage`, and
20 `destroyed` buildings. Evaluation contains 125, 91, 50, and 65 buildings,
respectively.

The reused leakage audit has zero overlap in sample ID, building ID,
orthomosaic/flight/sequence surrogate, exact-duplicate group, and pHash≤6
perceptual-duplicate group. All sources are from the official CRASAR `Train`
partition. No legacy internal-test row, official-Test source, or reserved final
event was read.

The following remain fixed:

- UAV-P01 alpha validity and black fill;
- UAV-P04 original 0% building bounding box;
- UAV-P05 original polygon, without correction or added buffer;
- UAV-P06 96×96 padded-bilinear input with preserved aspect ratio and
  symmetric black padding;
- `SmallDamageCNN`, class-weighted cross-entropy, AdamW, 25 epochs, batch size
  16, no scheduler, and final-epoch evaluation;
- normalization `uint8 / 127.5 - 1.0`, pending UAV-P08.

The five historical no-augmentation runs were eligible for reuse because the
renderer produced the same byte-level input digest and every training setting
matched. The three screen seeds were 17, 29, and 43. Seeds 59 and 71 were
reserved for a finalist, but no candidate reached that gate.

## Dataset-specific orientation audit

Building-polygon principal-axis orientation was measured on TRAIN-30% only.
Using twelve 15-degree bins, the full training set had normalized orientation
entropy 0.9186 and the most populated bin contained 37/207 buildings (17.87%).
This does not show a strong global orientation concentration requiring a
correction.

The `destroyed` class had lower normalized entropy (0.7491), but it contains
only 20 samples. That small-sample observation is not sufficient to retain an
augmentation that fails the controlled classifier comparison.

## Exact-transform schedule

Augmentation was generated in memory after the deterministic 96×96 rendering
and before normalization. Only TRAIN was transformed. Evaluation stayed
unchanged.

| Variant | Sampling rule | Observed changed appearances |
|---|---|---:|
| None | Always identity | 0.00% |
| Horizontal flip | Identity or horizontal reflection, equally likely | 49.80% |
| Horizontal + vertical flips | Four equally likely reflection states | 74.90% |
| Flips + right-angle rotations | Eight equally likely square symmetries | 87.68% |

The augmentation decision for each building and epoch is reproducible from a
separate hash of variant, seed, epoch, and sample ID. It does not consume the
random stream used for model initialization or minibatch ordering. Paired runs
therefore share the same starting weights and sample order.

Exact transforms reorder pixels without interpolation, resizing, or added
fill.

## Continuous-rotation geometric gate

Continuous rotations require bilinear interpolation and black fill on a fixed
96×96 canvas. Because UAV-P04 selected the 0% building bounding box, rotation
can move part of the target outside the canvas.

Before classifier training, each candidate was required to retain at least 99%
of building-mask pixels for at least 95% of TRAIN-30% buildings at the fixed
audit angles.

| Candidate | Buildings passing | Pass rate | Minimum retention | Destroyed-class pass rate | Decision |
|---|---:|---:|---:|---:|---|
| ±15° | 149 / 207 | 71.98% | 93.21% | 70.00% | `REJECT` before training |
| ±40° | 134 / 207 | 64.73% | 86.57% | 50.00% | `REJECT` before training |

Both variants failed far below the 95% population requirement. The local
visual comparison also shows black corner artifacts and target clipping.
Training these variants would confound rotation with missing building evidence,
so the preregistered stop saved six classifier runs.

The source-image comparison remains local at:

```text
outputs/local_context/uav_a01_geometric_augmentation/UAV-A01_visual-comparison.png
```

It must not be staged, committed, pushed, or published.

## TRAIN-30% classifier screen

All values are three-seed means. The primary metric gives Ian and Ida equal
weight. Confidence intervals are paired against no augmentation.

| Variant | Equal-event macro F1 | Paired difference [95% CI] | Balanced accuracy | Major recall | Destroyed recall | Ordinal MAE | Seed wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| **None** | **0.4004** | Reference | **0.4615** | **0.5381** | 0.3268 | **0.6784** | — |
| Horizontal flip | 0.3827 | −0.0176 [−0.1455, +0.1102] | 0.4505 | 0.4841 | 0.2579 | 0.6875 | 1 / 3 |
| Horizontal + vertical flips | 0.3870 | −0.0134 [−0.0872, +0.0604] | 0.4465 | 0.4540 | 0.3041 | 0.6992 | 2 / 3 |
| Flips + right-angle rotations | 0.3850 | −0.0154 [−0.1918, +0.1611] | 0.4468 | 0.3206 | **0.3873** | 0.7082 | 1 / 3 |

No added variant had a positive mean macro-F1 difference. Every confidence
interval included zero. Horizontal flip and H/V flips reduced mean
major-damage recall by 5.40 and 8.41 percentage points, respectively. The full
eight-symmetry variant reduced it by 21.75 points and lost on major recall in
all three paired seeds.

The eight-symmetry variant improved destroyed recall by 6.04 points, but that
isolated gain did not compensate for lower macro F1, lower balanced accuracy,
worse ordinal MAE, and the major-damage regression.

### Results by event

| Variant | Ian macro F1 | Ida macro F1 |
|---|---:|---:|
| **None** | **0.4032** | **0.3975** |
| Horizontal flip | 0.3889 | 0.3766 |
| Horizontal + vertical flips | 0.3860 | 0.3880 |
| Flips + right-angle rotations | 0.3743 | 0.3957 |

No augmentation variant beat the unchanged baseline in either event mean.

## Independent validation

Final validation independently recalculated 264 metric values from 3,972 raw
per-building predictions across 12 runs. The maximum absolute difference was
2.19×10⁻⁸ with a 1×10⁻⁷ tolerance. Probability normalization,
argmax predictions, paired initialization, fixed counts, leakage controls, and
the prohibited-data boundary all passed.

## Final decision

**`REJECT` UAV-A01 geometric augmentation.** Retain no flips or rotations in
the current UAV pipeline. The exact variants did not improve mean equal-event
macro F1 and produced important severe-class regressions. Continuous rotations
introduced unacceptable target clipping and artificial fill before model
training.

The result is specific to TRAIN-30%, four development orthomosaics from two
events, and the frozen scratch CNN. It does not prove that every future model
or a future crop with additional rotation-safe context would rank geometric
augmentation identically. Reopening this decision would require a new,
explicit hypothesis and a transform that does not confound rotation with crop
loss.

## Reproducibility and evidence

- Runner: [`run_uav_a01_geometric_augmentation_experiment.py`](../../scripts/run_uav_a01_geometric_augmentation_experiment.py)
- Automated checks: [`test_uav_a01_geometric_augmentation_experiment.py`](../../tests/test_uav_a01_geometric_augmentation_experiment.py)
- Final summary: [`summary.json`](../../reports/preprocessing/uav_a01_geometric_augmentation/summary.json)
- Independent validation: [`final_validation.json`](../../reports/preprocessing/uav_a01_geometric_augmentation/final_validation.json)
- Orientation audit: [`orientation_audit.csv`](../../reports/preprocessing/uav_a01_geometric_augmentation/orientation_audit.csv)
- [Aggregate geometry audit](../../reports/preprocessing/uav_a01_geometric_augmentation/audit_summary.json)
- Screen comparison: [`screen_variant_comparison.csv`](../../reports/preprocessing/uav_a01_geometric_augmentation/screen_variant_comparison.csv)
- Paired differences: [`screen_paired_differences.csv`](../../reports/preprocessing/uav_a01_geometric_augmentation/screen_paired_differences.csv)
- Per-event comparison: [`screen_exact_event_comparison.csv`](../../reports/preprocessing/uav_a01_geometric_augmentation/screen_exact_event_comparison.csv)
- [Confusion counts by run and event](../../reports/preprocessing/uav_a01_geometric_augmentation/run_confusion_matrices.json)

Raw predictions remain under the ignored `raw_runs/` directory. No GeoTIFF,
source annotation, crop collection, model weight, checkpoint, credential, or
source-image figure is stored in version control.
