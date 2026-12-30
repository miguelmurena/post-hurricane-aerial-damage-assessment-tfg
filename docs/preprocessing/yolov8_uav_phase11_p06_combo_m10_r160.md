# Y8-UAV-COMBO-M10-R160 scientific result and owner closure

## Controlled question

This phase-11 row tests whether adding a 10% context margin to the provisional
160 px UAV input improves building-level damage assessment. Its direct control
is `Y8-UAV-R160`: the dataset population, TRAIN/VALIDATION roles, initial
weights, 160 px canvas, optimizer, training schedule, alpha-validity policy and
evaluation are identical. The only direct treatment change is the source crop,
which expands the released building polygon by 10% on every side before
aspect-preserving resize and symmetric black padding.

Dataset-specific hypothesis: at 96 px, the 10% margin may have lost fine
building detail while adding useful context. A 160 px canvas could restore that
detail and preserve the context benefit. The registered risk was a trade-off
between source-balanced performance, minority classes, building coverage and
severe-damage safety.

The paired 2x2 diagnostic uses the existing `Y8-UAV-B00`, `Y8-UAV-M10` and
`Y8-UAV-R160` results:

`(M10-R160 - R160) - (M10-96 - B00-96)`.

This interaction has no post-hoc acceptance threshold. The formal candidate
decision is the preregistered paired three-seed comparison against R160.

## Frozen evidence and visual gate

- Population: 3,242 buildings, with 2,270 TRAIN and 972 VALIDATION cases from
  five known UAV sources.
- Dataset SHA-256: `7f26f389d3d0720bf9b1fa46d479bb28494a775ba738fcba32073b6cad7cd9c9`.
- Materialized-manifest SHA-256:
  `d804e0617d3198d228f8347b44cb4da2dada7a998f162659c0e48eb15cc60599`.
- Effective assignment SHA-256:
  `4cfd281a29b63c79a8ba36254f20557c78e51580c4084f9337b21b2c689080ed`.
- Exact 972-target SHA-256:
  `9c183e175370a2e8169f91261c37e934be9cb38a15469c3fda3c9ad4e2bc9c39`.
- Static and real-loader audits passed before training. All 3,242 rows had a
  larger source crop and a smaller building fraction in the canvas than the
  control geometry; class labels and split roles were unchanged.
- The frozen same-20-building visual sheet confirms the intended context and
  scale change across all four damage classes and five sources. It compares
  B00-96 with the combined treatment to make both changed factors visible;
  therefore it is a treatment-integrity visual, not the single-variable R160
  effect estimate. The formal effect estimate below uses R160 only.
- Rejected preprocessing was absent and random augmentation was zero in both
  TRAIN and VALIDATION.

Visual artifact:
`outputs/local_context/yolov8_uav_phase11_p06_combo_m10_r160/visual_comparison.png`.

## Execution

Miguel clarified on 2026-08-20 that the experiment had not run on the other
Mac and explicitly requested running the already authorized row on the current
Apple M2. This changed only the execution location; no scientific setting,
dataset, seed or decision rule changed.

The one timing epoch took 92.4965 seconds including validation and checkpoint
writing, with 125.0077 seconds total wall time. The 30-epoch projection was
46.24825 minutes, below the frozen 240-minute hard stop, so the already
authorized scientific sequence continued.

All three paired seeds completed:

| Seed | Training wall time | Selected epoch | Confidence | Epochs/checkpoints | Checkpoint-threshold pairs |
|---:|---:|---:|---:|---:|---:|
| 17 | 47.13 min | 27 | 0.60 | 30/30 | 570 |
| 29 | 48.48 min | 28 | 0.75 | 30/30 | 570 |
| 43 | 48.74 min | 16 | 0.50 | 30/30 | 570 |

The frozen rule selected each checkpoint and threshold. Ultralytics `best.pt`
was not used as an authoritative selector.

## Three-seed direct result versus R160

Formal decision: **`NEEDS FULL DATA — INCONCLUSIVE`**. The mean equal-source
macro-F1 delta is -0.00722, inside the frozen B00 variability boundary of
±0.01943. The candidate wins only one of three paired seeds. Three of five
sources are nonnegative in the mean, but Kennedy and Ft Myers decline,
especially Ft Myers (-0.03832). The strong-improvement and large-deterioration
rules both fail, so the result is neither a stable improvement nor a formal
large deterioration.

| Metric, three-seed mean | M10-R160 | R160 | Delta |
|---|---:|---:|---:|
| Equal-source macro F1 | 0.54487 | 0.55209 | -0.00722 |
| Pooled macro F1 | 0.65357 | 0.64871 | +0.00487 |
| Pooled weighted F1 | 0.66112 | 0.66187 | -0.00075 |
| Balanced accuracy | 0.65700 | 0.64873 | +0.00827 |
| Major + destroyed recall | 0.66520 | 0.65205 | +0.01316 |
| Dangerous false negatives | 76.33 | 79.33 | -3.00 |
| Building coverage | 0.96879 | 0.97085 | -0.00206 |
| Missed-building rate | 0.03121 | 0.02915 | +0.00206 |
| Ignore-aware Dice | 0.90379 | 0.90464 | -0.00085 |
| Foreground mean IoU | 0.85063 | 0.85091 | -0.00028 |
| Ignore-aware mask mAP50-95 | 0.44168 | 0.44407 | -0.00239 |

Mean source-level equal-source macro-F1 deltas are:

- Kennedy: -0.02341.
- San Carlos: +0.02173.
- Ft Myers: -0.03832.
- Ida source: +0.00189.
- Idalia source: +0.00201.

## Minority-class review

The margin produces a small mean recall gain for all three damage classes,
but does not produce a stable source-balanced gain. Mean class metrics and
deltas versus R160 are:

| Class | Precision | Recall | F1 | Precision delta | Recall delta | F1 delta |
|---|---:|---:|---:|---:|---:|---:|
| No damage | 0.76708 | 0.74139 | 0.75268 | +0.02181 | -0.04176 | -0.01086 |
| Minor damage | 0.51095 | 0.58016 | 0.54045 | -0.01325 | +0.03345 | +0.00614 |
| Major damage | 0.56947 | 0.48792 | 0.52167 | -0.01864 | +0.02657 | +0.00535 |
| Destroyed | 0.78198 | 0.81852 | 0.79949 | +0.02291 | +0.01481 | +0.01883 |

The candidate reduces dangerous false negatives by three on average and
improves combined major-plus-destroyed recall by 0.01316. These are favorable
safety signals, but their seed-level effect is not stable: dangerous false
negatives change by -12, +12 and -9 versus R160 for seeds 17, 29 and 43.

## Event and calibration diagnostics

All imagery in this row is UAV imagery. Mean within-development results by
known event are:

| Event | Macro F1 | Building coverage | Major + destroyed recall | Mask mAP50-95 |
|---|---:|---:|---:|---:|
| Hurricane Ian | 0.62628 | 0.97131 | 0.63415 | 0.42311 |
| Hurricane Ida | 0.64186 | 0.92557 | 0.81548 | 0.46474 |
| Hurricane Idalia | 0.34641 | 0.98450 | 0.25000 | 0.28283 |

Idalia remains especially unstable because its frozen split has one destroyed
validation building and no destroyed training building.

Calibration is diagnostic only: it measures detection confidence against a
class-correct ignore-aware mask match, not four-class probability calibration.
Across seeds, mean Brier score is 0.27999 and mean expected calibration error
is 0.25875.

## Margin-by-resolution interaction

The mean 2x2 interaction is -0.01941 for equal-source macro F1. This suggests
that increasing the canvas to 160 px did not strengthen the margin effect on
the primary source-balanced metric. The interaction is unstable across seeds
(-0.05444, -0.03408 and +0.03028) and has no registered decision boundary.

The interaction improves combined severe recall by +0.02485 and reduces
dangerous false negatives by 5.67 on average, but reduces building coverage by
0.01475, Dice by 0.01065 and foreground mean IoU by 0.00787. It is therefore a
diagnostic trade-off, not evidence for selecting the combined treatment.

## Leakage and limitations

- Every per-seed scientific check passed: 30 epochs, 30 checkpoints, all 570
  evaluations, exact frozen targets, expected CPU/AMP-off environment, zero
  augmentation and the fixed UAV-P01 alpha adapter.
- Hurricane Laura remained sealed with zero references and zero source reads.
- Validation is within five known sources. Different buildings from the same
  orthomosaic deliberately occur across TRAIN and VALIDATION, so this does not
  demonstrate unseen-source or unseen-hurricane generalization.
- That frozen phase-11 design conflicts with the repository's current strict
  leakage rule requiring each orthomosaic or source image to remain entirely
  within one split. This run introduced no new overlap and remains comparable
  to its paired R160 control, but its absolute validation evidence is
  optimistic. Miguel resolved the conflict on 2026-08-22 by explicitly
  retaining the exact frozen within-source split and rejecting a rebuild. This
  owner decision preserves paired comparability but does not broaden the
  generalization claim.
- Centered one-building crops do not demonstrate free detection on a complete
  orthomosaic.
- Checkpoint and threshold selection use development validation, so selected
  metrics are optimistic and are not a final unbiased estimate.
- Three seeds cannot produce `KEEP`; a five-seed phase-12 confirmation is a
  separate decision and is not justified automatically by this inconclusive
  primary result.

## Owner closure and next gate

Miguel reviewed and closed this row on 2026-08-21. The formal scientific
result remains **`NEEDS FULL DATA — INCONCLUSIVE`**, and the pipeline decision
is **do not select the 10% margin at 160 px; retain zero-margin R160**. Seeds 59
and 71, five-seed confirmation and repeats are not authorized. The small
severe-class gains do not compensate for the lack of stable equal-source
improvement, the 1/3 paired-seed record and the negative, unstable interaction
on the primary metric.

No new candidate, external action or Hurricane Laura access is authorized.
The split-protocol conflict documented above was closed by Miguel on
2026-08-22: retain 2,270 TRAIN / 972 VALIDATION and do not rebuild or remap the
roles. Any later candidate still requires its own separate authorization.
