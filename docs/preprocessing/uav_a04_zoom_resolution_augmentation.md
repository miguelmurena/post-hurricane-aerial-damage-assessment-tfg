# UAV-A04: train-only zoom and resolution-degradation augmentation

## Current status

**`COMPLETE — REJECT zoom and resolution-degradation augmentation.`**

Retain no UAV-A04 augmentation in the current UAV pipeline. The clean
training input remains the frozen 96x96 padded-bilinear rendering selected by
UAV-P06.

## Scientific question

The fixed UAV classifier always receives a 96x96 building image, but native
crop dimensions and source ground sampling distance vary. A model may become
sensitive to apparent building scale or to the amount of fine roof detail
available.

UAV-A04 tested whether centered train-only zoom or realistic train-only
resolution degradation improved cross-orthomosaic damage classification. The
main risks were that zoom-in could remove label-bearing building evidence and
that degradation could erase subtle minority-class damage cues.

This experiment did not reopen independent crop translation, which UAV-A03
rejected. It also did not test deterministic physical-GSD normalization,
larger model inputs, or multi-scale inference; those remain separate UAV-P07
or UAV-P06 questions.

## Approved protocol exception

Miguel approved the following exception on 2026-08-03:

- use only the fixed TRAIN-30% subset;
- do not repeat TRAIN-10% or TRAIN-20%;
- preserve paired initialization and the fixed cross-orthomosaic evaluation;
- audit geometry and source resolution before training;
- screen with seeds 17, 29, and 43;
- extend at most one finalist with seeds 59 and 71;
- stop when the all-five-seed `KEEP` rule becomes unreachable.

This saves computation but removes evidence about how the augmentation effect
changes with training-set size.

## Frozen comparison boundary

UAV-A04 reused the validated UAV-P04/P05/P06/A01/A02/A03 boundary:

| Role | Buildings | Orthomosaics | Events |
|---|---:|---:|---|
| TRAIN-30% | 207 | 2 | Ian and Ida |
| Fixed development evaluation | 331 | 2 different sources | Ian and Ida |

The manifest has zero prohibited overlap in sample ID, building ID,
orthomosaic/flight/sequence surrogate, exact-duplicate group, and pHash<=6
perceptual-duplicate group. All four sources belong to the official CRASAR
`Train` partition.

The following remained fixed:

- UAV-P01 alpha validity, black invalid-pixel fill, and >50% polygon-invalid
  rejection rule;
- UAV-P04 original 0% bounding box with preserved aspect ratio and symmetric
  black square padding;
- UAV-P05 original released polygon, without correction or added buffer;
- UAV-P06 96x96 padded-bilinear input;
- no UAV-A01 flips or rotations;
- no UAV-A02 photometric augmentation;
- no UAV-A03 independent translation;
- `SmallDamageCNN`, class-weighted cross-entropy, AdamW, 25 epochs, batch size
  16, no scheduler, and final-epoch evaluation;
- normalization `uint8 / 127.5 - 1.0`, pending UAV-P08.

The internal test, official-Test sources, and reserved final event were not
read.

## Registered transforms

A zoom factor of 1.0 leaves the source window unchanged. Values above 1.0
reduce the centered source window and make the building appear larger. Values
below 1.0 expand the centered source window and use real neighboring source
pixels. No independent horizontal or vertical shift is added.

The preregistered variants were:

- none;
- centered zoom 0.95–1.05;
- centered zoom 0.90–1.10;
- centered zoom 0.80–1.20;
- realistic downsample–upsample degradation;
- best zoom plus degradation, conditional on both components passing the
  screen.

Random draws are deterministic from seed, epoch, and sample ID. Nested zoom
ranges share the same underlying draws. Alpha-invalid and out-of-bounds pixels
remain black.

## TRAIN-only source-resolution audit

The two training orthomosaics use projected UTM coordinates and square pixels:

| TRAIN orthomosaic | GSD |
|---|---:|
| `20210901-Cocodrie-1.geo.tif` | 3.0678 cm/pixel |
| `1001-San-Carlos-Island.geo.tif` | 4.0924 cm/pixel |

The best-to-worst ratio is 0.7496. Before classifier results, this froze one
degradation range: randomly reduce rendered content by a factor of 0.75–1.00,
with a minimum 96-pixel long side of 72 pixels, then restore it using bilinear
interpolation. Validity uses nearest-neighbor interpolation and invalid or
padded pixels are restored to black.

No second degradation intensity was introduced.

## Zoom geometry gate

Every fixed TRAIN-30% polygon was audited at both extremes of each zoom range.
A range could train only when:

- at least 95% of all buildings retained at least 90% of their polygon;
- at least 90% of both `major damage` and `destroyed` met that threshold;
- no building retained less than 80%;
- invalid and padding pixels remained black.

| Zoom range | >=90% retained | Major pass | Destroyed pass | Minimum retention | Gate |
|---|---:|---:|---:|---:|---|
| 0.95–1.05 | 207/207 (100.00%) | 38/38 (100.00%) | 20/20 (100.00%) | 91.97% | `PASS` |
| 0.90–1.10 | 178/207 (85.99%) | 33/38 (86.84%) | 19/20 (95.00%) | 83.74% | `REJECT BEFORE TRAINING` |
| 0.80–1.20 | 121/207 (58.45%) | 20/38 (52.63%) | 8/20 (40.00%) | 70.36% | `REJECT BEFORE TRAINING` |

The 10% range failed the population and major-damage requirements. The 20%
range failed every retention requirement and was particularly unsafe for the
destroyed class. Neither range was trained.

The source-image comparison uses the same eight TRAIN-30% buildings across
all variants. It remains local and ignored at:

```text
outputs/local_context/uav_a04_zoom_resolution_augmentation/UAV-A04_visual-comparison.png
```

## Three-seed classifier screen

The historical no-augmentation runs were reused only after byte-level input
and full configuration equivalence passed. Six new classifier runs were made:
three for safe 5% zoom and three for resolution degradation.

The primary metric is the equal-weight mean of Ian and Ida four-class macro
F1.

| Variant | Macro F1 | Paired delta [95% CI] | Seed wins | Balanced acc. | Major recall | Destroyed recall | Small-building macro F1 | Ordinal MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | 0.4004 | Reference | — | 0.4615 | 0.5381 | **0.3268** | **0.1167** | 0.6784 |
| Zoom 0.95–1.05 | **0.4071** | +0.0067 [−0.0151, +0.0286] | 2/3 | **0.4779** | **0.6365** | 0.3148 | 0.1056 | **0.6434** |
| Resolution 0.75–1.00 | 0.3960 | −0.0044 [−0.0353, +0.0266] | 1/3 | 0.4559 | 0.5889 | **0.3685** | **0.1167** | 0.6799 |

Resolution degradation failed the screen because its primary mean difference
was negative and it won only one paired seed. Although it increased destroyed
recall, it reduced overall macro F1, balanced accuracy, weighted F1, and minor-
damage F1.

The safe zoom passed the permissive three-seed screen: it had a positive mean,
won two seeds, and respected both severe-recall guardrails. Its mean gain was
small and uncertain, however, and small-building macro F1 fell by 0.0111.

### Event transfer

| Variant | Ian macro F1 | Ida macro F1 |
|---|---:|---:|
| None | 0.4032 | **0.3975** |
| Zoom 0.95–1.05 | **0.4178** | 0.3964 |
| Resolution 0.75–1.00 | 0.4112 | 0.3809 |

Zoom improved Ian by 0.0146 but reduced Ida by 0.0011. Resolution improved Ian
by 0.0079 but reduced Ida by 0.0167. Neither treatment demonstrated a stable
cross-event improvement.

### Severe-class tradeoff

The safe zoom increased mean major-damage recall by 0.0984 and won that metric
in all three seeds. Destroyed recall fell by 0.0121 and lost in two of three
seeds. The change therefore shifted predictions toward `major damage` rather
than providing a uniformly safer severe-damage improvement.

## Preregistered staged stop

The final `KEEP` rule required a finalist to win all five paired seeds. Safe
zoom had already lost one screen seed. Seeds 59 and 71 cannot remove an
existing loss, so five of five wins were mathematically unreachable.

The extension was stopped as non-decisive. The combined candidate was not
opened because resolution degradation failed its individual screen. This
saved two finalist-extension runs and three combined runs without weakening
the registered decision.

## Independent validation

Final validation independently recalculated the metrics from all stored
per-building probabilities:

| Validation check | Result |
|---|---:|
| Raw payloads validated | 9/9 |
| Predictions recomputed | 2,979 |
| Metric values recomputed | 198 |
| Maximum absolute difference | 2.88e-8 |
| Allowed tolerance | 1e-7 |
| Paired initialization | Pass |
| Leakage and prohibited-data boundary | Pass |
| Invalid/padding pixels remain black | Pass |

## Final decision

**`REJECT` UAV-A04 zoom and resolution-degradation augmentation. Retain none.**

The 10% and 20% zoom ranges were geometrically unsafe. Realistic resolution
degradation did not improve the primary metric. Safe 5% zoom produced a small
mean gain but the interval crossed zero, the effect reversed by event, it lost
one paired seed, slightly reduced destroyed and small-building performance,
and could not satisfy the preregistered all-five-seed rule. The added
complexity is therefore not justified.

## Limitations

- The approved protocol used TRAIN-30% only, so there is no TRAIN-10%/20%
  learning-curve evidence.
- The fixed development boundary contains four orthomosaics from Ian and Ida,
  not the untouched final event.
- The fixed evaluation sources occupy a narrow GSD range, so GSD results are
  source-level diagnostics rather than a broad operational stress test.
- `SmallDamageCNN` is a controlled augmentation probe, not the final model.
- Polygon retention uses the released annotation, which is not a perfect
  visible-building mask.
- This result does not decide deterministic physical-GSD normalization in
  UAV-P07.

## Evidence

- `scripts/run_uav_a04_zoom_resolution_augmentation_experiment.py`
- `tests/test_uav_a04_zoom_resolution_augmentation_experiment.py`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/summary.json`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/final_validation.json`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/audit_summary.json`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/zoom_geometry_audit.csv`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/train_source_resolution.csv`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/screen_variant_comparison.csv`
- `reports/preprocessing/uav_a04_zoom_resolution_augmentation/screen_paired_differences.csv`
- `docs/assets/uav-preprocessing/UAV-A04_metric-comparison.png`
- `docs/assets/uav-preprocessing/UAV-A04_confusion-matrix.png`

No GeoTIFF, source crop collection, generated dataset, model weight,
checkpoint, credential, internal-test artifact, official-Test artifact, or
reserved-event artifact was added to version control.
