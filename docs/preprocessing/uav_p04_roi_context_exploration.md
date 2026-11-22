# UAV-P04 initial building-ROI margin experiment

> **Historical evidence, superseded for final selection.** This document
> records the original two-orthomosaic search. The focused confirmation on two
> additional development orthomosaics is reported in
> [`uav_p04_professor_summary.md`](uav_p04_professor_summary.md) and selects the
> current 0% bounding box as `KEEP` because neither masking nor +12.5%
> demonstrated a reliable improvement.

## Historical decision before the focused confirmation

**Registry ID:** UAV-P04  
**Date:** 2026-07-31  
**Decision:** `NEEDS FULL DATA`  
**Empirical conclusion:** no stable winner with the current two orthomosaics  
**TRAIN-30% recommendation under the declared rules:** current 0% bounding box

The recommendation is not `KEEP`. The raw TRAIN-30% macro-F1 leader was
+12.5%, but its advantage over 0% was small, statistically indistinguishable,
and accompanied by a 9.33-point reduction in `major damage` recall. The
predeclared minority-recall guardrail allowed at most a 5-point reduction, so
+12.5% was not eligible for selection. The current 0% bounding box is the
smaller eligible choice among the tested percentages.

This is the best result among the discrete variants tested, not a continuous
mathematical optimum. It must not freeze the pipeline because the winner
changed across events, seeds, and TRAIN sizes.

## What changed from the descriptive exploration

The earlier UAV-P04 audit selected +10% provisionally using only crop
composition. That evidence remains useful for understanding building scale,
context, alpha invalidity, and padding, but it is superseded for selection by
this classifier experiment.

This experiment trained a real damage classifier end to end and ran inference
on an orthomosaic that was absent from training. Geometry was retained only as
a secondary diagnostic. No global auto-contrast or median filtering was used.

## Data boundary and leakage-safe folds

Only the two approved local UAV GeoTIFF/annotation pairs were used:

- Hurricane Ian: `1001-San-Carlos-Island.geo.tif`;
- Hurricane Ida: `20210901-Cocodrie-1.geo.tif`.

The bidirectional leave-one-orthomosaic-out folds were:

| Direction | TRAIN 10% | TRAIN 20% | TRAIN 30% | Fixed evaluation |
|---|---:|---:|---:|---:|
| Ian → Ida | 58 | 116 | 174 | 22 Ida VAL buildings |
| Ida → Ian | 11 | 22 | 33 | 116 Ian VAL buildings |

The TRAIN subsets are nested and preserve the historical IDs. Every ROI
variant uses exactly the same training and evaluation IDs within a comparable
direction, subset, and seed. The two event directions receive equal weight in
the combined score, so Ian's larger evaluation set cannot dominate.

The new manifest contains 345 active development rows: 207 TRAIN-30% rows and
138 VAL rows. The leakage audit found:

- zero overlapping sample IDs or building IDs between TRAIN and evaluation;
- zero overlapping orthomosaic groups;
- zero overlapping flight or sequence surrogate groups;
- zero exact duplicate crop pairs;
- zero perceptual duplicate candidates at pHash Hamming distance ≤ 6;
- minimum cross-event pHash distance 14;
- zero internal-test rows in the new manifest.

Native flight and sequence IDs are absent from the source annotations. The
orthomosaic is therefore used as a conservative surrogate for both. With one
orthomosaic per event, this keeps the whole available flight/source group on
one side of each fold.

### Internal-test boundary

The final clean execution read the new TRAIN/VAL-only manifest, not the legacy
mixed manifest. The annotation files are monolithic JSON arrays, so a custom
selector scanned their structure but decoded only the 345 requested TRAIN/VAL
objects. No internal-test object was decoded or selected, and no internal-test
GeoTIFF window, prediction, metric, checkpoint, threshold, or model-selection
signal was read or used. The exact audit is: 0 test rows in the input
manifest, 0 test annotation objects decoded, 0 test annotation records
selected, and 0 test pixel reads. No final reserved event was accessed.

## ROI variants

The coarse search compared:

- masked building control;
- bounding box 0%;
- +5%, +10%, +15%, +20%, +25%, +35%, and +50%.

For a margin fraction `m`, `m × bounding-box width` was added to both left and
right and `m × bounding-box height` to both top and bottom, followed by raster
boundary clipping. The coarse TRAIN-30% numeric winner was +15%, so refinement
added +12.5% and +17.5%. Both refined variants were evaluated in all three
TRAIN subsets, both directions, and all five seeds.

Every rectangular crop preserved aspect ratio and used symmetric black square
padding. Alpha validity followed UAV-P01: `alpha > 0` is valid and invalid RGB
pixels are black-filled. The masked control uses the 0% box and makes all
pixels outside the building polygon black.

## Frozen classifier and training protocol

The same compact four-block convolutional network was trained from scratch for
every run. No compatible pretrained weights were available locally, and no
dependency or weight was downloaded. This makes the result specific to this
reference CNN; it is not evidence that every backbone will rank margins the
same way.

| Setting | Frozen value |
|---|---|
| Input | 96 × 96 RGB |
| Normalization | `uint8 / 127.5 - 1.0` |
| Augmentation | None |
| Architecture | 4 convolution blocks, GroupNorm, ReLU, pooling, dropout 0.20, 4-class head |
| Optimizer | AdamW |
| Learning rate / weight decay | 0.001 / 0.0001 |
| Loss | Class-weighted cross entropy |
| Class weights | `n / (4 × class count)` from each TRAIN subset |
| Epochs | 25 fixed |
| Batch size | 16 |
| Scheduler | None |
| Checkpoint policy | Final epoch; no early stopping |
| Initial seeds | 17, 29, 43 |
| Finalist seeds | 17, 29, 43, 59, 71 |
| Device | CPU, PyTorch 2.2.2, 4 threads |

The same seed recreates the same initialization and minibatch order for all ROI
variants. The audit confirmed one and only one initialization hash per seed.
No model weights or crops were saved in the repository.

## Execution coverage

The experiment completed 294 unique real training/evaluation runs:

- 162 coarse-search runs: 9 variants × 3 subsets × 2 directions × 3 seeds;
- 132 additional runs for finalist seed completion and both refined variants;
- 0 failed or skipped runs;
- 7,350 recorded epoch curves;
- 20,286 building-level predictions;
- 4,704 per-run confusion-matrix cells.

Wall-clock training and aggregation time was 2,513.5 seconds on CPU. Per-run
times are retained because local CPU load varied during execution.

## Primary result by TRAIN size

The table separates the largest raw macro-F1 mean from the variant that remains
eligible after the minority-recall guardrail and the smaller-margin tie rule.

| TRAIN size | Raw macro-F1 leader | Mean macro F1 | Guardrail issue | Selected under rules |
|---|---|---:|---|---|
| 10% | +50% | 0.2304 | `destroyed` recall −12.27 points vs 0% | Masked building |
| 20% | 0% | 0.2904 | None | 0% |
| 30% | +12.5% | 0.2582 | `major damage` recall −9.33 points vs 0% | 0% |

The raw leader changes from +50% to 0% to +12.5% as the TRAIN subset grows.
Even after applying the guardrail and tie rule, the 10% result selects the
masked control while 20% and 30% select 0%. This fails the required stability
check.

## TRAIN-30% finalist comparison

Metrics are means over five paired seeds after first averaging Ian→Ida and
Ida→Ian with equal weight. Confidence intervals are 95% t intervals across the
five seed-level equal-direction means.

| Variant | Macro F1 mean ± SD | 95% CI | Weighted F1 | Balanced accuracy | Major recall | Destroyed recall | Guardrail |
|---|---:|---:|---:|---:|---:|---:|---|
| +12.5% | 0.2582 ± 0.0191 | [0.2345, 0.2820] | 0.2303 | 0.3806 | 0.1673 | 0.5182 | Fail |
| Masked building | 0.2527 ± 0.0253 | [0.2213, 0.2841] | 0.2659 | 0.3621 | 0.1921 | 0.3500 | Fail |
| 0% | 0.2510 ± 0.0095 | [0.2391, 0.2628] | 0.2415 | 0.3767 | 0.2606 | 0.3773 | Pass |
| +15% | 0.2506 ± 0.0365 | [0.2053, 0.2959] | 0.2317 | 0.3685 | 0.1788 | 0.5091 | Fail |
| +10% | 0.2502 ± 0.0463 | [0.1928, 0.3077] | 0.2267 | 0.3745 | 0.1891 | 0.4864 | Fail |
| +5% | 0.2487 ± 0.0336 | [0.2070, 0.2904] | 0.2422 | 0.3643 | 0.1715 | 0.4455 | Fail |
| +17.5% | 0.2459 ± 0.0588 | [0.1730, 0.3189] | 0.2135 | 0.3735 | 0.2164 | 0.5318 | Pass |
| +50% | 0.1869 ± 0.0691 | [0.1012, 0.2727] | 0.2180 | 0.2766 | 0.2873 | 0.1227 | Fail |

The +12.5% macro-F1 difference versus 0% was +0.0072 with 95% CI
[-0.0281, +0.0425]. It is statistically indistinguishable from zero. Its
difference versus +10% was +0.0080 with CI [-0.0306, +0.0465]. The selected
0% versus +10% difference was +0.0007 with CI [-0.0657, +0.0672].

## Event and seed instability

| Variant | Ian → Ida macro F1 | Ida → Ian macro F1 | Equal-direction mean |
|---|---:|---:|---:|
| Masked building | 0.2620 | **0.2434** | 0.2527 |
| 0% | 0.2728 | 0.2292 | 0.2510 |
| +5% | 0.2540 | **0.2434** | 0.2487 |
| +10% | 0.2789 | 0.2216 | 0.2502 |
| +12.5% | 0.3205 | 0.1959 | **0.2582** |
| +15% | **0.3314** | 0.1698 | 0.2506 |
| +17.5% | 0.3274 | 0.1644 | 0.2459 |
| +50% | 0.2303 | 0.1435 | 0.1869 |

The event-specific leader changes from +15% for Ian→Ida to a tie between the
masked control and +5% for Ida→Ian. Seed-level TRAIN-30% leaders also differ:

| Seed | Leader |
|---:|---|
| 17 | +12.5% |
| 29 | Masked building |
| 43 | +17.5% |
| 59 | +10% |
| 71 | 0% |

No margin wins more than one of the five paired seeds.

## Per-class result for the TRAIN-30% recommendation

For 0%, equal-direction five-seed means were:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| No damage | 0.5524 | 0.6600 | 0.4780 |
| Minor damage | 0.4727 | 0.2091 | 0.2223 |
| Major damage | 0.1068 | 0.2606 | 0.1292 |
| Destroyed | 0.2037 | 0.3773 | 0.1744 |

These minority-class scores are poor in absolute terms. The 0% recommendation
means only that it is the most defensible ROI among the tested choices under
the fixed reference classifier; it does not establish an adequate damage
classifier.

## Calibration

Multiclass Brier score and 10-bin expected calibration error were computed for
every run. Calibration was declared viable only when evaluation contained at
least 100 buildings. Therefore:

- Ida→Ian evaluates 116 Ian buildings and supports a limited calibration
  diagnostic;
- Ian→Ida evaluates only 22 Ida buildings and is reported but marked
  insufficient for calibration inference.

For 0% at TRAIN-30%, mean Brier/ECE were 0.7390/0.1205 in Ida→Ian and
0.8000/0.2821 in Ian→Ida. These values reinforce the weak cross-event model;
they are not used to select the ROI.

## Geometric diagnostics

The geometry remains diagnostic only. Values below are equal-event means over
all active development samples after square resizing.

| Variant | Valid building in canvas | Visible context | Alpha-invalid in ROI | Visible alpha-invalid | Square padding |
|---|---:|---:|---:|---:|---:|
| Masked building | 47.93% | 0.00% | 0.44% | 0.18% | 23.15% |
| 0% | 47.93% | 28.58% | 0.44% | 0.34% | 23.15% |
| +5% | 40.16% | 36.39% | 0.47% | 0.37% | 23.07% |
| +10% | 33.60% | 42.94% | 0.49% | 0.40% | 23.05% |
| +12.5% | 31.36% | 45.20% | 0.51% | 0.42% | 23.03% |
| +15% | 28.67% | 47.79% | 0.52% | 0.43% | 23.10% |
| +17.5% | 26.82% | 49.71% | 0.53% | 0.44% | 23.03% |
| +50% | 12.24% | 64.12% | 0.69% | 0.59% | 23.05% |

More margin predictably adds context and reduces the building's effective
share of the fixed input. Those geometric changes do not track macro F1
reliably and were not used as the selection criterion.

## Visual evidence

- [Final margin comparison](../../reports/preprocessing/uav_p04_classifier/final_margin_comparison.csv)
- [Event and minority-class metrics](../../reports/preprocessing/uav_p04_classifier/event_metrics.csv)
- [Confusion counts by run](../../reports/preprocessing/uav_p04_classifier/confusion_matrices.csv)

No GeoTIFF, annotation file, crop, model-ready image, or model checkpoint was
copied into the repository.

## Limitations and interpretation

1. Only two orthomosaics are available, so event and orthomosaic effects are
   inseparable.
2. Ida contributes only 11, 22, and 33 TRAIN buildings; its evaluation fold has
   only 22 buildings.
3. The compact CNN was trained from scratch. Margin rankings may change with a
   locally available pretrained backbone or a larger development corpus.
4. Native flight and sequence identifiers are unavailable and are represented
   conservatively by orthomosaic.
5. Confidence intervals use only five paired seeds and are wide.
6. The result identifies the best eligible variant among tested percentages,
   not a continuous optimum.

At this historical stage, additional development orthomosaics were necessary
before freezing the pipeline. That focused confirmation was subsequently
completed as UAV-P04-EXP-03. Its final decision is documented in
[`uav_p04_professor_summary.md`](uav_p04_professor_summary.md): retain 0% and
do not add masking or +12.5% context.

## Reproducibility artifacts

All compact evidence is under `reports/preprocessing/uav_p04_classifier/`:

- `uav_p04_looo_manifest.csv`: IDs, folds, subsets, groups, hashes, and alpha
  validity;
- `leakage_audit.json` and `duplicate_audit_pairs.csv`;
- `artifact_validation.json`: complete-grid and row-count validation;
- `training_config.json` and `summary.json`;
- `run_metrics.csv`: every run, not only averages;
- `predictions.csv`: every building prediction and class probability;
- `training_curves.csv`;
- `confusion_matrices.csv`;
- `initial_margin_comparison.csv` and `final_margin_comparison.csv`;
- `event_metrics.csv`, `paired_differences.csv`, and
  `selection_summary.csv`;
- `roi_diagnostics.csv` and `roi_diagnostic_summary.csv`.

Exact local command used:

```bash
MPLCONFIGDIR=/tmp/uav_p04_mpl python3 scripts/run_uav_p04_classifier_experiment.py \
  --data-root /path/to/local-storage/Desktop/post-hurricane-aerial-damage-assessment/data/raw/crasar_uas_preprocessing_dev_v1 \
  --manifest reports/preprocessing/uav_p04_classifier/uav_p04_looo_manifest.csv \
  --output-dir reports/preprocessing/uav_p04_classifier \
  --assets-dir docs/assets/uav-preprocessing
```

The command requires only the already downloaded local files and the existing
environment. It performs no download and no external access.
