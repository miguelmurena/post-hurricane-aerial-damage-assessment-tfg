# UAV-P05: polygon alignment and practical buffer

## Final decision

**`REJECT` the deterministic 10% buffer and retain the current original 0%
building bounding box. Do not use the manually corrected polygon as an
inference-time preprocessing step.**

The geometric audit confirmed a real localization problem, but the practical
10% remedy did not improve the fixed reference classifier. At nested
TRAIN-10%, the buffer changed equal-event macro F1 by **-0.0159** relative to
the original 0% crop, with a paired 95% confidence interval of **[-0.1577,
+0.1259]**. It lost in two of three seeds, hurt Hurricane Ian, and reduced
equal-event `destroyed` recall by **0.1268**. It therefore failed the
predeclared gate and was not promoted to TRAIN-30%.

The manually corrected-polygon oracle had a small positive mean difference
(+0.0184), but its paired interval also crossed zero, it lost one seed, and it
reduced mean `destroyed` recall by 0.0507. More importantly, the adjustment
vectors are human-curated reference annotations and are not assumed to exist
for a new disaster orthomosaic. The oracle cannot become a deployable `KEEP`
decision.

This decision does not claim that UAV polygon misalignment is harmless. It
means that neither tested deterministic preprocessing treatment proved better
than the current input under the frozen comparison.

## Protocol correction made before results

Miguel changed the normal UAV-P05 protocol before the alignment files were
downloaded or the audit was calculated:

- use only nested TRAIN-10% and TRAIN-30%;
- remove TRAIN-20% as redundant;
- keep translation jitter out of UAV-P05 because it belongs to UAV-A03.

The local preregistration fixed the data boundary, geometry definitions,
materiality thresholds, one-buffer selection rule, model, seeds, and
classifier guardrails before results were inspected. TRAIN-30% classifier
confirmation was conditional on passing the TRAIN-10% gate; it was not run
after that gate failed.

## Official alignment source and interpretation

The [CRASAR-U-DROIDs dataset card](https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs)
defines each adjustment as a line from an unadjusted pixel coordinate to an
aligned coordinate. The nearest adjustment is applied to each building
polygon, producing a non-uniform vector field. The associated
[alignment study](https://arxiv.org/abs/2405.06593) explains that annotations
were drawn manually for a subset of buildings and that the nearest curated
vector was used for the rest; the complete vector fields were manually
reviewed.

Only four small alignment JSON files were downloaded, one for each already
approved development orthomosaic, from revision
`c3f5421e1167bb7e88a765e3afa38bebd9898479`. They remain outside the
repository. Their combined size is 28,479 bytes.

| Orthomosaic | Vectors | Bytes | SHA-256 |
|---|---:|---:|---|
| `1001-San-Carlos-Island.geo.tif` | 92 | 4,806 | `92ced72cb42077582064a83dc0eff30bbec96463d2078c413e43cd29806b8c60` |
| `1002-Ft-Myers-Beach-TFD.geo.tif` | 242 | 12,878 | `e16573b84261a71009fc924f7bdf1e9b86b7c39633832fc21545c463ffb2d6bf` |
| `20210901-Cocodrie-1.geo.tif` | 71 | 3,959 | `c9138a7d368ce3f6901e0c22298b9d0f75cbc1e509deab1628475881324e2402` |
| `20210902-LA-DIV-01.geo.tif` | 130 | 6,836 | `666e58499da1d2b830f17f4972a3927aa4598fa4e8feb52a759d7e8048ec3849` |

All four names, schemas, sizes, hashes, finite coordinates, and source
revision passed validation. The mapping is reproducible for the existing
orthomosaics, but it is a reference/oracle rather than an automated alignment
method for a future event.

## Frozen data and leakage boundary

The experiment reused the exact UAV-P04 infrastructure:

- 207 fixed TRAIN-30% buildings from two orthomosaics;
- the exact 69 nested TRAIN-10% buildings (58 Ian and 11 Ida);
- the exact 331 evaluation buildings from two different orthomosaics;
- the same sample/building IDs, duplicate groups, event labels, and
  orthomosaic/flight/sequence surrogates;
- official CRASAR `Train` sources only;
- UAV-P01 alpha validity and the UAV-P04 0% crop.

The leakage audit found zero overlap between training and evaluation for
sample IDs, building IDs, orthomosaics, flight/sequence surrogates, exact
duplicate groups, and pHash duplicate groups. No legacy internal-test row,
annotation object, or pixel was read. No official-Test file or reserved final
event was accessed.

## Geometry audit

### Measures in plain language

- **Polygon IoU:** how much the released and corrected footprints overlap;
  1.0 means identical and 0 means no overlap.
- **Center displacement:** how far the polygon center moves in source pixels.
- **Area change:** whether correction changes footprint size. It should remain
  near zero because the official operation is a translation.
- **Edge displacement:** the average and largest distance between the two
  polygon boundaries.
- **Containment:** the corrected footprint share still inside the current 0%
  crop.
- **Outside area:** the corrected footprint share removed by that crop.
- **Buffer recovery:** the corrected footprint share retained after expanding
  the original bounding box by 5% or 10% on each corresponding side.

### Overall result on all 207 TRAIN-30% buildings

| Measure | Result |
|---|---:|
| Mean polygon IoU | 0.7752 |
| Mean / median center displacement | 32.78 / 30.26 px |
| Mean area change | approximately 0% |
| Mean / maximum sampled edge displacement | 18.80 / 78.85 px |
| Mean corrected area outside the 0% crop | 3.81% |
| Buildings with more than 1% outside | 157 / 207 (75.85%) |
| Buildings with more than 10% outside | 19 / 207 (9.18%) |
| Affected buildings recovered to at least 99% by 5% | 110 / 157 (70.06%) |
| Affected buildings recovered to at least 99% by 10% | 147 / 157 (93.63%) |

The 10% buffer was selected before training because it recovered 37 more
affected buildings than 5% and exceeded the predeclared ten-point advantage.
It still missed the 95% population target by 1.37 percentage points, and ten
affected buildings remained below 99% containment.

### Event and severe-class effects

| Group | Buildings | >1% outside | >10% outside | Mean center shift | Mean outside | 10% recovery among affected |
|---|---:|---:|---:|---:|---:|---:|
| Hurricane Ian | 174 | 127 (72.99%) | 15 (8.62%) | 28.37 px | 3.54% | 95.28% |
| Hurricane Ida | 33 | 30 (90.91%) | 4 (12.12%) | 56.06 px | 5.25% | 86.67% |
| Major damage | 38 | 30 (78.95%) | 2 (5.26%) | 40.99 px | 4.02% | 93.33% |
| Destroyed | 20 | 19 (95.00%) | 1 (5.00%) | 30.12 px | 4.76% | 100.00% |

There were 41 polygons (19.81%) with an adjustment start directly on or
within two pixels of the polygon. The remaining 166 used the official nearest
vector-field inference. All 207 therefore had a reproducible reference
correction, but only the first group had a directly annotated nearby vector.

All 538 corrected polygons used by the classifier also passed the UAV-P01
rule: none had more than 50% alpha-invalid building area.

## Visual evidence

Four local-only figures were inspected under
`outputs/local_context/uav_p05_polygon_alignment/`:

- `UAV-P05_geometry_visual-comparison.png` uses the same eight deterministic
  buildings across original 0%, corrected 0%, original +5%, and original
  +10%; it covers well-aligned, moderate, severe, 5%-sufficient,
  10%-necessary, and 10%-insufficient cases.
- `UAV-P05_geometry_metric-summary.png` shows outside-area distribution,
  affected rates by class, and buffer recovery.
- `UAV-P05_classifier_results.png` shows means, paired intervals, and
  severe-class recall.
- `UAV-P05_classifier_confusion-matrices.png` shows equal-event,
  equal-seed normalized matrices.

The visual inspection confirmed that the corrected polygon generally moved
toward the visible building. Figures remain local as requested; no source
image, individual crop, or new version-controlled scientific figure was
added.

## Classifier experiment

The TRAIN-10% subset contained 26 no-damage, 24 minor-damage, 12 major-damage,
and 7 destroyed buildings. Every run evaluated the same 331 buildings.

Only three variants were trained:

1. original polygon, 0% crop;
2. corrected polygon, 0% crop (oracle/reference);
3. original polygon, 10% practical buffer.

All nine runs used seeds 17, 29, and 43 with `SmallDamageCNN`, 96 × 96 RGB,
25 epochs, class-weighted cross-entropy, AdamW, learning rate 0.001, weight
decay 0.0001, batch size 16, no augmentation, no scheduler, no early stopping,
and the last epoch. Paired runs shared the exact initialization for each seed.

Values below are three-seed means after giving Ian and Ida equal weight.

| Variant | Macro F1 | Weighted F1 | Balanced accuracy | Major recall | Destroyed recall |
|---|---:|---:|---:|---:|---:|
| **Original 0%** | **0.3074** | 0.3265 | **0.4047** | 0.5429 | **0.4441** |
| Corrected 0% oracle | 0.3258 | **0.3426** | 0.3932 | 0.5254 | 0.3934 |
| Original +10% | 0.2915 | 0.2992 | 0.3745 | **0.6460** | 0.3173 |

### Paired evidence against original 0%

| Candidate | Macro-F1 difference | 95% CI | Seed wins | Ian difference | Ida difference | Major-recall difference | Destroyed-recall difference |
|---|---:|---:|---:|---:|---:|---:|
| Corrected oracle | +0.0184 | [-0.1354, +0.1723] | 2 / 3 | +0.0163 | +0.0206 | -0.0175 | -0.0507 |
| Original +10% | -0.0159 | [-0.1577, +0.1259] | 1 / 3 | -0.0532 | +0.0213 | +0.1032 | **-0.1268** |

The buffer failed four scientific checks: its interval included zero, it did
not win both events, it did not win every seed, and it exceeded the
five-point `destroyed`-recall guardrail. The corrected oracle also failed the
positive-interval, all-seed, and destroyed-recall checks. Neither result
justified TRAIN-30% confirmation.

Mean end-to-end run wall time was 12.87 seconds for original 0%, 10.94 seconds
for corrected 0%, and 11.62 seconds for +10% on CPU. The same model and input
shape make model inference complexity equivalent; the five-pass benchmark
ranged from 1.7 to 2.9 ms per building. ROI rendering averaged 7.4, 8.6, and
13.2 ms per building respectively. These small timing differences were not a
selection factor.

## Limitations

- Four orthomosaics from two hurricanes test transfer to new orthomosaics,
  not generalization to a completely unseen disaster.
- TRAIN-10% contains only seven destroyed buildings, producing wide
  three-seed confidence intervals. This uncertainty is why the protocol used
  a strict gate before spending more computation at TRAIN-30%.
- Adjustment vectors are manually curated references and do not solve
  automatic alignment for a future event.
- A fixed small CNN measures preprocessing differences; its absolute scores
  are not claims about the final production model.
- Rejecting the buffer does not preclude a future, independently justified
  automated alignment model or train-only robustness augmentation in UAV-A03.

## Reproducibility and artifacts

- Geometry implementation:
  [`run_uav_p05_polygon_alignment_experiment.py`](../../scripts/run_uav_p05_polygon_alignment_experiment.py)
- Gated classifier implementation:
  [`run_uav_p05_classifier_experiment.py`](../../scripts/run_uav_p05_classifier_experiment.py)
- Automated checks:
  [`test_uav_p05_polygon_alignment_experiment.py`](../../tests/test_uav_p05_polygon_alignment_experiment.py)
- Geometry-phase artifact:
  [`summary.json`](../../reports/preprocessing/uav_p05_polygon_alignment/summary.json)
- Final classifier decision:
  [`classifier_summary.json`](../../reports/preprocessing/uav_p05_polygon_alignment/classifier_summary.json)
- Compact classifier comparison:
  [`classifier_comparison.csv`](../../reports/preprocessing/uav_p05_polygon_alignment/classifier_comparison.csv)
- Paired intervals:
  [`classifier_paired_differences.csv`](../../reports/preprocessing/uav_p05_polygon_alignment/classifier_paired_differences.csv)
- Leakage audit:
  [`leakage_audit.json`](../../reports/preprocessing/uav_p05_polygon_alignment/leakage_audit.json)
- Alignment source provenance:
  [`alignment_sources.json`](../../reports/preprocessing/uav_p05_polygon_alignment/alignment_sources.json)
- Artifact validation:
  [`classifier_artifact_validation.json`](../../reports/preprocessing/uav_p05_polygon_alignment/classifier_artifact_validation.json)

No GeoTIFF, source annotation, crop collection, model weight, checkpoint, or
credential is stored in the repository.
