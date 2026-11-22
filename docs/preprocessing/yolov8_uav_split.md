# YOLOv8 UAV development split

## Status

**Split ID:** `Y8-UAV-SPLIT-v1`  
**Protocol:** `Y8-UAV-PROTOCOL-v1`  
**Input:** `Y8-UAV-MASTER-MANIFEST-v1`  
**Phase:** 5  
**Status:** `COMPLETE`

Phase 5 creates the fixed development split without opening source imagery or
annotations. The input is the completed 3,243-building phase-4 manifest. The
separate phase-6 leakage audit and fingerprint freeze are not part of this
phase.

## Fixed split rule

Each of the five approved source files is split independently. Within a source,
the four damage classes are handled as separate strata. The selection seed is
17, and groups are ordered by a stable SHA-256 score derived from the seed,
source, class, and protected group ID. This makes the result independent of CSV
row order and Python implementation details.

The validation target is 30% of the protected-group count in each source/class
stratum, rounded half up. Every non-empty stratum receives at least one
validation group. A stratum with at least two groups also retains at least one
training group.

The grouping unit is the connected component formed by:

- original building group;
- exact-duplicate group; and
- confirmed perceptual-duplicate group.

Every future view, crop, or augmentation must inherit its original building's
assignment. Augmentation remains absent and may only be generated after the
split for training rows.

## Singleton limitation

`20230830-SteinhatcheeRiver.geo.tif` has only one eligible `destroyed`
building. A 70/30 division cannot put that building in both roles. The fixed
protocol prohibits an empty validation cell, so this singleton is assigned to
validation. Consequently, that source contributes no `destroyed` example to
training, while the other four sources still provide training support for the
class.

The one-example Idalia `destroyed` validation cell is not a stable estimate of
class performance. It must be reported as a limitation and must not be used to
claim transfer to an unseen source, region, or disaster event.

## Final distribution

The completed split contains 2,270 training buildings and 973 validation
buildings. This is 69.9969% training and 30.0031% validation across all 3,243
eligible buildings.

| Source | Train | Validation | Eligible |
|---|---:|---:|---:|
| `1001-Kennedy-Green-Mobile-Homes.geo.tif` | 692 | 297 | 989 |
| `1001-San-Carlos-Island.geo.tif` | 404 | 173 | 577 |
| `1002-Ft-Myers-Beach-TFD.geo.tif` | 533 | 228 | 761 |
| `20210902-LA-DIV-01.geo.tif` | 239 | 103 | 342 |
| `20230830-SteinhatcheeRiver.geo.tif` | 402 | 172 | 574 |
| **Total** | **2,270** | **973** | **3,243** |

| Role | No damage | Minor | Major | Destroyed | Total |
|---|---:|---:|---:|---:|---:|
| Train | 1,065 | 676 | 322 | 207 | 2,270 |
| Validation | 456 | 289 | 138 | 90 | 973 |
| **Total** | **1,521** | **965** | **460** | **297** | **3,243** |

All 3,243 eligible rows have exactly one assignment. The 124 excluded rows
remain outside both roles. The current manifest has one protected split group
per eligible building; no building, exact-duplicate, perceptual-duplicate, or
connected split group crosses roles. All 20 source/class validation cells are
non-empty, and every non-singleton cell also has training support.

The final-event guard scanned the full assigned manifest and both role-specific
manifests across all 69 columns. It found zero Hurricane Laura aliases or
sealed source identifiers. No augmentation or rejected preprocessing step was
introduced.

## Local artifacts

The builder produced:

- `split_manifest.csv`: all 3,367 master rows, including 124 rows explicitly
  kept as `EXCLUDED`;
- `train_manifest.csv`: 2,270 eligible training rows;
- `validation_manifest.csv`: 973 eligible validation rows; and
- `summary.json`: distributions, checks, current file hashes, and the singleton
  limitation.

These artifacts were reproducible but were not formally frozen during phase 5.
Phase 6 subsequently completed the independent prohibited-overlap audit and
froze their exact fingerprints as `Y8-UAV-SPLIT-FREEZE-v1`. See
`docs/preprocessing/yolov8_uav_split_freeze.md`. Any downstream use must first
verify those fingerprints; dataset generation and training remain later
phases.

## Claim boundary

Different buildings from the same orthomosaic are deliberately allowed in
training and validation under Miguel's approved interpretation of the
professor's instruction. Results therefore measure **within-source
validation** only. They are not evidence of generalization to a new
orthomosaic or hurricane. Hurricane Laura remains sealed for phase 13.

## Reproduction

```bash
python scripts/build_yolov8_uav_split.py
python -m unittest tests/test_yolov8_uav_split.py
```

Generated manifests remain local under the Git-ignored
`outputs/local_context/yolov8_uav_phase5_split/` directory. They contain no
images, datasets, weights, credentials, or augmentation.
