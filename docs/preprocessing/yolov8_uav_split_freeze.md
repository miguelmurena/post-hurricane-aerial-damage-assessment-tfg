# YOLOv8 UAV split leakage audit and freeze

## Status

**Freeze ID:** `Y8-UAV-SPLIT-FREEZE-v1`  
**Protocol:** `Y8-UAV-PROTOCOL-v1`  
**Split:** `Y8-UAV-SPLIT-v1`  
**Phase:** 6  
**Status:** `COMPLETE — FROZEN`

Phase 6 independently audited the phase-5 CSV manifests and froze their exact
bytes with SHA-256 fingerprints. The audit read only the manifests and the
existing final-event seal. It did not open source imagery or annotations,
materialize crops, apply augmentation, generate a YOLO dataset, or train a
model.

## Frozen manifests

| Manifest | Rows | SHA-256 |
|---|---:|---|
| Split | 3,367 | `5324deb956ffd5dd02e3d4cc7ce3fa934624cbad487e16108a1fd7f4dda58a13` |
| Train | 2,270 | `59d5852635978b1f0b39a68c48b55a11c3da27322f1a9b4918da0ce002fead7b` |
| Validation | 973 | `084295a103fab1f83298306b93be4a9548315e827b38fef1633a1c53a85458b5` |

The combined manifest fingerprint is:

```text
ed5a12faab2bfde6c43becd1c6c7d96982470ce8b80fd3be4b910c76dcab5bb7
```

The individual and combined fingerprints are pinned in
`configs/yolov8_uav_split_freeze.json`. Before any downstream materialization
or training, the three files must be rehashed and must match exactly. Any
manifest change requires a new freeze ID and a complete phase-6 audit.

## Leakage results

The split contains 3,243 eligible buildings: 2,270 train and 973 validation,
or 69.9969%/30.0031% overall.

| Prohibited cross-role identity | Overlap count |
|---|---:|
| Sample ID | 0 |
| Original `building_id` | 0 |
| Building group | 0 |
| Derived-sample building group | 0 |
| Exact crop SHA-256 | 0 |
| Exact-duplicate group | 0 |
| Confirmed perceptual-duplicate group | 0 |
| Connected split group | 0 |

All eligible rows have a resolved duplicate-review status. No perceptual
candidate remains pending. The train and validation CSVs are exact row-for-row
projections of the complete split manifest, and all 124 excluded rows remain
outside both model roles.

## Augmentation and final-event safeguards

- Validation contains zero augmentations.
- Train also contains zero augmentations at this pre-materialization freeze.
- All three manifests contain zero references to Hurricane Laura or either
  sealed Laura source identifier across all 69 columns.
- The rejected dark-RGB validity heuristic, global auto-contrast, and median
  3x3 filtering remain absent.

Hurricane Laura therefore remains sealed. Phase 6 did not inspect or change
its imagery, annotations, distribution, examples, or metrics.

## Source/class ratio audit

All 20 source/class strata exactly match the fixed validation-group rule:
30% rounded half up, at least one validation group, and at least one training
group whenever the stratum has two or more groups.

The only exception is the predeclared singleton cell. Hurricane Idalia has one
eligible `destroyed` building, which remains validation-only. That cell has no
training support and cannot provide a stable class-performance estimate.

## Deliberate within-source limitation

All five source files—and their orthomosaic, flight, and sequence surrogates—
appear in both train and validation. This is intentional under Miguel's
explicit approval: different buildings from the same source may cross roles,
while the same building and every protected duplicate or derived-sample group
may not.

Consequently, these manifests support **within-source validation only**. They
do not demonstrate transfer to an unseen source file, region, flight, or
hurricane. That claim boundary must accompany every result produced from this
split.

## Reproduction

```bash
python scripts/audit_and_freeze_yolov8_uav_split.py
python -m unittest tests/test_yolov8_uav_split_freeze.py
```

The full local audit is stored under the Git-ignored directory
`outputs/local_context/yolov8_uav_phase6_split_freeze/`. It contains no source
images, annotations, crops, generated datasets, model weights, or credentials.
