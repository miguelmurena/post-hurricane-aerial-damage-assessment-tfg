# UAV Development Manifest Validation

## Validation status

**Date:** 2026-07-31  
**Dataset:** `crasar_uas_preprocessing_dev_v1`  
**Manifest:** legacy `formal_manifest.csv` retained outside this repository  
**Overall assessment:** `NEEDS REVISION`

> **UAV-P04 update:** the legacy manifest still needs revision and must not be
> reused as a general frozen split. For the focused UAV-P04 decision, a new
> 538-row manifest now separates 207 fixed TRAIN-30% buildings from 331 fixed
> evaluation buildings in two additional official-Train orthomosaics. Its
> leakage audit passes with zero overlap across every required ID and duplicate
> group. See
> [`uav_p04_professor_summary.md`](uav_p04_professor_summary.md).

> **UAV-XE-01 update — 2026-08-03:** the 538-row focused manifest is clean
> across its four orthomosaics, but both roles contain Ian and Ida. It can
> support a two-direction Ian↔Ida diagnostic, not preprocessing selection for
> an unseen event. The new protocol requires at least three development events
> plus a separately declared and sealed final event. See
> [`uav_cross_event_validation_protocol.md`](uav_cross_event_validation_protocol.md).

> **UAV-XE-01 expansion — 2026-08-04:** Miguel approved only the two Idalia
> UAS orthomosaics as an explicit custom-development override. The expanded
> manifest contains 1,256 buildings from Ian, Ida, and Idalia, and passes the
> event-level identity, source-group, exact-duplicate, reviewed-pHash, label,
> and augmentation-boundary checks. Phase 3 later declared and sealed
> Hurricane Laura as the final event. The protocol remains `NEEDS FULL DATA`
> because Idalia contains only 2 `destroyed` examples, below the 20-sample
> minority-class requirement. Michael was excluded from scope and no Michael
> files were downloaded or inspected.

> **Final-event seal — 2026-08-05:** all three current development manifests
> contain zero references to Hurricane Laura and zero references to its two
> sealed UAS source identifiers. The machine-readable fail-closed guard is
> `configs/yolov8_uav_final_event_seal.json`.

The legacy manifest is reproducible from the two local UAV GeoTIFF and
annotation pairs, but it does not satisfy the project's current mandatory
leakage controls. It must not be described as the frozen leakage-safe manifest
for new preprocessing-selection experiments.

This finding does not change the existing `KEEP` or `REJECT` decisions for
UAV-P00 through UAV-P03. It limits how strongly their historical model
comparisons can be interpreted and prevents reusing the legacy within-source
split as the official protocol. UAV-P04 therefore created a separate
bidirectional leave-one-orthomosaic-out development manifest rather than
treating the legacy split as leakage-safe.

## Source files

The validation used the local copies of:

- `1001-San-Carlos-Island.geo.tif` and its annotation JSON;
- `20210901-Cocodrie-1.geo.tif` and its annotation JSON.

The source files remain outside the Git repository. No imagery, annotations,
crops, or generated dataset files were copied into the repository.

| Event | Orthomosaic | Eligible records | GeoTIFF SHA-256 | Annotation SHA-256 |
|---|---|---:|---|---|
| Hurricane Ian | `1001-San-Carlos-Island.geo.tif` | 577 | `4056bf84a6cc8cf96b09bc5c7abd1bea530fa4a405ed747bb548928dcd1107d5` | `8c92c6abcfee0d055cb0f36ce2e7a5ea2a7f4aa63809ec9a59f4a465e3b6895a` |
| Hurricane Ida | `20210901-Cocodrie-1.geo.tif` | 113 | `475bba0cab0c94a9155dd263abfb17440451a93af1cbc9d1e0f1e79c0c7f9dc4` | `4c9a33fed078ece3b5a4a9cc6d77b1981ebeedbe1d78540c077911ebb8d6582f` |

## Reproduced findings

The following checks passed:

- all four source files are present and readable;
- both GeoTIFF files contain RGB plus alpha;
- all 690 eligible annotation records match the manifest;
- the nine `un-classified` records are excluded;
- class counts are 256 no damage, 242 minor damage, 126 major damage, and
  66 destroyed;
- event counts are 577 Hurricane Ian and 113 Hurricane Ida;
- split counts reproduce as 414 train, 138 validation, and 138 internal test;
- nested training subsets reproduce as 69, 138, and 207 records;
- all IDs, building IDs, and view IDs are unique;
- no building ID crosses a split.

Five Hurricane Ian polygons cross the right edge of the source raster. Their
crop bounds are deterministically clipped to the GeoTIFF boundary in the
legacy manifest. This is a documented source-annotation edge condition, not a
manifest mismatch.

## Blocking findings

### 1. Orthomosaic leakage

Both source orthomosaics are divided across train, validation, and internal
test.

| Orthomosaic | Train | Validation | Internal test |
|---|---:|---:|---:|
| `1001-San-Carlos-Island.geo.tif` | 346 | 116 | 115 |
| `20210901-Cocodrie-1.geo.tif` | 68 | 22 | 23 |

This violates the current rule that one orthomosaic or source image must remain
entirely within one split. Building-ID isolation alone is insufficient because
all splits still share the same source-image conditions.

### 2. Missing flight, sequence, and duplicate groups

The legacy manifest has no flight, sequence, exact-duplicate, or perceptual
near-duplicate group fields. Therefore, zero cross-split overlap for these
groups cannot be demonstrated.

### 3. Final-test event was not declared in the legacy manifest

The manifest identifies Hurricane Ian and Hurricane Ida as development data,
but it does not name or encode the completely untouched disaster event reserved
for final evaluation.

This historical deficiency is now addressed outside the legacy file by the
phase-3 Hurricane Laura seal. The legacy manifest itself remains unchanged and
must still not be reused as the frozen split.

## Consequence and UAV-P04 remediation

The two current GeoTIFF files remain useful for:

- reproducing the historical UAV-P00 to UAV-P03 comparisons;
- visual and descriptive analysis of building masks and context margins;
- identifying implementation errors before training.

They cannot support a conventional within-event train/validation split without
orthomosaic leakage. With only one orthomosaic per event, it is impossible to
preserve the legacy 414/138/138 arrangement while also keeping each source
inside one split.

UAV-P04 resolved this for an exploratory cross-event experiment by training on
historical TRAIN IDs from one orthomosaic and evaluating on a fixed historical
VAL set from the other, then reversing direction. The internal test remained
excluded. The resulting 345-row manifest and audit are stored at:

- `reports/preprocessing/uav_p04_classifier/uav_p04_looo_manifest.csv`;
- `reports/preprocessing/uav_p04_classifier/leakage_audit.json`.

That audit reports zero overlap across IDs, buildings, orthomosaics,
flight/sequence surrogates, exact duplicates, and pHash≤6 perceptual duplicate
groups. It is valid for the stated bidirectional UAV-P04 comparison, but it
does not make two orthomosaics sufficient to freeze the preprocessing pipeline.

## Historical remediation requirements before UAV-P04-EXP-03

Before converting UAV-P04 from `NEEDS FULL DATA` to a frozen decision:

1. keep the legacy manifest unchanged and label it as historical;
2. select additional UAV orthomosaics for the development corpus;
3. declare a separate disaster event as the untouched final-test event;
4. add orthomosaic, flight or sequence, exact-duplicate, and near-duplicate
   group identifiers;
5. create an expanded grouped manifest before final deterministic
   preprocessing selection;
6. validate zero prohibited overlap across every split;
7. recreate nested 10%, 20%, and 30% training subsets from the expanded
   development manifest;
8. repeat the classifier comparison with multiple seeds and the same
   minority-class guardrails.

Miguel subsequently approved only the two additional official-Train
orthomosaics used by UAV-P04-EXP-03. No official-Test imagery or reserved
final-event data was opened.

## Reproduction

Run:

```bash
python scripts/validate_uav_development_manifest.py \
  --data-root /path/to/crasar_uas_preprocessing_dev_v1 \
  --manifest /path/to/formal_manifest.csv \
  --output outputs/local_context/uav_development_manifest_validation.json \
  --hash-source-files \
  --quiet
```

The expected status for the legacy manifest is `needs_revision`. A non-zero
exit status is intentional while any mandatory leakage check remains
unresolved.
