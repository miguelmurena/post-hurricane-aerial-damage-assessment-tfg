# YOLOv8 UAV master manifest

## Status

**Manifest ID:** `Y8-UAV-MASTER-MANIFEST-v1`  
**Protocol:** `Y8-UAV-PROTOCOL-v1`  
**Phase:** 4  
**Status:** `COMPLETE`

Phase 4 has a reproducible builder, a pinned five-source configuration, and a
complete master manifest with 3,243 eligible buildings. All five approved
GeoTIFF/annotation pairs are present and verified. Alpha validity, deterministic
crop signatures, and duplicate candidates were calculated for every raw row.

No train/validation role has been assigned. Split construction remains phase
5 and was not started during this phase.

## Fixed source boundary

The manifest configuration is
`configs/yolov8_uav_master_manifest.json`. It contains exactly the five
sources approved in phase 2:

| Source | Event | Publisher partition | Current pixel status |
|---|---|---|---|
| `1001-San-Carlos-Island.geo.tif` | Hurricane Ian | Train | Present and verified |
| `1002-Ft-Myers-Beach-TFD.geo.tif` | Hurricane Ian | Train | Present and verified |
| `20210902-LA-DIV-01.geo.tif` | Hurricane Ida | Train | Present and verified |
| `20230830-SteinhatcheeRiver.geo.tif` | Hurricane Idalia | Test | Present and verified; approved development override |
| `1001-Kennedy-Green-Mobile-Homes.geo.tif` | Hurricane Ian | Train | Present and verified after separate authorization |

Every annotation file and every present GeoTIFF matches its pinned byte size
and SHA-256 digest. Hurricane Laura and its two sealed source identifiers are
rejected before any source is opened and are scanned again across every
output CSV column.

## One-row-per-building schema

The builder writes one row for every source annotation, including excluded
labels. The 60-column schema records:

- a deterministic source-scoped sample ID and the original `building_id`;
- source, file, publisher partition, event, annotation ID, and view ID;
- original damage label and the fixed four-class ID when applicable;
- original pixel polygon, released geographic boundary, raw bounds, clipped
  crop bounds, crop dimensions, and raster dimensions;
- polygon alpha-valid and alpha-invalid counts and fractions;
- exact SHA-256 and 64-bit pHash signatures from the deterministic baseline
  crop;
- building, orthomosaic, flight/sequence-surrogate, exact-duplicate, and
  perceptual-duplicate groups;
- `ELIGIBLE`, `EXCLUDED`, or `PENDING` status with explicit reasons; and
- `future_split=UNASSIGNED` plus explicit false flags for augmentation and
  every rejected preprocessing step.

Sample IDs are scoped by event, orthomosaic, and original annotation ID.
Building groups are based on the original `building_id` without source
scoping so a repeated identity cannot be hidden by appearing in another
source.

## Applied decisions

The builder applies the current registry without adding a new preprocessing
decision:

- only `no damage`, `minor damage`, `major damage`, and `destroyed` are
  eligible for the main task;
- `un-classified` and `obscured` remain excluded and are not remapped;
- the released polygon and its 0% bounding box are retained;
- `alpha > 0` defines valid imagery;
- alpha-invalid RGB is black-filled only for deterministic crop signatures;
- rejection is strictly
  `building_polygon_alpha_invalid_fraction > 0.50`;
- no RGB-darkness validity rule, auto-contrast, median 3x3 denoising, or
  augmentation is used; and
- crop signatures use the retained 96x96 aspect-preserving, black-padded,
  bilinear-RGB and nearest-alpha renderer.

The original polygon remains stored even when the crop bounds must be clipped
to the raster. This preserves the existing deterministic boundary policy and
does not silently rewrite source annotations.

## Final results

The final run reads the five approved annotation and GeoTIFF pairs. Every row
has a resolved `ELIGIBLE` or `EXCLUDED` status; no row remains pending.

| Status | Rows | Meaning |
|---|---:|---|
| Raw annotations | 3,367 | Every record in the five approved annotation files |
| Confirmed eligible | 3,243 | Four-class rows passing the strict UAV-P01 alpha rule |
| Excluded | 124 | 112 `un-classified`, 7 `obscured`, and 5 four-class alpha rejections |
| Pending | 0 | Every approved source is fully measured |

Confirmed eligible distribution:

| Event | No damage | Minor | Major | Destroyed | Total |
|---|---:|---:|---:|---:|---:|
| Hurricane Ian | 953 | 827 | 320 | 227 | 2,327 |
| Hurricane Ida | 57 | 100 | 116 | 69 | 342 |
| Hurricane Idalia | 511 | 38 | 24 | 1 | 574 |
| **Total** | **1,521** | **965** | **460** | **297** | **3,243** |

Alpha was measured for all 3,367 raw rows. One hundred rows contain at least
one alpha-invalid polygon pixel, 45 exceed 40%, and 36 exceed the strict 50%
rejection threshold. Thirty-one of those 36 rows already have excluded labels.
The remaining five are four-class Kennedy Green buildings—two `no damage`, two
`minor damage`, and one `major damage`—and are excluded by UAV-P01. Nineteen
released crop bounds cross a raster edge and are clipped deterministically.

The pHash threshold produced six candidate pairs. Side-by-side review found
different roof geometry, fixtures, or surrounding context in every pair, so
all six were recorded as `not_duplicate`. The final pool has zero exact
duplicate pairs, zero confirmed perceptual pairs, zero repeated building IDs,
and zero unreviewed candidates.

The final-event guard scanned 3,367 rows and all 60 columns. It found zero
Hurricane Laura or sealed-source references.

## Exit checks

Every phase-4 exit check passes:

1. Miguel separately authorized the 2,240,216,777-byte Kennedy Green GeoTIFF
   download;
2. the downloaded file matches SHA-256
   `ffab4194aaeddbbc214649647a53954201b12c0cd42b3127f0b10c8fc2d3da82`;
3. all 994 provisional four-class Kennedy Green polygons received alpha
   measurements and crop signatures, leaving 989 eligible;
4. all six pHash candidates were visually reviewed;
5. the final eligible count is 3,243, within the 3,000–5,000 target; and
6. all final-event, schema, preprocessing, source-integrity, and no-augmentation
   checks pass.

The final count is five below the 3,248 label-and-polygon upper bound recorded
in phase 2. This reduction is entirely explained by the fixed UAV-P01 alpha
rule and leaves a 243-building margin above the minimum target.

## Reproduction

Complete construction with the five approved images and reviewed pHash pairs:

```bash
python scripts/build_yolov8_uav_master_manifest.py \
  --data-root /path/to/crasar_uas_preprocessing_dev_v1 \
  --verify-source-hashes \
  --review-csv /path/to/phash_manual_review.csv
```

Generated manifests, review crops, and summaries remain local under the
Git-ignored `outputs/local_context/yolov8_uav_phase4_master_manifest/`
directory. Raw imagery, annotations, crops, and generated datasets must not be
added to Git.
