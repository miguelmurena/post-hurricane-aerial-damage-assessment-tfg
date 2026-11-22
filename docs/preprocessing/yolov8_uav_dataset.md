# YOLOv8 UAV phase-7 dataset

## Status

**Dataset ID:** `Y8-UAV-DATASET-v1`  
**Protocol:** `Y8-UAV-PROTOCOL-v1`  
**Parent split freeze:** `Y8-UAV-SPLIT-FREEZE-v1`  
**Phase:** 7  
**Status:** `COMPLETE — VISUAL REVIEW APPROVED`

The complete local YOLO dataset has been generated and validated. Miguel
approved the representative 20-example visual sheet on 2026-08-09, completing
the phase-7 exit criterion.

No training, dependency installation, model-weight download, final-event
access, augmentation, or rejected preprocessing was performed.

## Final materialization decision

The frozen phase-6 split contained 3,243 eligible rows. During phase 7, one
`no damage` validation polygon from
`1001-Kennedy-Green-Mobile-Homes.geo.tif` was found to become two disconnected
visible components after clipping at the raster edge.

Miguel rejected a special contour-joining rule and approved excluding this
single building on 2026-08-08. The materializer now applies the decision
automatically rather than deleting an image manually:

```text
visible_polygon_disconnected_after_raster_edge_clipping
```

The rule is restricted to crops that are clipped by the raster boundary and
whose 96×96 visible target has more than one 8-connected component. Exactly
one frozen row matches. Its exclusion is recorded in
`materialization_exclusions.csv` with its split group, source, class, geometry,
component sizes, decision date, and approver.

The parent phase-6 split remains unchanged and auditable. Phase 7 records a
new effective-assignment fingerprint covering all 3,242 materialized rows and
the one approved exclusion. Removing a validation row cannot introduce an
overlap. It changes the effective split from 2,270/973 to 2,270/972, which is
70.0185% training and 29.9815% validation.

## Materialized dataset

| Artifact | Count |
|---|---:|
| Training buildings | 2,270 |
| Validation buildings | 972 |
| Total buildings | 3,242 |
| RGB images | 3,242 |
| YOLO segmentation labels | 3,242 |
| Binary validity sidecars | 3,242 |
| Approved exclusions | 1 |
| Visual-review examples | 20 |

Every case uses:

- a lossless 96×96 RGB PNG;
- one normalized YOLO segmentation label with the fixed four-class map;
- one binary `.valid.png` sidecar where valid is exactly `alpha > 0`;
- black RGB for alpha-invalid pixels and symmetric padding;
- the original released polygon bounding box with 0% context;
- bilinear RGB interpolation and nearest-neighbor alpha interpolation; and
- no augmentation, auto-contrast, median filtering, or RGB-dark validity
  heuristic.

## Validation result

All 3,242 cases were reopened and checked one by one. The final audit reports:

- zero empty masks;
- zero invalid polygons;
- zero missing or orphan files;
- zero train/validation sample overlap;
- all coordinates inside the normalized YOLO range;
- all images exactly 96×96 RGB;
- all sidecars binary;
- black RGB at every invalid or padded output pixel;
- every rendered image matching its phase-4 raw-pixel signature;
- all five source-image SHA-256 fingerprints matching;
- zero augmentations or rejected preprocessing; and
- zero references to the sealed Hurricane Laura event.

The effective dataset has 39 nonempty role/source/class cells. This is the
expected count: the only Idalia `destroyed` building is validation-only under
the already documented singleton safeguard, so there is no Idalia
`destroyed` training cell.

## Fingerprints

| Scope | SHA-256 |
|---|---|
| Parent frozen manifests | `ed5a12faab2bfde6c43becd1c6c7d96982470ce8b80fd3be4b910c76dcab5bb7` |
| Effective phase-7 assignment | `4cfd281a29b63c79a8ba36254f20557c78e51580c4084f9337b21b2c689080ed` |
| Materialized image/label/validity dataset | `31b00c4a7842abb4673d212c54f540d1fd1579b4fb4083ce347de6392a219716` |
| Materialized manifest | `293cacabf9978e5904e2541628346149037f6209e6658ce3135d3f994d6c2014` |

## Visual review

The local review sheet contains one deterministic validation example for each
of the five sources and four damage classes. Colored fill and outline show the
target building mask; yellow shows the derived box; magenta shows target pixels
ignored by the alpha-validity policy.

The sheet is local and Git-ignored at:

```text
outputs/local_context/yolov8_uav_phase7_dataset/
  visual_review/representative_overlay_contact_sheet.png
```

Miguel confirmed on 2026-08-09 that these overlays follow the intended
buildings and contain no obvious empty, displaced, or malformed target.

## Automated tests

The focused phase-7, phase-6-freeze, and UAV-P01 suites contain 27 passing
tests. They cover the approved automatic exclusion, alpha boundary behavior,
dark-but-valid pixels, invalid RGB fill, validity sidecars, padding, polygon
clipping, normalized coordinate ranges, invalid geometry rejection, visual
sheet generation, one target per label, and the frozen split safeguards.

## Reproduction

```bash
python scripts/build_yolov8_uav_dataset.py \
  --data-root /path/to/crasar_uas_preprocessing_dev_v1

python -m unittest \
  tests/test_yolov8_uav_dataset.py \
  tests/test_yolov8_uav_split_freeze.py \
  tests/test_uav_alpha_validity.py
```

Generated images, labels, sidecars, review overlays, and local manifests remain
under Git-ignored `outputs/local_context/yolov8_uav_phase7_dataset/` and must
not be committed or published.
