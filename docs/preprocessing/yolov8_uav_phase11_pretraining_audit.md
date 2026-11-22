# YOLOv8 UAV phase-11 pretraining audit

## Current result

This five-variant preparation is a superseded technical pilot. Its
pretraining audit passes, the same 20 training examples were reviewed across
every pilot family, and all five measured 30-epoch projections are below the
registered 60-minute target. It is not authorized for scientific training
because Miguel subsequently approved a complete, exact repetition of all
non-KEEP UAV-P0X, UAV-A0X, and UAV-M0X treatments.

No scientific result was taken from the timing epochs. The historical CNN
decisions remain unchanged, Hurricane Laura remains sealed, and the full
replacement scope is recorded in the local YOLO execution plan.

## Controlled reference

The provisional control is `Y8-UAV-R160` with:

- 160-pixel input;
- original released polygon;
- 0% added context;
- no augmentation;
- the same 2,270 training and 972 validation buildings;
- the same COCO initialization, CPU backend, batch size 16, 30 epochs,
  checkpoint grid, threshold grid, and source-equal primary metric used in
  phases 9 and 10.

The existing seed-17 R160 result will be reused without retraining. R160 is
still a provisional `NEEDS FULL DATA` choice and is not combined with M10.

## Registered families

Each candidate changes one family and leaves every unregistered Ultralytics
augmentation at zero.

| Variant | Train-only treatment | Dataset-specific hypothesis |
|---|---|---|
| `flips_hv` | Independent horizontal and vertical flips, each with probability 0.5 | Overhead damage evidence should not depend on reflection orientation. |
| `rotations_90` | Uniform choice among 0°, 90°, 180° and 270° | Cardinal orientation should not matter; exact rotations avoid image interpolation and the clipping seen with continuous rotations. |
| `contrast_10` | Valid-pixel contrast factor 0.90–1.10 | Mild tonal-range variation may reduce source-specific illumination sensitivity without reintroducing global auto-contrast. |
| `brightness_10` | Valid-pixel multiplicative brightness factor 0.90–1.10 | Mild exposure variation may improve robustness across the five UAV sources. |
| `translation_05` | Horizontal and vertical model-canvas displacement up to 5% | Small centering errors may create position sensitivity if the transform remains geometrically safe. |

Validation receives none of these transformations. Mosaic, MixUp, CutMix,
Copy-Paste, erasing, HSV jitter, shear, perspective, scale jitter and all
other unregistered transformations remain disabled.

## UAV-P01 alignment safeguard

The alpha-validity sidecar is now attached before train-time transformation.
The image, instance polygon and validity support therefore receive the same
sampled flip, rotation or displacement. The in-memory convention is inverted
only during augmentation so Ultralytics' fill value marks newly exposed
pixels invalid; the loss still receives a binary mask in which `1` is valid.
Alpha-invalid pixels are restored to black after every transform.

This change is necessary for phase 11. Loading the original sidecar after a
geometric transform would misalign the ignored pixels from the transformed
image and polygon.

## Visual and quantitative audit

The local visual sheet uses 20 deterministic training buildings and the same
samples for every family. Training contains 19 source/class cells rather than
20 because Idalia has no `destroyed` training building; the sheet therefore
uses one sample from every available cell plus one additional `destroyed`
training building.

The photometric positive extremes affected all 2,270 training samples.
Contrast changed 98.07% of alpha-valid pixels and brightness changed 99.38%.
Alpha-invalid pixels remained black.

Exact flips and right-angle rotations preserve image pixels and continuous
vector geometry without interpolation. Rasterizing a transformed polygon can
move a boundary by one pixel. Across all 2,270 training buildings, the lowest
transformed-mask area ratio was 94.19%, and the lowest mean raster IoU among
the five audited exact transforms was 98.61%. The exact-geometry gate passes;
this is boundary quantization, not clipped continuous geometry.

For translation, all 2,270 training polygons were audited in eight extreme
directions at 8 pixels, equal to 5% of the canvas.

| Translation check | Result |
|---|---:|
| Buildings retaining at least 90% in the worst direction | 99.87% |
| Mean worst-direction retention | 97.22% |
| Minimum retention | 89.37% |
| `major damage` retaining at least 90% | 99.69% |
| `destroyed` retaining at least 90% | 100.00% |
| Geometry gate | `PASS` |

The visual sheet is local-only at
`outputs/local_context/yolov8_uav_phase11/pretraining_visual_comparison.png`.
It must not be committed because it contains generated source-image views.

## Timing-only runs

Exactly one full-population epoch was run per family under full checkpoint
conditions. These runs exist only to estimate cost; all model losses and
metrics from them are prohibited for scientific selection.

| Variant | Measured epoch | Projected 30 epochs | Time decision |
|---|---:|---:|---|
| `flips_hv` | 94.518 s | 47.26 min | Within target |
| `rotations_90` | 95.735 s | 47.87 min | Within target |
| `contrast_10` | 99.675 s | 49.84 min | Within target |
| `brightness_10` | 97.569 s | 48.78 min | Within target |
| `translation_05` | 100.655 s | 50.33 min | Within target |

The current one-epoch projections are below 60 minutes, but the directly
comparable completed R160 seed-17 training took 120.17 wall-clock minutes.
That full-run observation is the safer budget. Each augmentation run is
therefore presented as requiring up to 120.17 minutes, inside the protocol's
60–240 minute notification band, and must receive Miguel's explicit time
approval before it starts.

## Leakage and claim boundary

All five candidates pass the same fail-closed input checks:

- 3,242 total effective buildings;
- 2,270 training and 972 validation roles unchanged;
- augmentation applied after splitting and only to training;
- zero crossed building or split groups;
- zero materialized augmented validation cases;
- zero references to or source reads from Hurricane Laura.

The future result remains within-source validation on five known UAV sources.
Centered building crops do not demonstrate free detection on a complete
orthomosaic, and no phase-11 result can establish cross-hurricane
generalization.

## Next action

Do not run the configured five-candidate sequence. Build the replacement
full-registry matrix using the exact historical definitions, the B00 control,
the full frozen development population, paired seeds 17/29/43, and the gates
specified in the local execution plan. Preserve this pilot only as technical
evidence for validity alignment, visual rendering, geometry, and timing.
