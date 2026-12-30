# YOLOv8 UAV phase-11 full-registry preparation

## Current result

**Experiment family:** `Y8-UAV-REGISTRY-REPEAT-v1`

**Status:** `P09 ATTENUATED V2 NO-TRAINING GATES PASS — TIMING NOT AUTHORIZED`

**Scientific training performed:** one P02, one P03, and one P04 run, each seed 17 and 30 epochs

The corrected phase-11 scope is now represented by an exhaustive matrix of
67 logical rows across 16 families. The matrix includes every registered
`REJECT`, `NEEDS FULL DATA`, `PENDING`, or `BLOCKED` UAV treatment, rejected
alternatives inside `UAV-P04` and `UAV-P06`, the three cross-event
confirmations, controls, reusable equivalents, and conditional follow-ups.
The matrix remains exhaustive, but the active execution queue is intentionally
selective: Miguel deferred `Y8-UAV-P00-DARK35` on 2026-08-13 because the
historical dark-RGB heuristic is not a sufficiently relevant research
priority. It remains visible in the registry and must not be counted as a
rerun. P02, P03, P04, P05, and the P06 resolution-only decision are closed.
Miguel opened P07 on 2026-08-17. Under the one-logical-candidate rule, only
`Y8-UAV-P07-DIRECT` was resolved. A renewed audit confirmed that it is the
exact `Y8-UAV-B00` control with the same manifest, population, protocol,
UAV-P01 policy, zero augmentation, three completed seeds, and sealed final
event. The row closed with zero new epochs. This is not a P07 `KEEP` decision,
does not replace the provisional R160 input size, and does not authorize the
next row `Y8-UAV-P07-GSD03`. Miguel then moved the active local priority to
P08 without closing the remaining P07 rows. Only `Y8-UAV-P08-RGB255` was
resolved. A renewed audit confirmed that it is the exact `Y8-UAV-B00` control,
including the pinned Ultralytics 8.4.104 source operation that converts RGB to
float and divides by 255 without ImageNet mean/std. Manifest, population,
UAV-P01, three B00 seeds, visual control and final-event seal still pass. The
row closed with zero new epochs. This is not a P08 `KEEP` decision, does not
replace R160, and does not authorize `Y8-UAV-P08-IMAGENET`.

Miguel subsequently moved the active local priority to
`Y8-UAV-P09-ATTENUATED` without closing the remaining P07 or P08 rows. Its
candidate-specific v2 uses the exact hash-frozen YOLO label and attenuates
only the alpha-valid exterior by 0.50. The all-population and real-loader
audits pass with zero models or epochs. This does not establish a performance
benefit, advance another P09 row, or authorize a timing epoch.

This preparation does not reopen `UAV-P01`. Every future runnable variant
must retain alpha validity, black fill for alpha-invalid RGB, ignored invalid
target pixels, and rejection only when more than 50% of the building polygon
is alpha-invalid. The original registry preparation inspected no candidate
model result and ran no timing epoch. The later authorized P02 experiment is
documented separately and Hurricane Laura remained sealed throughout.

The machine-readable protocol is
`configs/yolov8_uav_phase11_registry_repeat.json`. The complete row-level
matrix is `reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/candidate_matrix.csv`.

## Frozen comparison rule

The common reference is `Y8-UAV-B00`: 96×96, original polygon, 0% added
context, RGB divided by 255, no augmentation, and seed 17 on the frozen 2,270
TRAIN / 972 VALIDATION population.

Before any candidate result, the three existing B00 runs at seeds 17, 29, and
43 were used to freeze the normal baseline range. Their equal-source macro F1
values span 0.01942754. Phase-11 seed-17 interpretation is therefore:

- delta greater than +0.01942754: eligible for
  `NEEDS FULL DATA — STRONG IMPROVEMENT` only when at least three of five
  source deltas are non-negative, both severe-class recall guardrails pass,
  and all safety gates pass;
- delta from −0.01942754 through +0.01942754: `NEEDS FULL DATA — INCONCLUSIVE`;
- delta less than −0.01942754: eligible for `REJECT` only when neither severe
  class gains at least 0.05, dangerous false negatives do not decrease, and
  all comparison artifacts are valid.

A drop greater than 0.05 in either `major damage` or `destroyed` recall remains
an independent safety warning. One seed can never produce `KEEP`. The frozen
metric-by-metric B00 ranges are stored in
`reports/yolov8_uav/Y8-UAV-REGISTRY-REPEAT-v1/baseline_variability.json`.

## Data and modality inventory

All five approved RGB GeoTIFFs are local and retain their expected byte sizes.
Their projected square-pixel GSD metadata are:

| Source | Event | Effective buildings | GSD (cm/pixel) | Alignment file | Matched DSM |
|---|---|---:|---:|---:|---:|
| Kennedy Green Mobile Homes | Ian | 988 | 3.4586 | No | No |
| San Carlos Island | Ian | 577 | 4.0924 | Yes | No |
| Ft Myers Beach TFD | Ian | 761 | 3.0847 | Yes | No |
| LA DIV 01 | Ida | 342 | 3.1481 | Yes | No |
| Steinhatchee River | Idalia | 574 | 12.7000 | No | No |

The correction Oracle covers 1,680/3,242 effective buildings (51.82%) across
three sources, so it remains blocked as a uniform five-source treatment. It
may only be considered as an explicitly matched-subset diagnostic.

No local DSM file matches any of the five RGB sources. All five `UAV-M01`
rows are therefore `BLOCKED` before pixel inspection or model design. No DSM
was downloaded or opened.

Miguel approved repeating the registered `UAV-P07` augmentation range exactly
at 2–6 cm/pixel. It is not widened to 13 cm/pixel in this repetition. The fact
that the Idalia source is 12.70 cm/pixel remains an explicit limitation.

TRAIN-only, alpha-valid, non-padding RGB statistics were also frozen for the
registered `UAV-P08` and `UAV-P09` candidates:

| Statistic | R | G | B |
|---|---:|---:|---:|
| Mean | 0.527547 | 0.531323 | 0.522323 |
| Standard deviation | 0.253451 | 0.254800 | 0.265725 |

The calculation used 16,763,314 TRAIN pixels and zero VALIDATION or final-event
pixels.

## Exact reuse and equivalence

The preparation prevents duplicate training where definitions are identical:

- `Y8-UAV-M10` is the exact canonical run for both `UAV-P04` margin +10% and
  `UAV-P05` buffer +10%; its 3,242 identities, 2,270/972 assignments,
  transformation, dataset fingerprint, and seeds 17/29/43 are reused;
- `Y8-UAV-B00` is the exact control for `UAV-P07` direct resize, `UAV-P08`
  RGB/255, and `UAV-P09` unchanged context;
- local Ultralytics 8.4.104 source confirms that the selected YOLOv8 trainer
  converts uint8 RGB with `float() / 255` and does not add ImageNet mean/std,
  so the registered exact-backbone processor is equivalent to B00;
- the existing three-seed `Y8-UAV-R160` result is carried forward as
  `NEEDS FULL DATA`, but it does not replace the required historical
  256/384/512/768 `UAV-P06` repetition.

## UAV-P00 population effect

The exact historical rule was audited on all 3,242 effective crops after
UAV-P01 black fill and before model resize: a pixel is dark when all RGB
channels are at most 10, and a crop is excluded when more than 35% of its
pixels are dark.

It would exclude 17 buildings (0.5244%): 13 TRAIN and 4 VALIDATION. The class
distribution is 9 no-damage, 4 minor, 3 major, and 1 destroyed; 14 of the 17
come from San Carlos Island. Miguel approved applying the filter to both
roles. The 13 TRAIN cases are excluded. The four filtered VALIDATION cases
remain in the frozen 972-building coverage denominator and count as missed
buildings; filtered `major` or `destroyed` cases also count as dangerous false
negatives. Retained-subset metrics must be reported separately and cannot be
used alone for selection. On 2026-08-13 Miguel deferred P00 from the active
phase-11 queue because it is not a sufficiently relevant priority. The earlier
evaluation rule is retained as reproducibility metadata only; no P00 training
was started and UAV-P01 remains unchanged. Consequently, the project must not
claim that every historical candidate was rerun.

## Geometry gates

The source-window translation and centered-zoom gates used all 2,270 TRAIN
buildings. Passing requires at least 95% of the population and at least 90% of
both severe classes to retain at least 90% of the polygon, with no building
below 80% retention.

| Treatment | Population pass | Major pass | Destroyed pass | Minimum retention | Gate |
|---|---:|---:|---:|---:|---|
| Source translation ±2% | 99.96% | 99.69% | 100.00% | 83.26% | `PASS` |
| Source translation ±5% | 97.53% | 96.58% | 99.03% | 78.66% | `REJECT` |
| Source translation ±10% | 52.16% | 58.07% | 80.19% | 68.52% | `REJECT` |
| Centered zoom 0.95–1.05 | 99.96% | 99.69% | 100.00% | 82.58% | `PASS` |
| Centered zoom 0.90–1.10 | 58.63% | 61.49% | 87.92% | 79.10% | `REJECT` |
| Centered zoom 0.80–1.20 | 47.84% | 52.48% | 75.36% | 69.34% | `REJECT` |

Continuous rotations repeated their historical gate on the complete TRAIN
set. At least 95% of buildings had to retain 99% of mask pixels at all four
audited angles.

| Treatment | Population passing 99% retention | Major pass | Destroyed pass | Minimum retention | Gate |
|---|---:|---:|---:|---:|---|
| Continuous ±15° | 51.85% | 54.97% | 80.68% | 91.06% | `REJECT` |
| Continuous ±40° | 47.89% | 50.93% | 77.29% | 84.28% | `REJECT` |

These six geometric candidates are closed as `REJECT` without training. The
decision concerns the registered in-place/source-window definitions; it is not
evidence that every possible rotation, crop, or translation strategy is bad.

Every registered `UAV-P04` margin still produces a non-empty 96×96 target for
all 3,242 buildings. At +50%, the minimum target contains 288 pixels. The
1024-pixel `UAV-P06` audit would upscale 2,221/2,270 TRAIN crops (97.84%) and
950/972 VALIDATION crops (97.74%), so it usually adds canvas size without new
native detail.

## Visual evidence

Eight local-only contact sheets use the same 20 deterministic TRAIN buildings:
one example from each of the 19 available source/class cells plus one extra
`destroyed` building. Idalia has no `destroyed` TRAIN case. Miguel's source
imagery is under the ignored `outputs/` path and must not be committed or
published.

The inspected sheets cover P00/P02/P03, P04, P05/P09, P06/P07, and A01–A04.
They show expected effects without an unexplained rendering anomaly. Panels
whose numerical definition is not frozen are marked `NOT FROZEN` rather than
showing an invented transform.

The original registry sheet was intentionally incomplete for:

- the exact two-stage 2 cm and 3 cm `UAV-P07` renderer;
- `UAV-M01`, because no matched local DSM exists.

The P09, A03, and synthetic A05 gaps are now closed at the implementation
level. A ninth local sheet compares B00 with all six approved variants over
the same 20 TRAIN buildings. It shows expected exterior weakening, real
source-window context, and coherent soft shadows without an unexplained
artifact. The observed-condition A05 row remains blocked because the dark
proxy is not a shadow detector.

## Conservative cost screen

No new timing epoch was run. The estimate reuses completed B00 and R160
wall-clock evidence and corrects the phase-10 256-pixel projection by the
previously observed timing underestimation.

| Input or run type | Conservative projection | Gate |
|---|---:|---|
| Generic 96 px candidate | 82.81 min | Separate time approval required |
| Existing R160 | 120.17 min | Already measured; reuse |
| 256 px | 244.62 min | `BLOCKED` above approximately four hours |
| 384 px | 550.39 min | `BLOCKED` |
| 512 px | 978.46 min | `BLOCKED` |
| 768 px | 2,201.55 min | `BLOCKED` |

The 256-pixel estimate exceeds the four-hour stop by about 4.6 minutes. It is
therefore not treated as implicitly approved. A controlled reduction or a new
explicit decision is required before any larger-input run.

These parameter gaps now have separate TRAIN-only numerical and visual
evidence in
`docs/preprocessing/yolov8_uav_phase11_parameter_proposals.md`. Miguel approved
and froze the six runnable definitions on 2026-08-11. The observed-condition
A05 row remains blocked because the proxy cannot identify real shadows.

## Individual-candidate execution gate

The six frozen definitions now pass static, data-boundary, geometry,
determinism, visual, and real YOLO-loader checks without a model or epoch. A03
uses the separately approved single-polygon safety prefix: 1/18,160 crop90
direction cells and 5/18,160 crop80 cells require a reduced maximum, without
changing the retention targets or excluding a building. Full evidence is in
`docs/preprocessing/yolov8_uav_phase11_frozen_implementation.md`.

Phase 11 now advances one logical candidate per chat. Shared evidence may be
reused only after exact equivalence and continuing validity are demonstrated.
Each candidate must complete its own hypothesis, visual, alpha, leakage,
geometry, minority-class, cost, authorization, result, and decision gates.
The next candidate cannot be prepared automatically while the current one is
open.

P00 is deferred by owner priority and UAV-P01 remains fixed. The first active
candidate, `Y8-UAV-P02-AUTOCONTRAST`, has now completed its no-training audit,
timing epoch, and separately authorized 30-epoch seed-17 run. Its result is
`NEEDS FULL DATA — INCONCLUSIVE`; Miguel closed its review on 2026-08-14 and
authorized P03 preparation without epochs. For `Y8-UAV-P03-MEDIAN3`, Miguel
approved OpenCV median 3x3 on frozen B00-96 followed by invalid-black
restoration. This isolates denoising from the native renderer but is a stronger
physical smoother than the historical native-crop filter. The full no-training
and real-loader audits now pass. All 3,242 crops change; median high-frequency
energy falls to 63.74% of B00 overall and 60.02% for severe buildings, so fine
detail loss remains an explicit risk. The scientific decision is `PENDING`.
Miguel authorized exactly one timing epoch on 2026-08-14. It subsequently
passed, measuring 67.6739 seconds and projecting 33.83695
minutes for 30 epochs without extracting or interpreting trainer metrics.
Miguel then separately authorized exactly one 30-epoch P03 scientific run with
seed 17 against B00. It completed with the registered one-seed decision
`NEEDS FULL DATA — INCONCLUSIVE`: equal-source macro F1 changes -0.00368,
only two of five sources improve, `major damage` recall falls -0.11594, and
dangerous false negatives increase by 16. Miguel accepted the practical
recommendation to retain the historical `REJECT`, closed P03 without later
seeds, and kept median 3x3 excluded from the pipeline. Miguel then authorized
preparation of `Y8-UAV-P04-MASK`, the exact black-exterior alias of
`Y8-UAV-P09-BLACK`. Its frozen definition preserves B00-96 geometry, building
RGB, alpha, labels, population, and roles while setting every pixel outside
the released polygon to black in TRAIN and VALIDATION. V2 now reads the exact
frozen label before masking; its full static and real-loader audits pass.
Miguel then authorized exactly one seed-17 timing epoch over the frozen
population, with automatically printed metrics prohibited. Attempt 01 stopped
after local model load but before any epoch, batch, training directory, or
checkpoint because the shared runner omitted the P04 deterministic-family
registration. The allowlist, validator dispatch, and preflight are corrected,
and the failed timing authorization remains consumed. Miguel explicitly
authorized bypassing another timing attempt and running exactly one 30-epoch
seed-17 scientific comparison. The run completed with equal-source macro F1
delta -0.00389, pooled macro F1 delta -0.02504, combined severe-recall delta
+0.04386, ten fewer dangerous false negatives, and four of five source deltas
nonnegative. The formal result is `NEEDS FULL DATA — INCONCLUSIVE`; Miguel
closed P04 with the operational decision `REJECT`, retained B00, and
authorized no later seed. No later P04 candidate or final-event access is
allowed. P04/P05 then closed, P06 selected R160 provisionally, and P07-DIRECT
closed by exact B00 control reuse on 2026-08-17. P07 remains `PENDING`; GSD03
requires separate authorization. The six
already implemented P09/A03/A05 definitions remain valid evidence but do not
jump ahead in the queue.

## Current individual P09 gate

Miguel authorized preparation of only `Y8-UAV-P09-ATTENUATED`. A renewed
real-loader diagnostic found that the legacy shared transform used
Ultralytics' 1,000-point float32 polygon and disagreed with the intended
frozen-label boundary in 20/20 TRAIN cases and 19/20 VALIDATION cases. The
candidate-specific v2 reads the hash-frozen label directly.

Its full audit passes on 3,242 cases: 3,173 change, including 741/757 severe
cases; building RGB remains bit-exact, invalid RGB remains black, and loader
targets remain bit-exact to B00 on 20 TRAIN and 20 VALIDATION cases. No model
or epoch was started and Laura remained at zero references/reads. The decision
is still `PENDING`; the next gate is separate authorization for exactly one
timing epoch. P07 and P08 remain pending, and P09 mean/blur and every later
candidate remain unadvanced.

## Reproduction

```bash
python scripts/prepare_yolov8_uav_phase11_registry.py \
  --data-root /absolute/path/to/crasar_uas_preprocessing_dev_v1
python -m unittest tests/test_yolov8_uav_phase11_registry.py

python3 scripts/audit_yolov8_uav_phase11_frozen_implementation.py \
  --data-root /absolute/path/to/crasar_uas_preprocessing_dev_v1
.venv/bin/python scripts/audit_yolov8_uav_phase11_loader_integration.py
```

The data-root argument is local and must not be committed into a configuration
or report.
